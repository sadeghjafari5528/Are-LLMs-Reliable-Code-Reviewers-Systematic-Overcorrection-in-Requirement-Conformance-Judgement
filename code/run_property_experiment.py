#!/usr/bin/env python3
"""Run and aggregate repeated leakage-aware HumanEval property experiments."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from property_pipeline import DEFAULT_DATASET, ROOT, read_jsonl, write_csv, write_json


def stable_split(
    task_ids: Sequence[str], train_fraction: float, seed: int, task_count: int = 0
) -> tuple[list[str], list[str]]:
    selected = sorted(set(task_ids))
    randomizer = random.Random(seed)
    randomizer.shuffle(selected)
    if task_count:
        selected = selected[:task_count]
    if len(selected) < 2:
        raise ValueError("At least two tasks are required")
    train_count = max(1, min(len(selected) - 1, round(len(selected) * train_fraction)))
    return sorted(selected[:train_count]), sorted(selected[train_count:])


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def aggregate(summaries: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_run: list[dict[str, Any]] = []
    for repetition, summary in enumerate(summaries, start=1):
        for metric in summary["metrics"]:
            per_run.append({"repetition": repetition, **metric})

    aggregate_rows: list[dict[str, Any]] = []
    methods = sorted({str(row["method"]) for row in per_run})
    for method in methods:
        rows = [row for row in per_run if row["method"] == method]
        tp = sum(int(row["TP"]) for row in rows)
        fn = sum(int(row["FN"]) for row in rows)
        fp = sum(int(row["FP"]) for row in rows)
        tn = sum(int(row["TN"]) for row in rows)
        inconclusive = sum(int(row["inconclusive"]) for row in rows)
        total = sum(int(row["total_samples"]) for row in rows)
        decided = tp + fn + fp + tn
        fpr_low, fpr_high = wilson_interval(fp, fp + tn)
        fnr_low, fnr_high = wilson_interval(fn, fn + tp)
        coverage_low, coverage_high = wilson_interval(decided, total)
        runtimes = [float(row["test_runtime_s"]) for row in rows]
        aggregate_rows.append(
            {
                "method": method,
                "repetitions": len(rows),
                "TP": tp,
                "FN": fn,
                "FP": fp,
                "TN": tn,
                "inconclusive": inconclusive,
                "FNR": round(fn / (fn + tp), 6) if fn + tp else 0.0,
                "FNR_CI95_low": round(fnr_low, 6),
                "FNR_CI95_high": round(fnr_high, 6),
                "FPR": round(fp / (fp + tn), 6) if fp + tn else 0.0,
                "FPR_CI95_low": round(fpr_low, 6),
                "FPR_CI95_high": round(fpr_high, 6),
                "decision_coverage": round(decided / total, 6) if total else 0.0,
                "coverage_CI95_low": round(coverage_low, 6),
                "coverage_CI95_high": round(coverage_high, 6),
                "mean_runtime_s": round(statistics.mean(runtimes), 6),
                "runtime_stdev_s": round(statistics.stdev(runtimes), 6) if len(runtimes) > 1 else 0.0,
            }
        )
    return per_run, aggregate_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "property_full_experiment")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--task-count", type=int, default=0, help="0 uses every task")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--split-seed", type=int, default=20261122)
    parser.add_argument("--properties-per-task", type=int, default=4)
    parser.add_argument("--max-examples", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--coverage-target", type=float, default=0.9)
    parser.add_argument("--force-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.repetitions < 1 or args.task_count < 0:
        raise SystemExit("repetitions must be positive and task-count non-negative")
    if not 0 < args.train_fraction < 1:
        raise SystemExit("train-fraction must be in (0, 1)")
    dataset_rows = read_jsonl(args.dataset)
    eligible = [
        str(row["task_id"])
        for row in dataset_rows
        if row.get("task_id") is not None
        and row.get("canonical_solution")
        and row.get("buggy_solution")
    ]
    train_ids, evaluation_ids = stable_split(
        eligible, args.train_fraction, args.split_seed, args.task_count
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": str(args.dataset.resolve()),
        "model": args.model,
        "repetitions": args.repetitions,
        "split_seed": args.split_seed,
        "train_fraction": args.train_fraction,
        "train_task_ids": train_ids,
        "evaluation_task_ids": evaluation_ids,
        "properties_per_task": args.properties_per_task,
        "max_examples": args.max_examples,
        "timeout": args.timeout,
        "budget": args.budget,
        "coverage_target": args.coverage_target,
    }
    write_json(output_dir / "experiment_manifest.json", manifest)
    print(
        f"Prepared {len(train_ids)} training and {len(evaluation_ids)} evaluation tasks "
        f"for {args.repetitions} repetitions."
    )
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return

    summaries: list[dict[str, Any]] = []
    pipeline = Path(__file__).with_name("property_pipeline.py")
    for repetition in range(1, args.repetitions + 1):
        run_dir = output_dir / f"repeat_{repetition:02d}"
        summary_path = run_dir / "run_summary.json"
        if summary_path.exists() and not args.force_completed:
            print(f"[RESUME] repetition {repetition}: using {summary_path}")
        else:
            command = [
                sys.executable, str(pipeline),
                "--extractor", "llm",
                "--model", args.model,
                "--dataset", str(args.dataset),
                "--output-dir", str(run_dir),
                "--properties-per-task", str(args.properties_per_task),
                "--max-examples", str(args.max_examples),
                "--timeout", str(args.timeout),
                "--budget", str(args.budget),
                "--coverage-target", str(args.coverage_target),
                "--train-task-ids", *train_ids,
                "--eval-task-ids", *evaluation_ids,
            ]
            print(f"[RUN] repetition {repetition}/{args.repetitions}")
            subprocess.run(command, check=True, cwd=ROOT)
        summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))

    per_run, aggregate_rows = aggregate(summaries)
    write_csv(output_dir / "per_run_metrics.csv", per_run)
    write_csv(output_dir / "aggregate_metrics.csv", aggregate_rows)
    write_json(
        output_dir / "experiment_summary.json",
        {"manifest": manifest, "aggregate_metrics": aggregate_rows},
    )
    print(json.dumps(aggregate_rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
