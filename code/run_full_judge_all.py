#!/usr/bin/env python3
"""Run the Full LLM-judge baseline on the same held-out tasks as property experiments."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from property_pipeline import ROOT, write_csv, write_json


DATASETS = (
    (
        "humaneval",
        ROOT / "dataset/humaneval/humaneval.jsonl",
        ROOT / "outputs/property_full_experiment/experiment_manifest.json",
    ),
    (
        "mbpp",
        ROOT / "dataset/mbpp/mbpp.jsonl",
        ROOT / "outputs/property_mbpp_experiment/experiment_manifest.json",
    ),
    (
        "quixbugs",
        ROOT / "dataset/quixbugs/quixbugs.jsonl",
        ROOT / "outputs/property_quixbugs_experiment/experiment_manifest.json",
    ),
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def metrics(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    selected = [row for row in rows if row.get("mode") == "full"]
    tp = fn = fp = tn = invalid = 0
    for row in selected:
        label = int(row["label"])
        pred = str(row.get("pred", "")).upper()
        if pred not in {"YES", "NO"}:
            invalid += 1
        elif label == 1 and pred == "YES":
            tp += 1
        elif label == 1:
            fn += 1
        elif pred == "YES":
            fp += 1
        else:
            tn += 1
    decided = tp + fn + fp + tn
    return {
        "dataset": dataset,
        "method": "full_llm_judge",
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "invalid": invalid,
        "FNR": round(fn / (tp + fn), 6) if tp + fn else 0.0,
        "FPR": round(fp / (fp + tn), 6) if fp + tn else 0.0,
        "accuracy": round((tp + tn) / decided, 6) if decided else 0.0,
        "decision_coverage": round(decided / len(selected), 6) if selected else 0.0,
        "total_samples": len(selected),
    }


def overall(rows: list[dict[str, Any]]) -> dict[str, Any]:
    combined = {
        key: sum(int(row[key]) for row in rows)
        for key in ("TP", "FN", "FP", "TN", "invalid", "total_samples")
    }
    decided = combined["TP"] + combined["FN"] + combined["FP"] + combined["TN"]
    return {
        "dataset": "all",
        "method": "full_llm_judge",
        **combined,
        "FNR": round(combined["FN"] / (combined["TP"] + combined["FN"]), 6),
        "FPR": round(combined["FP"] / (combined["FP"] + combined["TN"]), 6),
        "accuracy": round((combined["TP"] + combined["TN"]) / decided, 6),
        "decision_coverage": round(decided / combined["total_samples"], 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/full_judge_all")
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("main.py")

    commands: list[list[str]] = []
    for name, dataset, manifest in DATASETS:
        if not manifest.exists():
            raise SystemExit(f"Missing split manifest: {manifest}")
        commands.append([
            sys.executable, str(runner),
            "--dataset", str(dataset),
            "--benchmark", name,
            "--out_dir", str(output_dir / name),
            "--models", args.model,
            "--prompt_modes", "full",
            "--task_ids_file", str(manifest),
            "--delay", str(args.delay),
        ])

    if args.dry_run:
        for command in commands:
            print(subprocess.list2cmdline(command))
        return

    metric_rows: list[dict[str, Any]] = []
    for (name, _, _), command in zip(DATASETS, commands):
        print(f"[FULL] dataset={name}")
        subprocess.run(command, check=True, cwd=ROOT)
        checkpoint = output_dir / name / f"{name}__{args.model}__baseline.jsonl"
        metric_rows.append(metrics(read_jsonl(checkpoint), name))
    metric_rows.append(overall(metric_rows))
    write_csv(output_dir / "full_metrics.csv", metric_rows)
    write_json(output_dir / "full_metrics.json", metric_rows)
    print(json.dumps(metric_rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
