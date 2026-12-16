#!/usr/bin/env python3
"""Analyze completed and in-progress repeated experiment checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from main import expand_paired_dataset
from property_pipeline import ROOT
from run_repeated_experiments import METRICS, aggregate, file_hash, run_metrics, validate_rows
from utils import load_data


DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "repeated_experiments"
RUN_FIELDS = ["dataset", "model", "method", "repetition", "expected_samples", "status",
              "TP", "TN", "FP", "FN", "invalid", "total_samples", *METRICS]
SUMMARY_FIELDS = ["started_runs", "complete_runs", "expected_runs", "total_samples", "expected_samples"] + [
    f"{metric}_{suffix}" for metric in METRICS for suffix in ("n", "mean", "variance")
]


def read_snapshot(path: Path) -> list[dict[str, Any]]:
    """Read only newline-terminated records without modifying an active checkpoint."""
    data = path.read_bytes()
    lines = data.split(b"\n")
    if lines[-1]:
        print(f"Warning: ignoring unterminated last line in {path}", file=sys.stderr)
    rows = []
    for line_number, line in enumerate(lines[:-1], 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError(f"{path}: invalid JSON on line {line_number}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected an object on line {line_number}")
        rows.append(row)
    return rows


def analyze(output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_path = output_dir / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    methods = manifest["methods"]
    repetitions = manifest["repetitions"]
    per_run: list[dict[str, Any]] = []
    expected_paths = set()
    expected_counts: dict[str, int] = {}

    for dataset in manifest["datasets"]:
        name = dataset["name"]
        dataset_path = Path(dataset["path"])
        if file_hash(dataset_path) != dataset["sha256"]:
            raise ValueError(f"{dataset_path}: dataset differs from the experiment manifest")
        samples = expand_paired_dataset(load_data(str(dataset_path)))
        if manifest["max_items"]:
            samples = samples[:manifest["max_items"]]
        expected = {(sample["task_id"], sample["variant"], method): sample["label"]
                    for sample in samples for method in methods}
        if not samples or len(expected) != len(samples) * len(methods):
            raise ValueError(f"{name}: dataset is empty or has duplicate task IDs")
        expected_counts[name] = len(samples)
        for model in manifest["models"]:
            for repetition in range(1, repetitions + 1):
                checkpoint = (output_dir / name / f"repeat_{repetition:02d}"
                              / f"{name}__{model}__baseline.jsonl")
                expected_paths.add(checkpoint)
                if not checkpoint.is_file():
                    continue
                rows = read_snapshot(checkpoint)
                validate_rows(rows, expected, name, model)
                for method in methods:
                    method_rows = [row for row in rows if row["mode"] == method]
                    if not method_rows:
                        continue
                    per_run.append({
                        "dataset": name, "model": model, "method": method,
                        "repetition": repetition, "expected_samples": len(samples),
                        "status": "complete" if len(method_rows) == len(samples) else "partial",
                        **run_metrics(method_rows),
                    })

    for path in sorted(output_dir.rglob("*__baseline.jsonl")):
        if path not in expected_paths:
            print(f"Warning: ignoring checkpoint not described by manifest: {path}", file=sys.stderr)

    summaries_by_group = {
        (row["dataset"], row["model"], row["method"]): row for row in aggregate(per_run)
    }
    summaries = []
    for dataset in manifest["datasets"]:
        name = dataset["name"]
        for model in manifest["models"]:
            for method in methods:
                group = [row for row in per_run
                         if (row["dataset"], row["model"], row["method"]) == (name, model, method)]
                summary = summaries_by_group.get((name, model, method), {})
                summaries.append({
                    "dataset": name, "model": model, "method": method,
                    "started_runs": len(group),
                    "complete_runs": sum(row["status"] == "complete" for row in group),
                    "expected_runs": repetitions,
                    "total_samples": sum(row["total_samples"] for row in group),
                    "expected_samples": expected_counts[name] * repetitions,
                    **{f"{metric}_{suffix}": summary.get(f"{metric}_{suffix}", 0 if suffix == "n" else None)
                       for metric in METRICS for suffix in ("n", "mean", "variance")},
                })
    return per_run, summaries


def display(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def print_results(per_run: list[dict[str, Any]], summaries: list[dict[str, Any]]) -> None:
    print("Per-repetition results (only methods with samples):")
    print("dataset | model | method | repeat | status | samples | accuracy | FPR | FNR | coverage | invalid")
    for row in per_run:
        print(f"{row['dataset']} | {row['model']} | {row['method']} | {row['repetition']} | "
              f"{row['status']} | {row['total_samples']}/{row['expected_samples']} | "
              + " | ".join(display(row[metric]) for metric in METRICS)
              + f" | {row['invalid']}")
    print("\nSummary (mean / sample variance across started repetitions, including partial runs):")
    print("dataset | model | method | started/complete/expected runs | samples/expected | "
          "accuracy | FPR | FNR | coverage")
    for row in summaries:
        metrics = " | ".join(f"{display(row[f'{metric}_mean'])} / {display(row[f'{metric}_variance'])}"
                             for metric in METRICS)
        print(f"{row['dataset']} | {row['model']} | {row['method']} | "
              f"{row['started_runs']}/{row['complete_runs']}/{row['expected_runs']} | "
              f"{row['total_samples']}/{row['expected_samples']} | {metrics}")


def save_dataset_tables(save_dir: Path, summaries: list[dict[str, Any]]) -> None:
    datasets = dict.fromkeys(row["dataset"] for row in summaries)
    for dataset in datasets:
        rows = [row for row in summaries if row["dataset"] == dataset]
        models = list(dict.fromkeys(row["model"] for row in rows))
        methods = list(dict.fromkeys(row["method"] for row in rows))
        by_method_model = {(row["method"], row["model"]): row for row in rows}
        path = save_dir / f"dataset_{dataset}.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["model"] + [model for model in models for _ in SUMMARY_FIELDS])
            writer.writerow(["method"] + SUMMARY_FIELDS * len(models))
            for method in methods:
                writer.writerow([method] + [
                    by_method_model[(method, model)][field]
                    for model in models for field in SUMMARY_FIELDS
                ])
        print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Repeated experiment directory (default: outputs/repeated_experiments)")
    parser.add_argument("--save-dir", type=Path,
                        help="Directory for analysis CSVs (default: <output-dir>/analysis)")
    args = parser.parse_args()
    per_run, summaries = analyze(args.output_dir)
    print_results(per_run, summaries)
    save_dir = args.save_dir if args.save_dir is not None else args.output_dir / "analysis"
    save_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows, fields in (
        ("analysis_per_run.csv", per_run, RUN_FIELDS),
        ("analysis_summary.csv", summaries, list(summaries[0]) if summaries else []),
    ):
        path = save_dir / filename
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {path}")
    save_dataset_tables(save_dir, summaries)


if __name__ == "__main__":
    main()
