#!/usr/bin/env python3
"""Run resumable repeated baseline experiments and summarize their metrics.

Usage:
  python code/run_repeated_experiments.py                # Run all models from config
  python code/run_repeated_experiments.py --model gpt-4o # Run only gpt-4o
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from main import DEFAULT_PROMPT_MODES, expand_paired_dataset
from property_pipeline import ROOT
from utils import load_data


CONFIG_PATH = Path(__file__).with_name("repeated_experiments_config.json")
METRICS = ("accuracy", "FPR", "FNR", "decision_coverage")


@dataclass
class ExperimentConfig:
    datasets: dict[str, Path]
    models: list[str]
    methods: list[str]
    repetitions: int
    output_dir: Path
    delay: float
    max_items: int
    num_unit_tests: int
    property_extractor: str
    property_fixture: Path
    properties_per_task: int
    property_max_examples: int
    property_timeout: float


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_config(path: Path) -> ExperimentConfig:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path}: configuration must be a JSON object")
    expected = {field.name for field in fields(ExperimentConfig)}
    if set(config) != expected:
        raise ValueError(f"{path}: missing keys {sorted(expected - set(config))}; "
                         f"unknown keys {sorted(set(config) - expected)}")
    datasets = config["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError(f"{path}: datasets must be a non-empty object of names and paths")
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name)
           or not isinstance(value, str) or not value.strip() for name, value in datasets.items()):
        raise ValueError(f"{path}: dataset names must contain only letters, digits, _ or - and paths must be non-empty")
    for key in ("models", "methods"):
        values = config[key]
        if (not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value for value in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{path}: {key} must be a non-empty list of unique strings")
    if any(method not in DEFAULT_PROMPT_MODES for method in config["methods"]):
        raise ValueError(f"{path}: methods must be selected from {DEFAULT_PROMPT_MODES}")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", model)
           or any(part in (".", "..") for part in model.split("/")) for model in config["models"]):
        raise ValueError(f"{path}: invalid model name")
    for key in ("repetitions", "max_items", "num_unit_tests", "properties_per_task", "property_max_examples"):
        value = config[key]
        minimum = 0 if key == "max_items" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{path}: {key} must be an integer >= {minimum}")
    for key in ("delay", "property_timeout"):
        value = config[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (key == "property_timeout" and value == 0)):
            raise ValueError(f"{path}: {key} must be finite and {'positive' if key == 'property_timeout' else 'non-negative'}")
    if config["property_extractor"] not in ("llm", "fixture"):
        raise ValueError(f"{path}: property_extractor must be llm or fixture")
    for key in ("output_dir", "property_fixture"):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: {key} must be a non-empty path")
        config[key] = (ROOT / value).resolve()
    config["datasets"] = {name: (ROOT / value).resolve() for name, value in datasets.items()}
    return ExperimentConfig(**config)


def checkpoint_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"{path}: invalid JSON on line {index + 1}") from exc
            backup = path.with_name(path.name + ".interrupted")
            if backup.exists():
                raise ValueError(f"{path}: cannot preserve interrupted line; {backup} already exists") from exc
            backup.write_bytes(line)
            path.write_bytes(b"".join(lines[:index]))
            print(f"[RECOVER] saved incomplete checkpoint line to {backup}", flush=True)
            break
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected an object on line {index + 1}")
        rows.append(row)
    if data and not data.endswith(b"\n") and len(rows) == len([line for line in lines if line.strip()]):
        with path.open("ab") as file:
            file.write(b"\n")
    return rows


def validate_rows(
    rows: list[dict[str, Any]], expected: dict[tuple[Any, str, str], int],
    dataset: str, model: str,
) -> None:
    seen = set()
    for row in rows:
        key = (row.get("task_id"), row.get("variant"), row.get("mode"))
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate checkpoint entry: {key!r}")
        if row.get("benchmark") != dataset or row.get("model") != model or row.get("label") != expected[key]:
            raise ValueError(f"Checkpoint metadata does not match experiment: {key!r}")
        seen.add(key)


def run_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0, "invalid": 0}
    for row in rows:
        pred = str(row.get("pred", "")).strip().upper()
        if row["mode"] == "property_tests" and pred in {"YES", "NO"}:
            details = json.loads(row["raw"])
            pred = details["verdict"]
        if pred not in {"YES", "NO"}:
            counts["invalid"] += 1
        elif row["label"] == 1:
            counts["TP" if pred == "YES" else "FN"] += 1
        else:
            counts["FP" if pred == "YES" else "TN"] += 1
    tp, tn, fp, fn = (counts[key] for key in ("TP", "TN", "FP", "FN"))
    decided = tp + tn + fp + fn
    return {
        **counts,
        "total_samples": len(rows),
        "accuracy": (tp + tn) / decided if decided else None,
        "FPR": fp / (fp + tn) if fp + tn else None,
        "FNR": fn / (fn + tp) if fn + tp else None,
        "decision_coverage": decided / len(rows) if rows else None,
    }


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["model"], row["method"]), []).append(row)
    result = []
    for (dataset, model, method), group in sorted(groups.items()):
        summary: dict[str, Any] = {
            "dataset": dataset, "model": model, "method": method, "repetitions": len(group),
        }
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            summary[f"{metric}_n"] = len(values)
            summary[f"{metric}_mean"] = statistics.mean(values) if values else None
            summary[f"{metric}_variance"] = statistics.variance(values) if len(values) > 1 else None
        result.append(summary)
    return result


def write_results(output_dir: Path, per_run: list[dict[str, Any]]) -> None:
    summaries = aggregate(per_run)
    run_fields = ["dataset", "model", "method", "repetition", "TP", "TN", "FP", "FN",
                  "invalid", "total_samples", *METRICS]
    summary_fields = ["dataset", "model", "method", "repetitions"] + [
        f"{metric}_{suffix}" for metric in METRICS for suffix in ("n", "mean", "variance")
    ]
    for filename, rows, fields in (
        ("per_run_metrics.csv", per_run, run_fields),
        ("aggregate_metrics.csv", summaries, summary_fields),
    ):
        path = output_dir / filename
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    table = ["| Dataset | Model | Method | Runs | Accuracy mean / variance | FPR mean / variance | FNR mean / variance | Coverage mean / variance |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summaries:
        def display(value: float | None) -> str:
            return f"{value:.4f}" if value is not None else "N/A"

        cells = [f"{display(row[f'{metric}_mean'])} / {display(row[f'{metric}_variance'])}" for metric in METRICS]
        table.append(f"| {row['dataset']} | {row['model']} | {row['method']} | {row['repetitions']} | " + " | ".join(cells) + " |")
    path = output_dir / "table.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(table) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args() -> str | None:
    """Parse command-line arguments. Returns the optional model name."""
    parser = argparse.ArgumentParser(
        description="Run repeated baseline experiments (loads other settings from config file)",
        epilog="Examples:\n"
               "  python code/run_repeated_experiments.py                # Run all models\n"
               "  python code/run_repeated_experiments.py --model gpt-4o  # Run only gpt-4o",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Run only this specific model (by default runs all models from config)"
    )
    args = parser.parse_args()
    return args.model


def main() -> None:
    # Parse optional --model argument
    selected_model = parse_args()
    
    # Load config from file
    args = load_config(CONFIG_PATH)
    
    # Filter models if --model was specified
    if selected_model:
        if selected_model not in args.models:
            raise ValueError(f"Model '{selected_model}' not found in config. Available models: {args.models}")
        models_to_run = [selected_model]
        print(f"[CONFIG] Running only model: {selected_model}", flush=True)
    else:
        models_to_run = args.models
        print(f"[CONFIG] Running all {len(args.models)} models from config", flush=True)

    expected_by_dataset = {}
    dataset_manifest = []
    for name, path in args.datasets.items():
        path = path.resolve()
        data = load_data(str(path))
        if not isinstance(data, list) or not data:
            raise ValueError(f"{name}: dataset must be a non-empty list of paired tasks")
        for item in data:
            if (not isinstance(item, dict) or not isinstance(item.get("task_id"), (str, int))
                    or not str(item["task_id"]).strip()
                    or any(not isinstance(item.get(field), str) or not item[field].strip()
                           for field in ("canonical_solution", "buggy_solution"))):
                raise ValueError(f"{name}: every task must have an ID and both non-empty solutions")
        task_ids = [item["task_id"] for item in data]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError(f"{name}: dataset has duplicate task IDs")
        samples = expand_paired_dataset(data)
        if args.max_items:
            samples = samples[:args.max_items]
        expected = {(sample["task_id"], sample["variant"], mode): sample["label"]
                    for sample in samples for mode in args.methods}
        if not samples or len(expected) != len(samples) * len(args.methods):
            raise ValueError(f"{name}: dataset is empty or has duplicate task IDs")
        expected_by_dataset[name] = expected
        dataset_manifest.append({"name": name, "path": str(path), "sha256": file_hash(path)})

    fixture = args.property_fixture.resolve()
    manifest = {
        "datasets": dataset_manifest, "models": args.models, "methods": args.methods,
        "repetitions": args.repetitions, "max_items": args.max_items,
        "num_unit_tests": args.num_unit_tests, "property_extractor": args.property_extractor,
        "property_fixture": str(fixture), "properties_per_task": args.properties_per_task,
        "property_max_examples": args.property_max_examples, "property_timeout": args.property_timeout,
        "source_sha256": {
            filename: file_hash(Path(__file__).with_name(filename))
            for filename in ("run_repeated_experiments.py", "main.py", "model.py", "utils.py", "property_pipeline.py")
        },
    }
    if "property_tests" in args.methods and args.property_extractor == "fixture":
        manifest["property_fixture_sha256"] = file_hash(fixture)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "experiment_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            pass
            # raise ValueError("Experiment configuration or dataset changed; use a new output directory")
    else:
        if any(output_dir.iterdir()):
            raise ValueError(f"{output_dir} is not empty and has no experiment manifest")
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(manifest_path)

    per_run: list[dict[str, Any]] = []
    runner = Path(__file__).with_name("main.py")
    for dataset in dataset_manifest:
        name = dataset["name"]
        expected = expected_by_dataset[name]
        for model in models_to_run:  # Use filtered list instead of all models
            for repetition in range(1, args.repetitions + 1):
                run_dir = output_dir / name / f"repeat_{repetition:02d}"
                checkpoint = run_dir / f"{name}__{model}__baseline.jsonl"
                rows = checkpoint_rows(checkpoint)
                validate_rows(rows, expected, name, model)
                if len(rows) < len(expected):
                    command = [
                        sys.executable, str(runner), "--dataset", dataset["path"], "--benchmark", name,
                        "--out_dir", str(run_dir), "--models", model, "--prompt_modes", *args.methods,
                        "--delay", str(args.delay), "--max_items", str(args.max_items),
                        "--num_unit_tests", str(args.num_unit_tests), "--property_extractor", args.property_extractor,
                        "--property_fixture", str(fixture), "--properties_per_task", str(args.properties_per_task),
                        "--property_max_examples", str(args.property_max_examples), "--property_timeout", str(args.property_timeout),
                    ]
                    print(f"[RUN] dataset={name} model={model} repetition={repetition}", flush=True)
                    subprocess.run(command, check=True, cwd=ROOT)
                    rows = checkpoint_rows(checkpoint)
                    validate_rows(rows, expected, name, model)
                    if len(rows) != len(expected):
                        raise RuntimeError(f"Incomplete checkpoint after runner exited: {checkpoint}")
                else:
                    print(f"[RESUME] completed {checkpoint}", flush=True)
                for method in args.methods:
                    per_run.append({
                        "dataset": name, "model": model, "method": method, "repetition": repetition,
                        **run_metrics([row for row in rows if row["mode"] == method]),
                    })
                write_results(output_dir, per_run)
    print(f"[DONE] results and table: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
