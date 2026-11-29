#!/usr/bin/env python3
"""Evaluate validated properties as a conservative filter over Full NO verdicts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from property_pipeline import ROOT, write_csv, write_json


DATASETS = (
    ("humaneval", ROOT / "outputs/full_judge_all/humaneval/humaneval__gpt-4o__baseline.jsonl", ROOT / "outputs/property_full_experiment/repeat_01/predictions.csv"),
    ("mbpp", ROOT / "outputs/full_judge_all/mbpp/mbpp__gpt-4o__baseline.jsonl", ROOT / "outputs/property_mbpp_experiment/repeat_01/predictions.csv"),
    ("quixbugs", ROOT / "outputs/full_judge_all/quixbugs/quixbugs__gpt-4o__baseline.jsonl", ROOT / "outputs/property_quixbugs_experiment/repeat_01/predictions.csv"),
)


def confusion(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    tp = fn = fp = tn = 0
    for row in rows:
        label, pred = int(row["label"]), row["filtered_pred"]
        if label == 1 and pred == "YES": tp += 1
        elif label == 1: fn += 1
        elif pred == "YES": fp += 1
        else: tn += 1
    return {
        "dataset": dataset, "method": "full_plus_validated_property_filter",
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "FNR": round(fn / (tp + fn), 6), "FPR": round(fp / (fp + tn), 6),
        "accuracy": round((tp + tn) / len(rows), 6), "total_samples": len(rows),
        "healthy_rescued": sum(r["flipped"] and int(r["label"]) == 1 for r in rows),
        "buggy_wrongly_flipped": sum(r["flipped"] and int(r["label"]) == 0 for r in rows),
    }


def evaluate_dataset(full_path: Path, property_path: Path) -> list[dict[str, Any]]:
    full_rows = [json.loads(line) for line in full_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    with property_path.open(encoding="utf-8-sig", newline="") as stream:
        property_rows = list(csv.DictReader(stream))
    proposed = {
        (row["task_id"], row["variant"]): row["pred"]
        for row in property_rows if row["method"] == "proposed"
    }
    output: list[dict[str, Any]] = []
    for row in full_rows:
        if row.get("mode") != "full": continue
        key = (str(row["task_id"]), str(row["variant"]))
        if key not in proposed:
            raise ValueError(f"Missing proposed prediction for {key}")
        full_pred = str(row["pred"]).upper()
        property_pred = str(proposed[key]).upper()
        # Conservative mitigation: properties may only overturn a Full NO when
        # they positively accept. NO or INCONCLUSIVE preserves the Full verdict.
        filtered_pred = "YES" if full_pred == "YES" or property_pred == "YES" else "NO"
        output.append({
            "task_id": key[0], "variant": key[1], "label": int(row["label"]),
            "full_pred": full_pred, "property_pred": property_pred,
            "filtered_pred": filtered_pred,
            "flipped": full_pred == "NO" and filtered_pred == "YES",
        })
    return output


def main() -> None:
    output_dir = ROOT / "outputs/full_judge_all"
    all_rows: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for dataset, full_path, property_path in DATASETS:
        rows = evaluate_dataset(full_path, property_path)
        for row in rows: row["dataset"] = dataset
        all_rows.extend(rows)
        metrics.append(confusion(rows, dataset))
    metrics.append(confusion(all_rows, "all"))
    write_csv(output_dir / "full_property_filter_predictions.csv", all_rows)
    write_csv(output_dir / "full_property_filter_metrics.csv", metrics)
    write_json(output_dir / "full_property_filter_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
