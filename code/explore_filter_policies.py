#!/usr/bin/env python3
"""Exploratory comparison of conservative Full-verdict filter policies."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from property_pipeline import ROOT, write_csv


DATASETS = (
    ("humaneval", ROOT / "outputs/full_judge_all/humaneval/humaneval__gpt-4o__baseline.jsonl", ROOT / "outputs/property_full_experiment/repeat_01/predictions.csv"),
    ("mbpp", ROOT / "outputs/full_judge_all/mbpp/mbpp__gpt-4o__baseline.jsonl", ROOT / "outputs/property_mbpp_experiment/repeat_01/predictions.csv"),
    ("quixbugs", ROOT / "outputs/full_judge_all/quixbugs/quixbugs__gpt-4o__baseline.jsonl", ROOT / "outputs/property_quixbugs_experiment/repeat_01/predictions.csv"),
)


def evaluate(predictions: list[tuple[int, str]]) -> dict[str, float | int]:
    tp = fn = fp = tn = 0
    for label, pred in predictions:
        if label == 1 and pred == "YES": tp += 1
        elif label == 1: fn += 1
        elif pred == "YES": fp += 1
        else: tn += 1
    return {
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "FNR": round(fn / (tp + fn), 6),
        "FPR": round(fp / (fp + tn), 6),
        "accuracy": round((tp + tn) / len(predictions), 6),
        "balanced_accuracy": round(((tp / (tp + fn)) + (tn / (tn + fp))) / 2, 6),
    }


def main() -> None:
    records = []
    for dataset, full_path, property_path in DATASETS:
        full = [json.loads(line) for line in full_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        with property_path.open(encoding="utf-8-sig", newline="") as stream:
            prop_rows = list(csv.DictReader(stream))
        by_method = {
            method: {(r["task_id"], r["variant"]): r for r in prop_rows if r["method"] == method}
            for method in ("baseline_examples", "proposed")
        }
        for row in full:
            key = (str(row["task_id"]), str(row["variant"]))
            proposed = by_method["proposed"][key]
            example = by_method["baseline_examples"][key]
            records.append({
                "dataset": dataset, "label": int(row["label"]), "full": row["pred"],
                "proposed": proposed["pred"], "examples": example["pred"],
                "properties_used": int(proposed["properties_used"]),
            })

    policies = {
        "full": lambda r: r["full"],
        "current_property_filter": lambda r: "YES" if r["full"] == "YES" or r["proposed"] == "YES" else "NO",
        "example_gate": lambda r: "YES" if r["full"] == "YES" or (r["proposed"] == "YES" and r["examples"] == "YES") else "NO",
    }
    for threshold in range(2, 5):
        policies[f"min_{threshold}_properties"] = lambda r, k=threshold: "YES" if r["full"] == "YES" or (r["proposed"] == "YES" and r["properties_used"] >= k) else "NO"
        policies[f"example_gate_min_{threshold}"] = lambda r, k=threshold: "YES" if r["full"] == "YES" or (r["proposed"] == "YES" and r["examples"] == "YES" and r["properties_used"] >= k) else "NO"

    rows = []
    for name, policy in policies.items():
        result = evaluate([(r["label"], policy(r)) for r in records])
        rows.append({"policy": name, **result})
    rows.sort(key=lambda row: (-float(row["balanced_accuracy"]), float(row["FPR"])))
    write_csv(ROOT / "outputs/full_judge_all/filter_policy_exploration.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
