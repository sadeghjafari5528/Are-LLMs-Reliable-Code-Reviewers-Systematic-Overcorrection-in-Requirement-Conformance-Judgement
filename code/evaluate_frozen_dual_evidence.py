#!/usr/bin/env python3
"""Apply the frozen dual-evidence policy to a confirmatory Full-judge run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from property_pipeline import ROOT, write_csv, write_json


PROPERTY_OUTPUTS = {
    "humaneval": ROOT / "outputs/property_full_experiment/repeat_01/predictions.csv",
    "mbpp": ROOT / "outputs/property_mbpp_experiment/repeat_01/predictions.csv",
    "quixbugs": ROOT / "outputs/property_quixbugs_experiment/repeat_01/predictions.csv",
}


def score(rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    tp = fn = fp = tn = 0
    for row in rows:
        label, pred = int(row["label"]), row["filtered_pred"]
        if label == 1 and pred == "YES": tp += 1
        elif label == 1: fn += 1
        elif pred == "YES": fp += 1
        else: tn += 1
    return {
        "dataset": dataset, "policy": "frozen_dual_evidence",
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "FNR": round(fn / (tp + fn), 6), "FPR": round(fp / (fp + tn), 6),
        "accuracy": round((tp + tn) / len(rows), 6), "total_samples": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--full-output-dir", type=Path, required=True)
    args = parser.parse_args()
    all_rows: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for dataset, property_path in PROPERTY_OUTPUTS.items():
        full_path = args.full_output_dir / dataset / f"{dataset}__{args.model}__baseline.jsonl"
        full_rows = [json.loads(line) for line in full_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        with property_path.open(encoding="utf-8-sig", newline="") as stream:
            property_rows = list(csv.DictReader(stream))
        by_method = {
            method: {(row["task_id"], row["variant"]): row["pred"].upper() for row in property_rows if row["method"] == method}
            for method in ("baseline_examples", "proposed")
        }
        dataset_rows = []
        for row in full_rows:
            if row.get("mode") != "full": continue
            key = (str(row["task_id"]), str(row["variant"]))
            full_pred = str(row["pred"]).upper()
            examples, proposed = by_method["baseline_examples"][key], by_method["proposed"][key]
            filtered = "YES" if full_pred == "YES" or (examples == "YES" and proposed == "YES") else "NO"
            dataset_rows.append({
                "dataset": dataset, "task_id": key[0], "variant": key[1], "label": int(row["label"]),
                "full_pred": full_pred, "example_pred": examples, "property_pred": proposed,
                "filtered_pred": filtered,
            })
        all_rows.extend(dataset_rows)
        metrics.append(score(dataset_rows, dataset))
    metrics.append(score(all_rows, "all"))
    args.full_output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.full_output_dir / "frozen_dual_evidence_predictions.csv", all_rows)
    write_csv(args.full_output_dir / "frozen_dual_evidence_metrics.csv", metrics)
    write_json(args.full_output_dir / "frozen_dual_evidence_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
