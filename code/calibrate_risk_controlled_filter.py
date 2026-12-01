#!/usr/bin/env python3
"""Calibrate and cross-validate an interpretable risk-controlled Full filter."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from property_pipeline import ROOT, write_csv, write_json


DATASETS = (
    ("humaneval", ROOT / "outputs/full_judge_all/humaneval/humaneval__gpt-4o__baseline.jsonl", ROOT / "outputs/property_full_experiment/repeat_01/predictions.csv"),
    ("mbpp", ROOT / "outputs/full_judge_all/mbpp/mbpp__gpt-4o__baseline.jsonl", ROOT / "outputs/property_mbpp_experiment/repeat_01/predictions.csv"),
    ("quixbugs", ROOT / "outputs/full_judge_all/quixbugs/quixbugs__gpt-4o__baseline.jsonl", ROOT / "outputs/property_quixbugs_experiment/repeat_01/predictions.csv"),
)


Record = dict[str, Any]
Policy = Callable[[Record], str]


def policies() -> dict[str, Policy]:
    result: dict[str, Policy] = {
        "full": lambda r: r["full"],
        "property_filter": lambda r: "YES" if r["full"] == "YES" or r["proposed"] == "YES" else "NO",
        "dual_evidence": lambda r: "YES" if r["full"] == "YES" or (r["proposed"] == "YES" and r["examples"] == "YES") else "NO",
    }
    for threshold in range(2, 5):
        result[f"min_{threshold}_properties"] = lambda r, k=threshold: "YES" if r["full"] == "YES" or (r["proposed"] == "YES" and r["properties_used"] >= k) else "NO"
        result[f"dual_evidence_min_{threshold}"] = lambda r, k=threshold: "YES" if r["full"] == "YES" or (r["proposed"] == "YES" and r["examples"] == "YES" and r["properties_used"] >= k) else "NO"
    return result


def load_records() -> list[Record]:
    records: list[Record] = []
    for dataset, full_path, property_path in DATASETS:
        full_rows = [json.loads(line) for line in full_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        with property_path.open(encoding="utf-8-sig", newline="") as stream:
            property_rows = list(csv.DictReader(stream))
        by_method = {
            method: {(row["task_id"], row["variant"]): row for row in property_rows if row["method"] == method}
            for method in ("baseline_examples", "proposed")
        }
        for row in full_rows:
            key = (str(row["task_id"]), str(row["variant"]))
            proposed, example = by_method["proposed"][key], by_method["baseline_examples"][key]
            records.append({
                "dataset": dataset, "task_id": key[0], "variant": key[1],
                "label": int(row["label"]), "full": str(row["pred"]).upper(),
                "proposed": proposed["pred"].upper(), "examples": example["pred"].upper(),
                "properties_used": int(proposed["properties_used"]),
            })
    return records


def score(records: list[Record], policy: Policy) -> dict[str, float | int]:
    tp = fn = fp = tn = 0
    for record in records:
        pred, label = policy(record), record["label"]
        if label == 1 and pred == "YES": tp += 1
        elif label == 1: fn += 1
        elif pred == "YES": fp += 1
        else: tn += 1
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return {
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "FNR": fn / (tp + fn) if tp + fn else 0.0,
        "FPR": fp / (fp + tn) if fp + tn else 0.0,
        "accuracy": (tp + tn) / len(records) if records else 0.0,
        "balanced_accuracy": (tpr + tnr) / 2,
    }


def choose_policy(records: list[Record], fpr_cap: float) -> tuple[str, list[dict[str, Any]]]:
    candidates = []
    for name, policy in policies().items():
        candidates.append({"policy": name, **score(records, policy)})
    eligible = [row for row in candidates if float(row["FPR"]) <= fpr_cap]
    pool = eligible or candidates
    selected = min(
        pool,
        key=lambda row: (
            -float(row["balanced_accuracy"]),
            float(row["FPR"]),
            float(row["FNR"]),
            str(row["policy"]),
        ),
    )
    return str(selected["policy"]), candidates


def task_folds(records: list[Record], folds: int, seed: int) -> dict[tuple[str, str], int]:
    by_dataset: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record["task_id"] not in by_dataset[record["dataset"]]:
            by_dataset[record["dataset"]].append(record["task_id"])
    assignment: dict[tuple[str, str], int] = {}
    for dataset, task_ids in sorted(by_dataset.items()):
        task_ids.sort()
        random.Random(seed + sum(map(ord, dataset))).shuffle(task_ids)
        for index, task_id in enumerate(task_ids):
            assignment[(dataset, task_id)] = index % folds
    return assignment


def exact_mcnemar(better: int, worse: int) -> float:
    total, smaller = better + worse, min(better, worse)
    if total == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(total, index) for index in range(smaller + 1)) / (2 ** total))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fpr-cap", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/full_judge_all/risk_controlled")
    args = parser.parse_args()
    if args.folds < 2 or not 0 <= args.fpr_cap <= 1:
        raise SystemExit("folds must be >=2 and fpr-cap in [0,1]")

    records = load_records()
    assignments = task_folds(records, args.folds, args.seed)
    policy_map = policies()
    fold_rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    for fold in range(args.folds):
        calibration = [r for r in records if assignments[(r["dataset"], r["task_id"])] != fold]
        test = [r for r in records if assignments[(r["dataset"], r["task_id"])] == fold]
        selected, candidates = choose_policy(calibration, args.fpr_cap)
        calibration_score = next(row for row in candidates if row["policy"] == selected)
        test_score = score(test, policy_map[selected])
        fold_rows.append({
            "fold": fold, "selected_policy": selected,
            "calibration_tasks": len({(r['dataset'], r['task_id']) for r in calibration}),
            "test_tasks": len({(r['dataset'], r['task_id']) for r in test}),
            "calibration_FPR": round(float(calibration_score["FPR"]), 6),
            "calibration_FNR": round(float(calibration_score["FNR"]), 6),
            "test_FPR": round(float(test_score["FPR"]), 6),
            "test_FNR": round(float(test_score["FNR"]), 6),
            "test_accuracy": round(float(test_score["accuracy"]), 6),
        })
        for record in test:
            pred = policy_map[selected](record)
            predictions.append({**record, "fold": fold, "selected_policy": selected, "risk_controlled_pred": pred})

    overall = score(predictions, lambda r: r["risk_controlled_pred"])
    full_score = score(predictions, lambda r: r["full"])
    better = worse = 0
    for row in predictions:
        full_correct = (row["full"] == "YES") == (row["label"] == 1)
        filtered_correct = (row["risk_controlled_pred"] == "YES") == (row["label"] == 1)
        better += filtered_correct and not full_correct
        worse += full_correct and not filtered_correct
    final_policy, candidate_rows = choose_policy(records, args.fpr_cap)
    summary = {
        "protocol": "task-level stratified cross-validation",
        "folds": args.folds, "fpr_cap": args.fpr_cap, "seed": args.seed,
        "selected_policy_counts": dict(Counter(row["selected_policy"] for row in fold_rows)),
        "out_of_fold_metrics": {key: round(float(value), 6) if isinstance(value, float) else value for key, value in overall.items()},
        "full_metrics_on_same_rows": {key: round(float(value), 6) if isinstance(value, float) else value for key, value in full_score.items()},
        "beneficial_changes": better, "harmful_changes": worse,
        "mcnemar_exact_p": exact_mcnemar(better, worse),
        "deployment_policy_selected_on_all_available_calibration_data": final_policy,
        "warning": "Existing evaluation outputs were previously inspected; use a new untouched split/model for confirmatory reporting.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "fold_selections.csv", fold_rows)
    write_csv(args.output_dir / "out_of_fold_predictions.csv", predictions)
    write_csv(args.output_dir / "candidate_policies_all_data.csv", candidate_rows)
    write_json(args.output_dir / "risk_controlled_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
