import json

from main import load_task_id_filter
from run_full_judge_all import metrics


def test_load_task_ids_from_manifest(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"evaluation_task_ids": ["A", "B"]}), encoding="utf-8")
    assert load_task_id_filter(path) == {"A", "B"}


def test_full_metrics_confusion_matrix() -> None:
    rows = [
        {"mode": "full", "label": 1, "pred": "YES"},
        {"mode": "full", "label": 1, "pred": "NO"},
        {"mode": "full", "label": 0, "pred": "YES"},
        {"mode": "full", "label": 0, "pred": "NO"},
    ]
    result = metrics(rows, "test")
    assert (result["TP"], result["FN"], result["FP"], result["TN"]) == (1, 1, 1, 1)
