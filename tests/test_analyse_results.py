import csv
import json
import sys
from pathlib import Path

import pytest

import analyse_results as analysis
from run_repeated_experiments import file_hash


def setup_experiment(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({
        "task_id": "task/1", "canonical_solution": "pass", "buggy_solution": "pass",
    }) + "\n", encoding="utf-8")
    output = tmp_path / "results"
    output.mkdir()
    (output / "experiment_manifest.json").write_text(json.dumps({
        "datasets": [{"name": "example", "path": str(dataset), "sha256": file_hash(dataset)}],
        "models": ["vendor/model", "not-started"],
        "methods": ["direct", "property_tests"],
        "repetitions": 2,
        "max_items": 0,
    }), encoding="utf-8")
    return output, dataset


def checkpoint(output: Path, repetition: int, rows: list[dict], tail: bytes = b"") -> Path:
    path = output / "example" / f"repeat_{repetition:02d}" / "example__vendor/model__baseline.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows) + tail)
    return path


def row(variant: str, mode: str, pred: str, raw: str = "") -> dict:
    return {
        "benchmark": "example", "model": "vendor/model", "task_id": "task/1",
        "variant": variant, "label": 1 if variant == "canonical" else 0,
        "mode": mode, "pred": pred, "raw": raw,
    }


def test_analyzes_partial_checkpoints_without_modifying_them(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    output, _ = setup_experiment(tmp_path)
    first = checkpoint(output, 1, [
        row("canonical", "direct", "YES"),
        row("buggy", "direct", "YES"),
        row("canonical", "property_tests", "NO", json.dumps({"verdict": "INCONCLUSIVE"})),
    ], b'{"incomplete":')
    checkpoint(output, 2, [row("canonical", "direct", "YES")])
    extra = output / "example/repeat_01/other__model__baseline.jsonl"
    extra.write_text("{}\n", encoding="utf-8")
    before = first.read_bytes()

    runs, summaries = analysis.analyze(output)
    assert first.read_bytes() == before
    assert "unterminated" in capsys.readouterr().err
    direct = [r for r in runs if r["method"] == "direct"]
    assert [(r["status"], r["total_samples"]) for r in direct] == [("complete", 2), ("partial", 1)]
    properties = next(r for r in runs if r["method"] == "property_tests")
    assert properties["invalid"] == 1
    assert properties["accuracy"] is None
    assert properties["decision_coverage"] == 0
    summary = next(r for r in summaries if r["model"] == "vendor/model" and r["method"] == "direct")
    assert (summary["started_runs"], summary["complete_runs"], summary["expected_runs"]) == (2, 1, 2)
    assert (summary["total_samples"], summary["expected_samples"]) == (3, 4)
    assert summary["accuracy_mean"] == 0.75
    assert summary["accuracy_variance"] == 0.125
    unstarted = next(r for r in summaries if r["model"] == "not-started")
    assert unstarted["started_runs"] == 0 and unstarted["accuracy_mean"] is None


def test_rejects_bad_rows_and_changed_dataset(tmp_path: Path) -> None:
    output, dataset = setup_experiment(tmp_path)
    path = checkpoint(output, 1, [row("canonical", "direct", "YES")] * 2)
    with pytest.raises(ValueError, match="duplicate"):
        analysis.analyze(output)
    path.write_bytes(b"not-json\n")
    with pytest.raises(ValueError, match="invalid JSON"):
        analysis.analyze(output)
    dataset.write_text(dataset.read_text() + "\n")
    with pytest.raises(ValueError, match="differs from the experiment manifest"):
        analysis.analyze(output)


def test_cli_saves_separate_csvs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    output, _ = setup_experiment(tmp_path)
    checkpoint(output, 1, [row("canonical", "direct", "YES")])
    save_dir = tmp_path / "analysis"
    monkeypatch.setattr(sys, "argv", ["analyse_results.py", "--output-dir", str(output), "--save-dir", str(save_dir)])
    analysis.main()
    assert "partial" in capsys.readouterr().out
    with (save_dir / "analysis_summary.csv").open(newline="", encoding="utf-8") as file:
        summaries = list(csv.DictReader(file))
    assert len(summaries) == 4
    assert summaries[0]["total_samples"] == "1"
    assert (save_dir / "analysis_per_run.csv").exists()


def test_empty_analysis_replaces_stale_per_run_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output, _ = setup_experiment(tmp_path)
    save_dir = tmp_path / "analysis"
    save_dir.mkdir()
    per_run = save_dir / "analysis_per_run.csv"
    per_run.write_text("stale,results\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["analyse_results.py", "--output-dir", str(output), "--save-dir", str(save_dir)])
    analysis.main()
    with per_run.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == analysis.RUN_FIELDS
        assert list(reader) == []


def test_dataset_tables_saved_by_default_with_model_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output, _ = setup_experiment(tmp_path)
    manifest_path = output / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["datasets"].append({**manifest["datasets"][0], "name": "second"})
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    checkpoint(output, 1, [row("canonical", "direct", "YES"), row("buggy", "direct", "YES")])
    checkpoint(output, 2, [row("canonical", "direct", "YES")])
    monkeypatch.setattr(sys, "argv", ["analyse_results.py", "--output-dir", str(output)])
    analysis.main()
    save_dir = output / "analysis"
    with (save_dir / "dataset_example.csv").open(newline="", encoding="utf-8") as file:
        headers, fields, direct, properties = list(csv.reader(file))
    count = len(analysis.SUMMARY_FIELDS)
    assert headers == ["model"] + ["vendor/model"] * count + ["not-started"] * count
    assert fields == ["method"] + analysis.SUMMARY_FIELDS * 2
    assert direct[0] == "direct" and properties[0] == "property_tests"
    direct_vendor = dict(zip(fields[1:count + 1], direct[1:count + 1]))
    direct_other = dict(zip(fields[count + 1:], direct[count + 1:]))
    assert direct_vendor["started_runs"] == "2"
    assert direct_vendor["complete_runs"] == "1"
    assert direct_vendor["total_samples"] == "3"
    assert direct_vendor["accuracy_mean"] == "0.75"
    assert direct_vendor["accuracy_variance"] == "0.125"
    assert direct_other["started_runs"] == "0" and direct_other["accuracy_mean"] == ""
    with (save_dir / "dataset_second.csv").open(newline="", encoding="utf-8") as file:
        second = list(csv.reader(file))
    assert len(second) == 4 and second[2][0] == "direct"
    assert second[2][1] == "0"
