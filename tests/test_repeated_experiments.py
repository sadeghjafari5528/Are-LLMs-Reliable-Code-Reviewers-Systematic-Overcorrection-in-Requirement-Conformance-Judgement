import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

import main as baseline
import run_repeated_experiments as experiment


def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: object) -> Path:
    config = json.loads(experiment.CONFIG_PATH.read_text(encoding="utf-8"))
    config.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(experiment, "CONFIG_PATH", path)
    monkeypatch.setattr(sys, "argv", ["runner"])
    return path


def test_metrics_and_sample_variance_handle_inconclusive() -> None:
    rows = [
        {"mode": "direct", "label": 1, "pred": "YES"},
        {"mode": "direct", "label": 0, "pred": "YES"},
        {"mode": "property_tests", "label": 1, "pred": "NO",
         "raw": json.dumps({"verdict": "INCONCLUSIVE"})},
    ]
    metrics = experiment.run_metrics(rows)
    assert metrics["accuracy"] == 0.5
    assert metrics["FPR"] == 1
    assert metrics["FNR"] == 0
    assert metrics["decision_coverage"] == pytest.approx(2 / 3)
    assert metrics["invalid"] == 1
    base = {"dataset": "d", "model": "m", "method": "direct", **metrics}
    summary = experiment.aggregate([base, {**base, "accuracy": 1.0, "FNR": None}])[0]
    assert summary["accuracy_mean"] == 0.75
    assert summary["accuracy_variance"] == 0.125
    assert summary["FNR_n"] == 1
    assert summary["FNR_variance"] is None


def test_recovers_only_truncated_last_checkpoint_line(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    path.write_bytes(b'{"a": 1}\n{"a":')
    assert experiment.checkpoint_rows(path) == [{"a": 1}]
    assert path.read_bytes() == b'{"a": 1}\n'
    assert path.with_name(path.name + ".interrupted").read_bytes() == b'{"a":'
    path.write_bytes(b'bad\n{"a": 1}\n')
    with pytest.raises(ValueError, match="line 1"):
        experiment.checkpoint_rows(path)


def test_resumes_partial_runs_and_preserves_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({
        "task_id": "task/1", "text": "test", "canonical_solution": "pass", "buggy_solution": "pass",
    }) + "\n")
    output = tmp_path / "out"
    configure(tmp_path, monkeypatch, datasets={"example": str(dataset)}, models=["gpt-test", "vendor/model"],
              methods=["direct", "full"], repetitions=2, output_dir=str(output))
    calls = []

    def fake_run(command: list[str], **kwargs: object) -> None:
        def value(flag: str) -> str:
            return command[command.index(flag) + 1]

        model = value("--models")
        run_dir = Path(value("--out_dir"))
        checkpoint = run_dir / f"example__{model}__baseline.jsonl"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        existing = experiment.checkpoint_rows(checkpoint)
        keys = {(row["variant"], row["mode"]) for row in existing}
        calls.append((model, run_dir.name, len(existing)))
        with checkpoint.open("a", encoding="utf-8") as file:
            for variant, label in (("canonical", 1), ("buggy", 0)):
                for mode in ("direct", "full"):
                    if (variant, mode) in keys:
                        continue
                    file.write(json.dumps({
                        "benchmark": "example", "model": model, "mode": mode, "task_id": "task/1",
                        "variant": variant, "label": label, "pred": "YES" if label else "NO",
                    }) + "\n")
                    if model == "gpt-test" and run_dir.name == "repeat_02" and not existing:
                        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(experiment.subprocess, "run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        experiment.main()
    assert (output / "table.md").exists()
    experiment.main()
    assert sorted(calls) == sorted([
        ("gpt-test", "repeat_01", 0), ("gpt-test", "repeat_02", 0),
        ("gpt-test", "repeat_02", 1), ("vendor/model", "repeat_01", 0),
        ("vendor/model", "repeat_02", 0),
    ])
    with (output / "aggregate_metrics.csv").open(newline="") as file:
        summaries = list(csv.DictReader(file))
    assert len(summaries) == 4
    assert all(row["repetitions"] == "2" and float(row["accuracy_mean"]) == 1 for row in summaries)
    assert len(list(csv.DictReader((output / "per_run_metrics.csv").open(newline="")))) == 8
    experiment.main()
    assert len(calls) == 5
    manifest_path = output / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    experiment.main()
    assert len(calls) == 5
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["source_sha256"]["run_repeated_experiments.py"] == experiment.file_hash(Path(experiment.__file__))
    dataset.write_text(dataset.read_text() + "\n")
    with pytest.raises(ValueError, match="configuration or dataset changed"):
        experiment.main()


def test_real_baseline_integration_with_all_methods(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = {}
    for name in ("first", "second"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps({
            "task_id": name, "text": "test", "canonical_solution": "pass", "buggy_solution": "pass",
        }) + "\n")
        datasets[name] = str(path)
    output = tmp_path / "out"
    configure(tmp_path, monkeypatch, datasets=datasets, models=["gpt-test"], output_dir=str(output), delay=0)

    class FakeModel:
        def check_requirement(self, prompt: str) -> str:
            return "YES"

    monkeypatch.setattr(baseline, "build_model", lambda name: FakeModel())
    monkeypatch.setattr(baseline, "evaluate_reference_output_tests", lambda *args: ("YES", {}))
    monkeypatch.setattr(baseline, "evaluate_property_tests",
                        lambda *args: ("NO", {"verdict": "INCONCLUSIVE"}))

    def run_baseline(command: list[str], **kwargs: object) -> None:
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", command[1:])
            baseline.main()

    monkeypatch.setattr(experiment.subprocess, "run", run_baseline)
    experiment.main()
    with (output / "aggregate_metrics.csv").open(newline="") as file:
        summaries = list(csv.DictReader(file))
    assert len(summaries) == 10
    assert all(row["repetitions"] == "5" for row in summaries)
    properties = [row for row in summaries if row["method"] == "property_tests"]
    assert all(row["accuracy_mean"] == "" and float(row["decision_coverage_mean"]) == 0 for row in properties)
    assert len(experiment.checkpoint_rows(output / "first/repeat_05/first__gpt-test__baseline.jsonl")) == 10


def test_config_validation_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = configure(tmp_path, monkeypatch, models=["gpt-test"])
    config = json.loads(path.read_text(encoding="utf-8"))
    assert experiment.load_config(path).models == ["gpt-test"]
    config["models"] = ["gemini-test"]
    path.write_text(json.dumps(config), encoding="utf-8")
    assert experiment.load_config(path).models == ["gemini-test"]
    config["repetitions"] = 0
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="repetitions"):
        experiment.load_config(path)
    config["repetitions"] = 5
    config["methods"] = ["typo"]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="methods"):
        experiment.load_config(path)
    monkeypatch.setattr(sys, "argv", ["runner", "--models", "gpt-test"])
    with pytest.raises(SystemExit, match="takes no arguments"):
        experiment.main()
