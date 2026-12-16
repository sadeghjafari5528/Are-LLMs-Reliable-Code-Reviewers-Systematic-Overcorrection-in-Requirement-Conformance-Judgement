import ast
import json
import sys
from pathlib import Path

import main as baseline
import pytest

from property_pipeline import (
    Confusion,
    DEFAULT_FIXTURE,
    add_confusion,
    entry_point,
    generate_cases,
    greedy_set_cover,
    json_cell,
    json_safe,
    load_fixture,
    run_property,
    verdict_for,
)


def test_fixture_has_structured_properties() -> None:
    properties = load_fixture(DEFAULT_FIXTURE, ["Python/0", "Python/3"])
    assert len(properties) == 8
    assert {prop["family"] for prop in properties} >= {"oracle", "boundary", "spurious"}
    assert all(prop["input_conditions"] and prop["expected_behavior"] for prop in properties)


def test_greedy_set_cover_counts_only_new_bugs() -> None:
    selected, covered = greedy_set_cover(
        {
            "wide": {"bug-1", "bug-2"},
            "duplicate": {"bug-1", "bug-2"},
            "new": {"bug-3"},
        },
        {"bug-1", "bug-2", "bug-3"},
        budget=2,
        target=1.0,
    )
    assert selected == ["duplicate", "new"]
    assert covered == {"bug-1", "bug-2", "bug-3"}


def test_confusion_uses_fp_for_accepting_buggy_code() -> None:
    confusion = Confusion()
    add_confusion(confusion, label=0, verdict="YES")
    add_confusion(confusion, label=1, verdict="NO")
    add_confusion(confusion, label=0, verdict="NO")
    add_confusion(confusion, label=1, verdict="YES")
    assert (confusion.tp, confusion.fn, confusion.fp, confusion.tn) == (1, 1, 1, 1)
    assert confusion.fpr == pytest.approx(0.5)
    assert confusion.fnr == pytest.approx(0.5)


def test_hypothesis_inputs_and_property_run_in_child_processes() -> None:
    prop = {
        "property_id": "double_oracle",
        "strategy": "st.tuples(st.integers(min_value=-5, max_value=5))",
        "check": "result == args[0] * 2",
    }
    cases = generate_cases(prop, max_examples=10, timeout_s=5.0)
    passing = run_property("def double(x):\n    return x * 2\n", "double", prop, cases, 5.0)
    failing = run_property("def double(x):\n    return x + 2\n", "double", prop, cases, 5.0)
    assert passing.status == "passed"
    assert failing.status == "failed"
    assert verdict_for([passing]) == "YES"
    assert verdict_for([failing]) == "NO"


def test_empty_evidence_is_inconclusive() -> None:
    assert verdict_for([]) == "INCONCLUSIVE"


def test_declaration_name_wins_over_incorrect_dataset_entry_point() -> None:
    item = {"declaration": "def snake_name(x):\n", "entry_point": "SnakeName"}
    assert entry_point(item) == "snake_name"


def test_unary_list_annotation_adapts_llm_tuple_of_elements() -> None:
    prop = {
        "property_id": "unary_list_shape",
        "strategy": "unused",
        "check": "result is True",
        "call_args": "args",
    }
    code = (
        "from typing import List\n"
        "def has_negative(values: List[int]) -> bool:\n"
        "    return any(value < 0 for value in values)\n"
    )
    result = run_property(code, "has_negative", prop, [(1, -2, 3)], 5.0)
    assert result.status == "passed"


def test_json_cell_handles_mixed_dictionary_keys_and_sets() -> None:
    value = {1: {"x", 2}, "1": (3, 4)}
    encoded = json_cell(value)
    assert isinstance(encoded, str)
    assert ast.literal_eval(json.loads(encoded)) == value


def test_json_safe_converts_tuple_keys_and_nested_sets() -> None:
    assert json_safe({(1, 2): {"values": {3, 4}}}) == {
        "(1, 2)": {"values": [3, 4]},
    }


def test_property_counterexamples_are_checkpointed_and_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({
        "task_id": "task/1",
        "text": "Return one.",
        "declaration": "def target(value):\n",
        "canonical_solution": "    return 1\n",
        "buggy_solution": "    return 0\n",
    }) + "\n")
    fixture = tmp_path / "properties.json"
    common = {
        "family": "oracle",
        "description": "Check the output",
        "input_conditions": "any input",
        "expected_behavior": "match the expected result",
        "strategy": "unused",
    }
    fixture.write_text(json.dumps({"tasks": {"task/1": [
        {**common, "property_id": "invalid", "check": "result == 0"},
        {**common, "property_id": "valid", "check": "result == 1"},
    ]}}))
    counterexample = {(1, 2): {"values": {3, 4}}, 1: "number", "1": "string"}

    class FakeModel:
        def check_requirement(self, _prompt: str) -> str:
            raise AssertionError("Fixture-based property tests should not call the model")

    monkeypatch.setattr(baseline, "build_model", lambda _name: FakeModel())
    monkeypatch.setattr(baseline, "generate_cases", lambda *_args: [(counterexample,)])
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--dataset", str(dataset), "--benchmark", "example",
        "--out_dir", str(tmp_path / "out"), "--models", "gpt-test",
        "--prompt_modes", "property_tests", "--property_extractor", "fixture",
        "--property_fixture", str(fixture), "--delay", "0",
    ])
    baseline.main()
    checkpoint = tmp_path / "out" / "example__gpt-test__baseline.jsonl"
    rows = [json.loads(line) for line in checkpoint.read_text().splitlines()]
    assert len(rows) == 2
    canonical = json.loads(rows[0]["raw"])
    buggy = json.loads(rows[1]["raw"])
    assert canonical["properties"][0]["status"] == "failed"
    assert buggy["execution"][0]["status"] == "failed"
    assert rows[0]["pred"] == "YES"
    assert rows[1]["pred"] == "NO"
    assert ast.literal_eval(canonical["properties"][0]["counterexample"][0]) == counterexample
    assert ast.literal_eval(buggy["execution"][0]["counterexample"][0]) == counterexample

    baseline.main()
    assert [json.loads(line) for line in checkpoint.read_text().splitlines()] == rows
