import ast
import json
import sys
from pathlib import Path

import main as baseline
import pytest
from main import evaluate_reference_output_tests
from run_repeated_experiments import run_metrics


def test_python_literal_inputs_can_be_serialized_without_changing_execution() -> None:
    answers = iter([
        "<output_format>integer</output_format>\n"
        "<signature>def target(value) -> int:</signature>",
        "<code>def target(value) -> int:\n    return len(value)</code>",
        "<inputs>[{'args': [{'nested': {(1, 2): {b'x', b'y'}}, "
        "'values': [(1, 2), {3, 4}, b'abc', {1: 'number', '1': 'string'}, [5]]}], 'kwargs': {}}]</inputs>",
    ])

    pred, details = evaluate_reference_output_tests(
        lambda _prompt: next(answers),
        "Return the length.",
        "def target(value):\n    return len(value)",
        num_tests=1,
        delay=0,
    )

    saved = json.loads(json.dumps(details))
    assert pred == "YES"
    assert saved["execution"]["passed"] == 1
    value = saved["inputs"][0]["args"][0]
    assert ast.literal_eval(value["nested"]) == {(1, 2): {b"x", b"y"}}
    assert [ast.literal_eval(item) for item in value["values"][:4]] == [
        (1, 2), {3, 4}, b"abc", {1: "number", "1": "string"},
    ]
    assert value["values"][4] == [5]
    assert ast.literal_eval(saved["input_literals"][0]) == {
        "args": [{"nested": {(1, 2): {b"x", b"y"}},
                  "values": [(1, 2), {3, 4}, b"abc", {1: "number", "1": "string"}, [5]]}],
        "kwargs": {},
    }


def test_reference_input_checkpoint_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps({
        "task_id": "task/1", "text": "Return the length.",
        "canonical_solution": "def target(value):\n    return len(value)",
        "buggy_solution": "def target(value):\n    return len(value)",
    }) + "\n")
    output = tmp_path / "out"
    output.mkdir()
    checkpoint = output / "example__gpt-test__baseline.jsonl"
    original_row = {"task_id": "task/1", "variant": "canonical", "mode": "reference_output_tests"}
    checkpoint.write_text(json.dumps(original_row) + "\n")
    answers = iter([
        "<output_format>integer</output_format><signature>def target(value) -> int:</signature>",
        "<code>def target(value) -> int:\n    return len(value)</code>",
        "<inputs>[{'args': [{(1, 2): 3}], 'kwargs': {}}]</inputs>",
    ])

    class FakeModel:
        def check_requirement(self, _prompt: str) -> str:
            return next(answers)

    monkeypatch.setattr(baseline, "build_model", lambda _name: FakeModel())
    monkeypatch.setattr(sys, "argv", [
        "main.py", "--dataset", str(dataset), "--benchmark", "example", "--out_dir", str(output),
        "--models", "gpt-test", "--prompt_modes", "reference_output_tests",
        "--num_unit_tests", "1", "--delay", "0",
    ])
    baseline.main()
    rows = [json.loads(line) for line in checkpoint.read_text().splitlines()]
    assert rows[0] == original_row
    assert len(rows) == 2
    assert rows[1]["pred"] == "YES"
    assert json.loads(rows[1]["raw"])["execution"]["passed"] == 1

    baseline.main()
    assert [json.loads(line) for line in checkpoint.read_text().splitlines()] == rows
    assert json.loads((output / "example__gpt-test__baseline.json").read_text()) == rows


def test_invalid_model_signature_is_counted_as_a_negative_sample() -> None:
    def malformed_signature(_prompt: str) -> str:
        return "OUTPUT: an integer\nI return an integer."

    pred, details = evaluate_reference_output_tests(
        malformed_signature,
        "Return an integer.",
        "def target(value):\n    return value",
        num_tests=1,
        delay=0,
    )

    metrics = run_metrics([{
        "mode": "reference_output_tests",
        "label": 1,
        "pred": pred,
        "raw": "{}",
    }])

    assert pred == "NO"
    assert details["verdict"] == "NO"
    assert details["failure_stage"] == "reference_generation"
    assert metrics["FN"] == 1
    assert metrics["invalid"] == 0


def test_candidate_that_cannot_be_loaded_is_counted_as_a_negative_sample() -> None:
    answers = iter([
        "<output_format>integer</output_format>\n"
        "<signature>def target(value: int) -> int:</signature>",
        "<code>raise RuntimeError('load failed')\n"
        "def target(value: int) -> int:\n    return value</code>",
    ])

    def candidate_that_cannot_load(prompt: str) -> str:
        assert prompt
        return next(answers)

    pred, details = evaluate_reference_output_tests(
        candidate_that_cannot_load,
        "Return an integer.",
        "def target(value):\n    return value",
        num_tests=1,
        delay=0,
    )

    assert pred == "NO"
    assert details["failure_stage"] == "reference_generation"


def test_invalid_model_inputs_are_counted_as_a_negative_sample() -> None:
    answers = iter([
        "<output_format>integer</output_format>\n"
        "<signature>def target(value: int) -> int:</signature>",
        "<code>def target(value: int) -> int:\n    return value</code>",
        "not a valid input list",
    ])

    def malformed_inputs(prompt: str) -> str:
        assert prompt
        return next(answers)

    pred, details = evaluate_reference_output_tests(
        malformed_inputs,
        "Return an integer.",
        "def target(value):\n    return value",
        num_tests=1,
        delay=0,
    )

    assert pred == "NO"
    assert details["failure_stage"] == "input_generation"


def test_reference_code_that_fails_on_generated_input_is_counted_as_negative() -> None:
    answers = iter([
        "<output_format>integer</output_format>\n"
        "<signature>def target(value: int) -> int:</signature>",
        "<code>def target(value: int) -> int:\n    raise RuntimeError('boom')</code>",
        '<inputs>[{"args": [1], "kwargs": {}}]</inputs>',
    ])

    def failing_reference(prompt: str) -> str:
        assert prompt
        return next(answers)

    pred, details = evaluate_reference_output_tests(
        failing_reference,
        "Return an integer.",
        "def target(value):\n    return value",
        num_tests=1,
        delay=0,
    )

    assert pred == "NO"
    assert details["failure_stage"] == "reference_execution"


def test_unrunnable_generated_test_is_counted_as_a_negative_sample() -> None:
    answers = iter([
        "<output_format>integer</output_format>\n"
        "<signature>def target(value: int) -> int:</signature>",
        "<code>def target(value: int) -> int:\n    return value</code>",
        '<inputs>[{"args": [1], "kwargs": {}}]</inputs>',
    ])

    def valid_model_responses(prompt: str) -> str:
        assert prompt
        return next(answers)

    pred, details = evaluate_reference_output_tests(
        valid_model_responses,
        "Return an integer.",
        "def target(:\n    pass",
        num_tests=1,
        delay=0,
    )

    assert pred == "NO"
    assert details["execution"]["failed"] == 1
