import pytest

from property_pipeline import (
    Confusion,
    DEFAULT_FIXTURE,
    add_confusion,
    entry_point,
    generate_cases,
    greedy_set_cover,
    json_cell,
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
    encoded = json_cell({1: {"x", 2}, "1": (3, 4)})
    assert isinstance(encoded, str)
    assert '"1"' in encoded
