import pytest

from run_property_experiment import aggregate, stable_split, wilson_interval


def test_stable_split_is_disjoint_and_reproducible() -> None:
    ids = [f"Python/{index}" for index in range(10)]
    first = stable_split(ids, 0.6, 123)
    second = stable_split(list(reversed(ids)), 0.6, 123)
    assert first == second
    assert len(first[0]) == 6
    assert len(first[1]) == 4
    assert set(first[0]).isdisjoint(first[1])


def test_wilson_interval_contains_observed_rate() -> None:
    low, high = wilson_interval(2, 10)
    assert low < 0.2 < high


def test_aggregate_preserves_inconclusive_coverage() -> None:
    summary = {
        "metrics": [{
            "method": "proposed", "TP": 1, "FN": 0, "FP": 0, "TN": 1,
            "inconclusive": 2, "total_samples": 4, "test_runtime_s": 1.5,
        }]
    }
    _, rows = aggregate([summary, summary])
    assert rows[0]["decision_coverage"] == pytest.approx(0.5)
    assert rows[0]["inconclusive"] == 4
