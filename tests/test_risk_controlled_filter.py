from calibrate_risk_controlled_filter import choose_policy, exact_mcnemar, task_folds


def test_task_folds_keep_variants_together() -> None:
    records = [
        {"dataset": "d", "task_id": "a", "variant": "canonical"},
        {"dataset": "d", "task_id": "a", "variant": "buggy"},
        {"dataset": "d", "task_id": "b", "variant": "canonical"},
    ]
    folds = task_folds(records, 2, 1)
    assert folds[("d", "a")] in {0, 1}
    assert len(folds) == 2


def test_exact_mcnemar_is_small_for_asymmetric_changes() -> None:
    assert exact_mcnemar(20, 1) < 0.001
