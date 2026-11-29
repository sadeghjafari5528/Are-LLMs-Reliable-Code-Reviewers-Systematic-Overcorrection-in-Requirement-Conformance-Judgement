from evaluate_full_property_filter import confusion


def test_filter_metrics_count_rescues_and_wrong_flips() -> None:
    rows = [
        {"label": 1, "filtered_pred": "YES", "flipped": True},
        {"label": 0, "filtered_pred": "YES", "flipped": True},
        {"label": 0, "filtered_pred": "NO", "flipped": False},
    ]
    result = confusion(rows, "test")
    assert result["healthy_rescued"] == 1
    assert result["buggy_wrongly_flipped"] == 1
    assert (result["TP"], result["FP"], result["TN"]) == (1, 1, 1)
