import pytest

from trust_auditor.data_access import (
    get_data_sample,
    get_prediction_logs,
    get_reference_stats,
    list_features,
)


def test_list_features_matches_model_feature_lists():
    features = list_features()
    assert "age" in features["numeric_features"]
    assert "checking_status" in features["categorical_features"]
    assert features["sensitive_attributes"] == ["sex"]


def test_get_reference_stats_numeric_feature():
    stats = get_reference_stats("age")["age"]
    assert stats["type"] == "numeric"
    assert stats["min"] <= stats["p50"] <= stats["max"]


def test_get_reference_stats_categorical_feature():
    stats = get_reference_stats("checking_status")["checking_status"]
    assert stats["type"] == "categorical"
    assert abs(sum(stats["proportions"].values()) - 1.0) < 1e-6


def test_get_reference_stats_unknown_feature_raises():
    with pytest.raises(ValueError, match="Unknown feature"):
        get_reference_stats("not_a_real_feature")


def test_get_data_sample_pagination_no_overlap():
    first = get_data_sample(n=5, offset=0)
    second = get_data_sample(n=5, offset=5)
    first_ages = [r["age"] for r in first]
    second_ages = [r["age"] for r in second]
    assert len(first) == 5
    assert len(second) == 5
    assert first_ages != second_ages


def test_get_data_sample_excludes_true_label():
    sample = get_data_sample(n=1)
    assert "true_label" not in sample[0]
    assert "predicted_label" in sample[0]


def test_inject_drift_shifts_only_requested_feature():
    baseline = get_data_sample(n=10, offset=0)
    shifted = get_data_sample(n=10, offset=0, inject_drift=True, shift_feature="credit_amount", shift_multiplier=2.0)

    for base_row, shifted_row in zip(baseline, shifted):
        assert shifted_row["credit_amount"] == pytest.approx(base_row["credit_amount"] * 2.0)
        assert shifted_row["age"] == base_row["age"]


def test_get_prediction_logs_includes_true_label_and_respects_confidence_filter():
    logs = get_prediction_logs(min_confidence=0.9, max_confidence=1.0, n=50)
    assert len(logs) > 0
    for row in logs:
        assert "true_label" in row
        assert 0.9 <= row["confidence"] <= 1.0


def test_get_prediction_logs_filters_by_sex():
    logs = get_prediction_logs(n=200, sex="female")
    assert all(row["sex"] == "female" for row in logs)
