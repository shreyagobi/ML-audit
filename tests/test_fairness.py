import numpy as np
import pytest

from trust_auditor.checks.fairness import check_fairness


def test_no_disparity_reports_ok():
    # Two groups, identical selection rate and TPR by construction.
    group = np.array(["a"] * 100 + ["b"] * 100)
    labels = np.array(([1] * 50 + [0] * 50) * 2)
    # Predictions mirror labels exactly in both groups -> TPR = 1, selection rate = 0.5 in both.
    predictions = labels.copy()

    result = check_fairness(predictions, group, labels)

    assert result["status"] == "ok"
    assert result["demographic_parity_difference"] == 0.0
    assert result["equal_opportunity_gap"] == 0.0


def test_demographic_parity_violation_detected():
    # Group "a" gets flagged positive far more often than group "b",
    # but TPR is equal across groups (both perfect recall).
    group = np.array(["a"] * 100 + ["b"] * 100)
    labels = np.array([1] * 100 + [1] * 100)  # everyone actually positive
    predictions = np.array([1] * 90 + [0] * 10 + [1] * 40 + [0] * 60)

    result = check_fairness(predictions, group, labels)

    assert result["status_by_metric"]["demographic_parity"] == "unfair"
    assert result["demographic_parity_difference"] == pytest.approx(0.5)


def test_equal_opportunity_violation_detected():
    # Both groups have the same selection rate overall, but TPR
    # (recall among actual positives) differs sharply between groups.
    group = np.array(["a"] * 100 + ["b"] * 100)
    labels = np.array([1] * 100 + [1] * 100)
    predictions = np.array([1] * 95 + [0] * 5 + [1] * 20 + [0] * 80)

    result = check_fairness(predictions, group, labels)

    assert result["status_by_metric"]["equal_opportunity"] == "unfair"
    assert result["equal_opportunity_gap"] == pytest.approx(0.75)
