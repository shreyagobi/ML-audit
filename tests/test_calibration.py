import numpy as np

from trust_auditor.checks.calibration import check_calibration


def test_well_calibrated_model_reports_ok():
    # Confidence exactly matches empirical accuracy in each bucket by
    # construction: for a stated confidence c, the prediction is correct
    # with probability c.
    rng = np.random.default_rng(0)
    n = 5000
    confidences = rng.uniform(0.5, 1.0, n)
    is_correct = rng.uniform(0, 1, n) < confidences

    predictions = np.ones(n, dtype=int)
    outcomes = np.where(is_correct, 1, 0)

    result = check_calibration(predictions, confidences, outcomes)

    assert result["status"] == "ok"
    assert result["ece"] < 0.05


def test_overconfident_model_is_flagged_miscalibrated():
    # Model always claims ~95% confidence but is only right half the time.
    rng = np.random.default_rng(1)
    n = 2000
    confidences = rng.uniform(0.9, 0.99, n)
    is_correct = rng.uniform(0, 1, n) < 0.5

    predictions = np.ones(n, dtype=int)
    outcomes = np.where(is_correct, 1, 0)

    result = check_calibration(predictions, confidences, outcomes)

    assert result["status"] == "miscalibrated"
    assert result["ece"] >= 0.15


def test_miscalibrated_model_has_higher_brier_than_calibrated():
    rng = np.random.default_rng(2)
    n = 3000

    good_confidences = rng.uniform(0.5, 1.0, n)
    good_correct = rng.uniform(0, 1, n) < good_confidences
    good_result = check_calibration(
        np.ones(n, dtype=int), good_confidences, np.where(good_correct, 1, 0)
    )

    bad_confidences = rng.uniform(0.9, 0.99, n)
    bad_correct = rng.uniform(0, 1, n) < 0.5
    bad_result = check_calibration(
        np.ones(n, dtype=int), bad_confidences, np.where(bad_correct, 1, 0)
    )

    assert bad_result["brier_score"] > good_result["brier_score"]


def test_bins_cover_full_range_and_counts_sum_to_total():
    rng = np.random.default_rng(3)
    n = 500
    confidences = rng.uniform(0.0, 1.0, n)
    predictions = np.ones(n, dtype=int)
    outcomes = rng.integers(0, 2, n)

    result = check_calibration(predictions, confidences, outcomes, n_bins=10)

    assert len(result["bins"]) == 10
    assert sum(b["count"] for b in result["bins"]) == n
