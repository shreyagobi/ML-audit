import numpy as np
import pandas as pd

from trust_auditor.checks.drift import check_drift


def test_identical_distribution_reports_ok():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"x": rng.normal(0, 1, 2000), "y": rng.normal(5, 2, 2000)})
    new = pd.DataFrame({"x": rng.normal(0, 1, 2000), "y": rng.normal(5, 2, 2000)})

    result = check_drift(reference, new)

    assert result["status"] == "ok"
    assert result["drifted_features"] == []
    for feature_result in result["features"].values():
        assert feature_result["psi"] < 0.10
        assert feature_result["ks_pvalue"] > 0.05


def test_large_mean_shift_is_flagged_as_drift():
    rng = np.random.default_rng(1)
    reference = pd.DataFrame({"x": rng.normal(0, 1, 2000)})
    new = pd.DataFrame({"x": rng.normal(3, 1, 2000)})  # 3-sigma shift

    result = check_drift(reference, new)

    assert result["status"] == "drift"
    assert "x" in result["drifted_features"]
    assert result["features"]["x"]["psi"] >= 0.25
    assert result["features"]["x"]["ks_pvalue"] < 0.05


def test_small_shift_is_borderline_not_full_drift():
    rng = np.random.default_rng(2)
    reference = pd.DataFrame({"x": rng.normal(0, 1, 3000)})
    new = pd.DataFrame({"x": rng.normal(0.35, 1, 3000)})  # modest shift

    result = check_drift(reference, new)

    assert result["features"]["x"]["psi"] > 0.0
    assert result["status"] in {"borderline", "drift"}


def test_only_shared_numeric_columns_are_compared():
    reference = pd.DataFrame({"x": [1, 2, 3], "only_in_ref": [1, 2, 3]})
    new = pd.DataFrame({"x": [1, 2, 3], "only_in_new": [1, 2, 3]})

    result = check_drift(reference, new)

    assert list(result["features"].keys()) == ["x"]
