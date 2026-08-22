import pandas as pd

from trust_auditor.baseline import audit_population, combine_statuses
from trust_auditor.data import train_test_split_data
from trust_auditor.model import NUMERIC_FEATURES


def test_combine_statuses_all_ok_is_trustworthy():
    assert combine_statuses("ok", "ok", "ok") == "trustworthy"


def test_combine_statuses_one_borderline_is_flagged():
    assert combine_statuses("ok", "borderline", "ok") == "flagged"


def test_combine_statuses_one_bad_dominates_everything():
    assert combine_statuses("borderline", "unfair", "ok") == "untrustworthy"
    assert combine_statuses("drift", "ok", "ok") == "untrustworthy"
    assert combine_statuses("ok", "ok", "miscalibrated") == "untrustworthy"


def test_audit_population_on_real_train_test_split():
    train_df, test_df = train_test_split_data()

    result = audit_population(
        reference_df=train_df[NUMERIC_FEATURES],
        live_df=test_df[NUMERIC_FEATURES],
        predictions=test_df["target"],  # stand-in predictions for this structural test
        sensitive_attr=test_df["sex"],
        labels=test_df["target"],
        confidences=pd.Series([0.9] * len(test_df)),
    )

    assert result["label"] in ("trustworthy", "flagged", "untrustworthy")
    assert "status" in result["drift"]
    assert "status" in result["fairness"]
    assert "status" in result["calibration"]
