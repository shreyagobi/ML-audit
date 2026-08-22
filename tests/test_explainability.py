import numpy as np
import pytest

from trust_auditor.data import load_german_credit
from trust_auditor.explainability import compute_shap_values
from trust_auditor.model import FEATURE_COLUMNS


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


@pytest.mark.parametrize("row_index", [0, 5, 42])
def test_shap_contributions_sum_to_margin(row_index):
    df = load_german_credit()
    instance = df.iloc[row_index][FEATURE_COLUMNS].to_dict()

    result = compute_shap_values(instance)

    total_shap = sum(result["feature_contributions"].values())
    predicted_margin = _logit(result["predicted_proba_bad"])

    assert total_shap + result["base_value_log_odds"] == pytest.approx(predicted_margin, abs=1e-3)


def test_missing_feature_raises():
    incomplete_instance = {"duration": 12}

    with pytest.raises(ValueError, match="Missing required features"):
        compute_shap_values(incomplete_instance)


def test_all_original_features_present_in_contributions():
    df = load_german_credit()
    instance = df.iloc[0][FEATURE_COLUMNS].to_dict()

    result = compute_shap_values(instance)

    assert set(result["feature_contributions"].keys()) == set(FEATURE_COLUMNS)
