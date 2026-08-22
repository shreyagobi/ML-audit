"""SHAP-based explanation of a single prediction from the audited model.

Uses XGBoost's native TreeSHAP (`pred_contribs=True`) rather than the `shap`
package: same algorithm, exact values, no extra dependency. (Switched after
`shap`'s import chain — via `numba` — started getting blocked by this
machine's endpoint security policy; XGBoost's built-in implementation
sidesteps that entirely and is one fewer heavy native dependency regardless.)
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline

from trust_auditor.model import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, load_model


@lru_cache(maxsize=1)
def _get_pipeline() -> Pipeline:
    return load_model()


def _build_column_feature_map(preprocessor) -> list[str]:
    """Map each column of the transformed feature matrix back to its original feature name.

    Numeric features pass through 1:1 in order. Each categorical feature
    expands into `len(categories)` one-hot columns; we recover the boundary
    from the fitted OneHotEncoder's `categories_` rather than parsing the
    transformed column name strings, since original feature names (e.g.
    "checking_status") already contain underscores and category values can
    too (e.g. "0<=X<200"), making string-splitting the name ambiguous.
    """
    groups = list(NUMERIC_FEATURES)
    cat_encoder = preprocessor.named_transformers_["cat"]
    for feature, categories in zip(CATEGORICAL_FEATURES, cat_encoder.categories_):
        groups.extend([feature] * len(categories))
    return groups


def compute_shap_values(instance: dict) -> dict:
    """Explain the audited model's prediction for one input row via TreeSHAP.

    Args:
        instance: a dict of raw feature values keyed by the model's input
            feature names (see `trust_auditor.model.FEATURE_COLUMNS`).

    Returns a dict:
        {
            "predicted_proba_bad": float,
            "base_value_log_odds": float,
            "feature_contributions": {feature: shap_value, ...}  # sorted by |value| desc
            "top_features": [(feature, shap_value), ...]  # top 5
        }

    Contributions for one-hot-encoded categorical features are summed back
    to the original feature (standard practice for tree SHAP: the dummy
    columns for a single categorical feature partition its total marginal
    contribution).
    """
    pipeline = _get_pipeline()
    preprocessor = pipeline.named_steps["preprocess"]
    booster = pipeline.named_steps["model"].get_booster()

    row = pd.DataFrame([instance])
    missing = [c for c in FEATURE_COLUMNS if c not in row.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    row = row[FEATURE_COLUMNS]
    for col in CATEGORICAL_FEATURES:
        row[col] = row[col].astype(str)

    transformed = preprocessor.transform(row)
    dmatrix = xgb.DMatrix(transformed)
    contribs = booster.predict(dmatrix, pred_contribs=True)[0]
    shap_values, base_value = contribs[:-1], float(contribs[-1])

    groups = _build_column_feature_map(preprocessor)
    if len(groups) != len(shap_values):
        raise RuntimeError(
            f"SHAP output has {len(shap_values)} columns but feature map has {len(groups)}; "
            "the preprocessing pipeline structure has likely changed."
        )

    contributions: dict[str, float] = {}
    for feature, value in zip(groups, shap_values):
        contributions[feature] = contributions.get(feature, 0.0) + float(value)
    contributions = dict(sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True))

    predicted_proba_bad = float(pipeline.predict_proba(row)[0, 1])

    return {
        "predicted_proba_bad": predicted_proba_bad,
        "base_value_log_odds": base_value,
        "feature_contributions": contributions,
        "top_features": list(contributions.items())[:5],
    }
