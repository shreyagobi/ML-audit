"""Data drift detection: KS-test + Population Stability Index (PSI).

Standard interpretation thresholds (Siddiqi, 2006 and common industry
practice) are used for PSI:
  PSI < 0.10             -> no significant population shift
  0.10 <= PSI < 0.25      -> moderate shift, worth watching
  PSI >= 0.25             -> significant shift
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PSI_BORDERLINE_THRESHOLD = 0.10
PSI_DRIFT_THRESHOLD = 0.25
KS_ALPHA = 0.05


def _compute_psi(reference: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """Population Stability Index between two 1-D numeric samples.

    Bin edges are derived from `reference`'s quantiles so each reference
    bucket holds roughly equal mass; `new` is then binned onto those same
    edges. A small epsilon avoids division/log of zero for empty buckets.
    """
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 3:
        # Reference feature has too little variation to bin meaningfully.
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    new_counts, _ = np.histogram(new, bins=edges)

    eps = 1e-4
    ref_props = ref_counts / ref_counts.sum() + eps
    new_props = new_counts / new_counts.sum() + eps

    return float(np.sum((new_props - ref_props) * np.log(new_props / ref_props)))


def _feature_status(ks_pvalue: float, psi: float) -> str:
    """Require both signals to agree before declaring "drift".

    PSI's decile bins get noisy at small sample sizes (a handful of points
    per bin can swing PSI well above 0.25 with no real distribution change),
    while the KS test's p-value already accounts for sample size properly.
    So a high PSI alone is downgraded to "borderline" unless KS also finds
    the difference significant.
    """
    significant = ks_pvalue < KS_ALPHA
    if psi >= PSI_DRIFT_THRESHOLD and significant:
        return "drift"
    if psi >= PSI_BORDERLINE_THRESHOLD or significant:
        return "borderline"
    return "ok"


def check_drift(
    reference_data: pd.DataFrame,
    new_data: pd.DataFrame,
    numerical_features: list[str] | None = None,
    psi_bins: int = 10,
) -> dict:
    """Compare `new_data` against `reference_data` for distribution drift.

    Runs a two-sample KS test and computes PSI for each numeric feature.
    `numerical_features` defaults to the numeric columns shared by both
    dataframes.

    Returns a dict:
        {
            "status": "ok" | "borderline" | "drift",
            "features": {
                feature: {"ks_statistic", "ks_pvalue", "psi", "status"}
            },
            "drifted_features": [...],
            "borderline_features": [...],
        }
    """
    if numerical_features is None:
        numerical_features = [
            col
            for col in reference_data.columns
            if col in new_data.columns and pd.api.types.is_numeric_dtype(reference_data[col])
        ]

    features: dict[str, dict] = {}
    for feature in numerical_features:
        ref_col = reference_data[feature].dropna()
        new_col = new_data[feature].dropna()

        ks_statistic, ks_pvalue = stats.ks_2samp(ref_col, new_col)
        psi = _compute_psi(ref_col, new_col, bins=psi_bins)
        status = _feature_status(ks_pvalue, psi)

        features[feature] = {
            "ks_statistic": float(ks_statistic),
            "ks_pvalue": float(ks_pvalue),
            "psi": psi,
            "status": status,
        }

    drifted = [f for f, r in features.items() if r["status"] == "drift"]
    borderline = [f for f, r in features.items() if r["status"] == "borderline"]

    if drifted:
        overall_status = "drift"
    elif borderline:
        overall_status = "borderline"
    else:
        overall_status = "ok"

    return {
        "status": overall_status,
        "features": features,
        "drifted_features": drifted,
        "borderline_features": borderline,
    }
