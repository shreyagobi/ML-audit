"""Subgroup fairness checks: demographic parity and equal opportunity.

Definitions follow the standard fairness-ML formulations (Hardt et al.,
2016; Fairlearn docs):
  - Demographic parity difference: max/min gap in P(pred=1) across groups.
  - Equal opportunity gap: max/min gap in true positive rate (P(pred=1 |
    actual=1)) across groups.

A gap threshold of 0.10 (10 percentage points) is a common rule-of-thumb
default in fairness tooling (e.g. Fairlearn); 0.20 is used here as the
"clearly unfair" tier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DP_BORDERLINE_THRESHOLD = 0.10
DP_UNFAIR_THRESHOLD = 0.20
EO_BORDERLINE_THRESHOLD = 0.10
EO_UNFAIR_THRESHOLD = 0.20


def _gap_status(gap: float, borderline: float, unfair: float) -> str:
    if gap >= unfair:
        return "unfair"
    if gap >= borderline:
        return "borderline"
    return "ok"


def check_fairness(
    predictions: np.ndarray,
    sensitive_attr: np.ndarray,
    labels: np.ndarray,
    positive_label: int = 1,
) -> dict:
    """Compute demographic parity and equal opportunity gaps across subgroups.

    Args:
        predictions: model's predicted labels (0/1).
        sensitive_attr: group membership per sample (e.g. "male"/"female").
        labels: ground-truth labels (0/1).
        positive_label: which label value counts as "positive" for the
            selection rate and TPR calculations (default 1).

    Returns a dict:
        {
            "status": "ok" | "borderline" | "unfair",
            "groups": {group: {"n", "selection_rate", "tpr", "fpr"}},
            "demographic_parity_difference": float,
            "equal_opportunity_gap": float,
            "status_by_metric": {"demographic_parity": ..., "equal_opportunity": ...},
        }
    """
    df = pd.DataFrame(
        {
            "prediction": np.asarray(predictions),
            "group": np.asarray(sensitive_attr),
            "label": np.asarray(labels),
        }
    )

    groups: dict[str, dict] = {}
    for group_name, group_df in df.groupby("group"):
        n = len(group_df)
        selection_rate = float((group_df["prediction"] == positive_label).mean())

        actual_positive = group_df[group_df["label"] == positive_label]
        tpr = (
            float((actual_positive["prediction"] == positive_label).mean())
            if len(actual_positive) > 0
            else float("nan")
        )

        actual_negative = group_df[group_df["label"] != positive_label]
        fpr = (
            float((actual_negative["prediction"] == positive_label).mean())
            if len(actual_negative) > 0
            else float("nan")
        )

        groups[str(group_name)] = {
            "n": n,
            "selection_rate": selection_rate,
            "tpr": tpr,
            "fpr": fpr,
        }

    selection_rates = [g["selection_rate"] for g in groups.values()]
    dp_gap = max(selection_rates) - min(selection_rates)

    valid_tprs = [g["tpr"] for g in groups.values() if not np.isnan(g["tpr"])]
    eo_gap = max(valid_tprs) - min(valid_tprs) if len(valid_tprs) >= 2 else 0.0

    dp_status = _gap_status(dp_gap, DP_BORDERLINE_THRESHOLD, DP_UNFAIR_THRESHOLD)
    eo_status = _gap_status(eo_gap, EO_BORDERLINE_THRESHOLD, EO_UNFAIR_THRESHOLD)

    status_rank = {"ok": 0, "borderline": 1, "unfair": 2}
    overall_status = max([dp_status, eo_status], key=lambda s: status_rank[s])

    return {
        "status": overall_status,
        "groups": groups,
        "demographic_parity_difference": dp_gap,
        "equal_opportunity_gap": eo_gap,
        "status_by_metric": {
            "demographic_parity": dp_status,
            "equal_opportunity": eo_status,
        },
    }
