"""Rule-based baseline auditor (brief Section 3.2): the same Phase 1
statistical checks, combined by a fixed severity rule — no LLM, no agents,
no escalation, no debate.

This is deliberately the same underlying tests the agent crew uses
(`check_drift`, `check_fairness`, `check_calibration`), so the eval
comparison in Phase 7 isolates what the *agentic* layer adds rather than
comparing against a strawman that measures different things.
"""

from __future__ import annotations

import pandas as pd

from trust_auditor.checks.calibration import check_calibration
from trust_auditor.checks.drift import check_drift
from trust_auditor.checks.fairness import check_fairness
from trust_auditor.model import NUMERIC_FEATURES

_TIER_LABELS = {0: "trustworthy", 1: "flagged", 2: "untrustworthy"}


def _tier(status: str) -> int:
    if status == "ok":
        return 0
    if status == "borderline":
        return 1
    return 2  # drift / unfair / miscalibrated / unknown


def combine_statuses(drift_status: str, fairness_status: str, calibration_status: str) -> str:
    """Fixed rule: the worst of the three tiers wins. No weighting, no reasoning."""
    worst = max(_tier(drift_status), _tier(fairness_status), _tier(calibration_status))
    return _TIER_LABELS[worst]


def audit_population(
    reference_df: pd.DataFrame,
    live_df: pd.DataFrame,
    predictions: pd.Series,
    sensitive_attr: pd.Series,
    labels: pd.Series,
    confidences: pd.Series,
) -> dict:
    """Run all three Phase 1 checks once over a population/batch and combine
    them into a single fixed-rule verdict.

    This mirrors what the Phase 3/4 check *agents* actually condition on
    too: none of drift/fairness/calibration look at any single prediction
    individually — they're population-level reads applied to whichever
    prediction is being audited. The only things that can differ
    per-prediction in the agent crew are the conditional Root-Cause (SHAP)
    step and the debate, both deliberately excluded here since a
    "no LLM, no agents" baseline can't do either. That's the point of
    comparing against it: it isolates what those two pieces actually add.
    """
    drift_result = check_drift(reference_df[NUMERIC_FEATURES], live_df[NUMERIC_FEATURES])
    fairness_result = check_fairness(predictions, sensitive_attr, labels)
    calibration_result = check_calibration(predictions, confidences, labels)

    label = combine_statuses(drift_result["status"], fairness_result["status"], calibration_result["status"])

    return {
        "label": label,
        "drift": drift_result,
        "fairness": fairness_result,
        "calibration": calibration_result,
    }
