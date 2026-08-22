"""Data-access functions backing the `data-access-mcp` server.

These give agents a way to autonomously pull *more* evidence at runtime
(a larger live sample, more historical logs) rather than having everything
pre-loaded into their prompt up front. Three data views are distinguished:

  - "reference" (training data): the distribution the audited model was
    trained on — the drift baseline.
  - "live sample": a stream of freshly-scored incoming records. Outcomes
    aren't known yet, mirroring real production inference.
  - "prediction logs": historical, *resolved* predictions (outcome now
    known), used for calibration and fairness re-slicing.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from trust_auditor.model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SCORED_TEST_PATH,
    SCORED_TRAIN_PATH,
    SENSITIVE_COLUMNS,
)

LIVE_SAMPLE_COLUMNS = (
    SENSITIVE_COLUMNS + NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["predicted_label", "confidence", "proba_bad"]
)
LOG_COLUMNS = LIVE_SAMPLE_COLUMNS + ["true_label"]

_LIVE_STREAM_SEED = 42


@lru_cache(maxsize=1)
def _scored_train() -> pd.DataFrame:
    return pd.read_csv(SCORED_TRAIN_PATH)


@lru_cache(maxsize=1)
def _scored_test() -> pd.DataFrame:
    return pd.read_csv(SCORED_TEST_PATH)


@lru_cache(maxsize=1)
def _live_stream() -> pd.DataFrame:
    """A fixed-order shuffle of the held-out test set, standing in for an
    incoming production stream. Offset-based pagination against this same
    shuffled order lets an agent request a larger sample later and still
    see the records it already looked at, plus new ones."""
    return _scored_test().sample(frac=1.0, random_state=_LIVE_STREAM_SEED).reset_index(drop=True)


def list_features() -> dict:
    """Enumerate the model's input features and sensitive attributes."""
    return {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "sensitive_attributes": SENSITIVE_COLUMNS,
    }


def get_reference_stats(feature: str | None = None) -> dict:
    """Summary statistics of the training-data distribution (the drift baseline).

    For a numeric feature: count/mean/std/min/quartiles/max.
    For a categorical feature: value counts (proportions).

    If `feature` is None, returns stats for every feature.
    """
    train = _scored_train()

    def _stats_for(col: str) -> dict:
        if col in NUMERIC_FEATURES:
            desc = train[col].describe()
            return {
                "type": "numeric",
                "count": int(desc["count"]),
                "mean": float(desc["mean"]),
                "std": float(desc["std"]),
                "min": float(desc["min"]),
                "p25": float(desc["25%"]),
                "p50": float(desc["50%"]),
                "p75": float(desc["75%"]),
                "max": float(desc["max"]),
            }
        value_counts = train[col].value_counts(normalize=True)
        return {
            "type": "categorical",
            "count": int(train[col].count()),
            "proportions": value_counts.to_dict(),
        }

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES + SENSITIVE_COLUMNS
    if feature is not None:
        if feature not in all_features:
            raise ValueError(f"Unknown feature '{feature}'. Known features: {all_features}")
        return {feature: _stats_for(feature)}

    return {col: _stats_for(col) for col in all_features}


def get_data_sample(
    n: int = 50,
    offset: int = 0,
    inject_drift: bool = False,
    shift_feature: str = "credit_amount",
    shift_multiplier: float = 1.6,
) -> list[dict]:
    """Pull a batch of freshly-scored "live" records (outcomes not yet known).

    Supports pagination via `offset` so an agent that found its first
    sample ambiguous can autonomously request a larger or later slice
    without re-fetching what it already saw.

    `inject_drift` is a synthetic demo/testing knob only: when True, it
    multiplies `shift_feature` by `shift_multiplier` in the returned batch
    to simulate a real distribution shift for exercising the Drift Agent.
    It never modifies the underlying cached data.
    """
    stream = _live_stream()
    batch = stream.iloc[offset : offset + n][LIVE_SAMPLE_COLUMNS].copy()

    if inject_drift:
        if shift_feature not in NUMERIC_FEATURES:
            raise ValueError(f"shift_feature must be one of {NUMERIC_FEATURES}")
        batch[shift_feature] = batch[shift_feature] * shift_multiplier

    return batch.to_dict(orient="records")


def get_prediction_logs(
    min_confidence: float = 0.0,
    max_confidence: float = 1.0,
    n: int = 100,
    offset: int = 0,
    sex: str | None = None,
) -> list[dict]:
    """Pull historical prediction logs with resolved outcomes.

    Used by the Calibration Agent (needs `true_label` to check whether
    confident predictions were actually correct) and by the Fairness Agent
    when it wants to re-slice by a different attribute than it started
    with. Filterable by confidence range and by `sex` (pass None for all).
    """
    logs = pd.concat([_scored_train(), _scored_test()], ignore_index=True)
    logs = logs[(logs["confidence"] >= min_confidence) & (logs["confidence"] <= max_confidence)]
    if sex is not None:
        logs = logs[logs["sex"] == sex]

    logs = logs[LOG_COLUMNS].iloc[offset : offset + n]
    return logs.to_dict(orient="records")
