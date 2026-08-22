"""Confidence calibration: reliability diagram, ECE, and Brier score.

This checks *top-label* calibration (Guo et al., 2017): within each bucket
of "how confident was the model," does its accuracy actually match that
confidence? A model that says "90% confident" should be right about 90%
of the time within that bucket, regardless of which class it predicted.

ECE < 0.05 is commonly treated as well-calibrated; > 0.15 as poorly
calibrated, with a borderline band in between.
"""

from __future__ import annotations

import numpy as np

ECE_BORDERLINE_THRESHOLD = 0.05
ECE_MISCALIBRATED_THRESHOLD = 0.15


def check_calibration(
    predictions: np.ndarray,
    confidences: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Compute a reliability diagram, Expected/Maximum Calibration Error, and Brier score.

    Args:
        predictions: model's predicted labels.
        confidences: confidence assigned to each prediction, in [0, 1]
            (i.e. probability of the *predicted* class, not necessarily
            the positive class).
        outcomes: ground-truth labels.

    Returns a dict:
        {
            "status": "ok" | "borderline" | "miscalibrated",
            "ece": float,
            "mce": float,
            "brier_score": float,
            "bins": [{"bin_range", "count", "avg_confidence", "accuracy"}],
        }
    """
    predictions = np.asarray(predictions)
    confidences = np.asarray(confidences, dtype=float)
    outcomes = np.asarray(outcomes)
    correct = (predictions == outcomes).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(confidences, edges[1:-1], right=True), 0, n_bins - 1)

    bins = []
    ece = 0.0
    mce = 0.0
    n_total = len(confidences)

    for b in range(n_bins):
        mask = bin_indices == b
        count = int(mask.sum())
        bin_range = (float(edges[b]), float(edges[b + 1]))
        if count == 0:
            bins.append(
                {"bin_range": bin_range, "count": 0, "avg_confidence": None, "accuracy": None}
            )
            continue

        avg_confidence = float(confidences[mask].mean())
        accuracy = float(correct[mask].mean())
        gap = abs(accuracy - avg_confidence)

        ece += (count / n_total) * gap
        mce = max(mce, gap)

        bins.append(
            {
                "bin_range": bin_range,
                "count": count,
                "avg_confidence": avg_confidence,
                "accuracy": accuracy,
            }
        )

    brier_score = float(np.mean((confidences - correct) ** 2))

    if ece >= ECE_MISCALIBRATED_THRESHOLD:
        status = "miscalibrated"
    elif ece >= ECE_BORDERLINE_THRESHOLD:
        status = "borderline"
    else:
        status = "ok"

    return {
        "status": status,
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": brier_score,
        "bins": bins,
    }
