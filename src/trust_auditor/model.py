"""Train and score the audited credit-risk classifier.

This model is deliberately simple: its only job is to produce predictions
and confidence scores for the audit crew to interrogate. Its own accuracy
is not the point of this project.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from trust_auditor.data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    REPO_ROOT,
    train_test_split_data,
)

MODEL_PATH = REPO_ROOT / "models" / "credit_risk_model.joblib"
SCORED_TRAIN_PATH = REPO_ROOT / "data" / "processed" / "scored_train.csv"
SCORED_TEST_PATH = REPO_ROOT / "data" / "processed" / "scored_test.csv"

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# Retained for audit purposes (fairness slicing, drift comparisons) but
# excluded from the model's own feature set to avoid disparate treatment.
SENSITIVE_COLUMNS = ["sex"]


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Construct the preprocessing + XGBoost classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    classifier = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", classifier)])


def train_model(
    train_df: pd.DataFrame, random_state: int = 42
) -> Pipeline:
    """Fit the pipeline on the training split."""
    pipeline = build_pipeline(random_state=random_state)
    pipeline.fit(train_df[FEATURE_COLUMNS], train_df["target"])
    return pipeline


def evaluate_model(pipeline: Pipeline, test_df: pd.DataFrame) -> dict:
    """Compute held-out accuracy/ROC-AUC and a full classification report."""
    proba = pipeline.predict_proba(test_df[FEATURE_COLUMNS])[:, 1]
    preds = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(test_df["target"], preds),
        "roc_auc": roc_auc_score(test_df["target"], proba),
        "report": classification_report(test_df["target"], preds),
    }


def score_dataset(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Attach predicted label + prediction confidence to a dataframe.

    `confidence` is the probability assigned to the *predicted* class
    (max(p, 1-p)), i.e. "how sure the model is," independent of which class
    it picked. This is what the Calibration Agent buckets on.
    """
    proba_bad = pipeline.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    predicted_label = (proba_bad >= 0.5).astype(int)
    confidence = np.where(predicted_label == 1, proba_bad, 1 - proba_bad)

    scored = df[SENSITIVE_COLUMNS + FEATURE_COLUMNS].copy()
    scored["true_label"] = df["target"].values
    scored["predicted_label"] = predicted_label
    scored["proba_bad"] = proba_bad
    scored["confidence"] = confidence
    return scored


def save_model(pipeline: Pipeline, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    return joblib.load(path)


def main() -> None:
    train_df, test_df = train_test_split_data()
    pipeline = train_model(train_df)

    metrics = evaluate_model(pipeline, test_df)
    print(f"Held-out accuracy: {metrics['accuracy']:.3f}")
    print(f"Held-out ROC-AUC:  {metrics['roc_auc']:.3f}")
    print(metrics["report"])

    save_model(pipeline)
    print(f"Saved model to {MODEL_PATH}")

    scored_train = score_dataset(pipeline, train_df)
    scored_test = score_dataset(pipeline, test_df)
    SCORED_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored_train.to_csv(SCORED_TRAIN_PATH, index=False)
    scored_test.to_csv(SCORED_TEST_PATH, index=False)
    print(f"Saved scored datasets to {SCORED_TRAIN_PATH} and {SCORED_TEST_PATH}")


if __name__ == "__main__":
    main()
