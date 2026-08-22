"""Loading and preprocessing for the German Credit dataset (OpenML `credit-g`).

`credit-g` is the same Statlog German Credit data used throughout the
fairness-ML literature (e.g. AIF360, Fairlearn examples), sourced from
OpenML rather than the original UCI archive mirror.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO_ROOT / "data" / "raw" / "german_credit.csv"

NUMERIC_FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]

# `personal_status` conflates marital status and sex (a known data-quality
# quirk of this dataset flagged in OpenML/UCI discussions), but it's the
# only sex signal available, so we derive `sex` from it explicitly rather
# than leaving it implicit inside a multi-valued category.
SEX_MAP = {
    "male single": "male",
    "male mar/wid": "male",
    "male div/sep": "male",
    "female div/dep/mar": "female",
}


def load_german_credit(force_refresh: bool = False) -> pd.DataFrame:
    """Load German Credit with derived `sex` and binary `target` columns.

    `target` is 1 for bad credit risk (`class` == "bad"), 0 for good credit
    risk (`class` == "good"), so higher target/prediction values
    consistently mean "higher risk" throughout the audit pipeline.

    Caches the processed dataset to `data/raw/german_credit.csv` after the
    first fetch so later runs don't depend on OpenML being reachable.
    """
    if CACHE_PATH.exists() and not force_refresh:
        return pd.read_csv(CACHE_PATH, dtype={col: str for col in CATEGORICAL_FEATURES})

    data = fetch_openml("credit-g", version=1, as_frame=True, parser="auto")
    df = data.frame.copy()
    df["sex"] = df["personal_status"].map(SEX_MAP)
    df["target"] = (df["class"] == "bad").astype(int)
    df = df.drop(columns=["class", "personal_status"])
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE_PATH, index=False)
    return df


def train_test_split_data(
    test_size: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a stratified train/test split of the full labeled dataset."""
    df = load_german_credit()
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
