"""Reproducible train/test split."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from salary_prediction.commons.constants import RANDOM_SEED, TARGET_COLUMN


def split_data(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features/target with a fixed seed, stratified on the target.

    Returns:
        X_train, X_test, y_train, y_test
    """
    features = df.drop(columns=[target])
    labels = df[target]
    return train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels if stratify else None,
    )
