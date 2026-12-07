"""Build preprocessing + model pipelines and train them."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from salary_prediction.commons.constants import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_SEED,
)


def build_preprocessor(
    numeric_features: list[str] = NUMERIC_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical columns."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )


def get_candidate_models(seed: int = RANDOM_SEED) -> dict:
    """The models compared in the experiment."""
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
        ),
    }


def build_pipeline(model, numeric_features=NUMERIC_FEATURES, categorical_features=CATEGORICAL_FEATURES) -> Pipeline:
    """Preprocessing + model in one object, so inference reuses the exact same steps."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("model", model),
        ]
    )


def cross_validated_predictions(
    pipeline: Pipeline,
    features: pd.DataFrame,
    labels: pd.Series,
    seed: int = RANDOM_SEED,
    n_splits: int = 5,
) -> np.ndarray:
    """Out-of-fold predictions on the training set (the test set is never used here).

    Preprocessors are re-fitted inside each fold, so no information leaks.
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(clone(pipeline), features, labels, cv=folds)


def train_pipeline(pipeline: Pipeline, features: pd.DataFrame, labels: pd.Series) -> Pipeline:
    """Fit preprocessing and model on the training data only."""
    return clone(pipeline).fit(features, labels)
