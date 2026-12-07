"""Prediction interface: validate input, apply the saved pipeline, never retrain."""

from __future__ import annotations

import pandas as pd

from salary_prediction.commons.constants import (
    FEATURES,
    MODEL_ALIAS,
    POSITIVE_LABEL,
    REGISTERED_MODEL_NAME,
)
from salary_prediction.commons.utils import get_logger, get_mlflow_tracking_uri
from salary_prediction.io.data_loader import normalize_column_names
from salary_prediction.job.preprocessing import normalize_text, validate_data

logger = get_logger(__name__)

DEFAULT_MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}@{MODEL_ALIAS}"


def load_model(model_uri: str = DEFAULT_MODEL_URI):
    """Load the registered preprocessing + model pipeline from MLflow."""
    import mlflow

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    try:  # recent MLflow (skops format)
        return mlflow.sklearn.load_model(model_uri, skops_trusted_types=["sklearn.tree._tree.Tree"])
    except TypeError:
        return mlflow.sklearn.load_model(model_uri)


def predict(records, model, model_version: str = "unknown") -> list[dict]:
    """Predict the salary class for one record (dict) or several (list / DataFrame).

    Returns a list of {"label", "probability_gt_50k", "model_version"}.
    Raises ValueError for missing features and a Pandera error for invalid values.
    """
    if isinstance(records, dict):
        records = [records]
    frame = normalize_column_names(pd.DataFrame(records))
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    frame = validate_data(normalize_text(frame[FEATURES]), include_target=False)
    labels = model.predict(frame)
    positive_index = list(model.classes_).index(POSITIVE_LABEL)
    probabilities = model.predict_proba(frame)[:, positive_index]
    logger.info("Predicted %d record(s) with model version %s", len(frame), model_version)
    return [
        {"label": str(label), "probability_gt_50k": round(float(p), 4), "model_version": str(model_version)}
        for label, p in zip(labels, probabilities)
    ]
