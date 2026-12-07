"""Shared constants for the salary prediction project."""

from pathlib import Path

# src/salary_prediction/commons/constants.py -> parents[3] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]

RANDOM_SEED = 42
TARGET_COLUMN = "salary"
POSITIVE_LABEL = ">50k"
NEGATIVE_LABEL = "<=50k"
VALID_LABELS = (NEGATIVE_LABEL, POSITIVE_LABEL)
MISSING_VALUE_TOKEN = "?"

NUMERIC_FEATURES = [
    "age",
    "fnlgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]
CATEGORICAL_FEATURES = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Column order of the original UCI file (used when the file has no header)
RAW_COLUMNS = [
    "age",
    "workclass",
    "fnlgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    TARGET_COLUMN,
]

MLFLOW_EXPERIMENT_NAME = "salary_prediction"
REGISTERED_MODEL_NAME = "salary_prediction_classifier"
MODEL_ALIAS = "staging"
