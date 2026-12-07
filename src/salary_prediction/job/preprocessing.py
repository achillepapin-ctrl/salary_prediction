"""Clean, normalize and validate the census data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from salary_prediction.commons.constants import (
    CATEGORICAL_FEATURES,
    MISSING_VALUE_TOKEN,
    TARGET_COLUMN,
    VALID_LABELS,
)


def _text_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if not pd.api.types.is_numeric_dtype(df[column])]


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Trim and lowercase every text column."""
    df = df.copy()
    for column in _text_columns(df):
        df[column] = df[column].str.strip().str.lower()
    return df


def replace_unknown_values(df: pd.DataFrame, token: str = MISSING_VALUE_TOKEN) -> pd.DataFrame:
    """Replace the '?' placeholder by a real missing value."""
    return df.replace(token, np.nan)


def normalize_salary_labels(labels: pd.Series) -> pd.Series:
    """' >50K.' -> '>50k', '<=50K' -> '<=50k'."""
    return (
        labels.astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
        .str.replace(" ", "", regex=False)
    )


def clean_data(df: pd.DataFrame, target: str = TARGET_COLUMN) -> pd.DataFrame:
    """Baseline cleaning used before the train/test split.

    Assumptions: '?' means unknown; rows with missing values are removed;
    text is trimmed and lowercased; labels become '<=50k' / '>50k';
    duplicate rows are removed.
    """
    cleaned = replace_unknown_values(normalize_text(df))
    cleaned = cleaned.dropna().copy()
    cleaned[target] = normalize_salary_labels(cleaned[target])
    cleaned = cleaned.drop_duplicates()
    return cleaned.reset_index(drop=True)


def _pandera():
    try:  # pandera >= 0.24
        import pandera.pandas as pa
    except ImportError:  # older pandera
        import pandera as pa
    return pa


def get_data_schema(include_target: bool = True):
    """Pandera schema with an explicit rule for every column used by the model."""
    pa = _pandera()
    text_checks = [
        pa.Check.str_length(min_value=1),
        pa.Check.ne(MISSING_VALUE_TOKEN),
    ]
    columns = {
        "age": pa.Column(int, pa.Check.in_range(16, 100)),
        "fnlgt": pa.Column(int, pa.Check.gt(0)),
        "education_num": pa.Column(int, pa.Check.in_range(1, 16)),
        "capital_gain": pa.Column(int, pa.Check.in_range(0, 100_000)),
        "capital_loss": pa.Column(int, pa.Check.in_range(0, 5_000)),
        "hours_per_week": pa.Column(int, pa.Check.in_range(1, 99)),
    }
    for column in CATEGORICAL_FEATURES:
        columns[column] = pa.Column(str, checks=text_checks)
    if include_target:
        columns[TARGET_COLUMN] = pa.Column(str, pa.Check.isin(list(VALID_LABELS)))
    return pa.DataFrameSchema(columns, coerce=True, strict=False, name="census_adult")


def validate_data(df: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Validate the data. Any failure raises and therefore stops the pipeline."""
    return get_data_schema(include_target=include_target).validate(df, lazy=True)
