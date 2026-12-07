import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from salary_prediction.job.preprocessing import (
    clean_data,
    normalize_salary_labels,
    validate_data,
)


def test_clean_removes_missing_and_duplicate_rows(raw_df):
    cleaned = clean_data(raw_df)

    assert len(raw_df) == 4
    assert len(cleaned) == 2  # 1 duplicate + 1 row with '?' removed
    assert not cleaned.isna().any().any()
    assert not cleaned.duplicated().any()
    assert "?" not in cleaned["occupation"].tolist()


def test_clean_trims_and_lowercases_text(raw_df):
    cleaned = clean_data(raw_df)
    assert cleaned.loc[0, "workclass"] == "state-gov"
    assert cleaned.loc[0, "native_country"] == "united-states"


def test_salary_labels_are_normalized():
    labels = pd.Series([" <=50K", ">50K.", " >50K ", "<=50K."])
    assert normalize_salary_labels(labels).tolist() == ["<=50k", ">50k", ">50k", "<=50k"]


def test_valid_data_passes_schema(clean_df):
    validated = validate_data(clean_df)
    assert len(validated) == len(clean_df)


def test_schema_rejects_invalid_data(clean_df):
    invalid = clean_df.copy()
    invalid.loc[0, "age"] = -5
    invalid.loc[1, "salary"] = "maybe"
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_data(invalid)


def test_schema_rejects_missing_column(clean_df):
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_data(clean_df.drop(columns=["occupation"]))
