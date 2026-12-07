import numpy as np
import pandas as pd
import pytest

CATEGORIES = {
    "workclass": ["private", "self-emp-not-inc", "state-gov"],
    "education": ["bachelors", "hs-grad", "masters"],
    "marital_status": ["never-married", "married-civ-spouse"],
    "occupation": ["exec-managerial", "craft-repair", "sales"],
    "relationship": ["husband", "not-in-family", "own-child"],
    "race": ["white", "black"],
    "sex": ["male", "female"],
    "native_country": ["united-states", "mexico"],
}


@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Small, valid, already-clean dataset (80 rows, both classes)."""
    rng = np.random.default_rng(0)
    n = 80
    data = {
        "age": rng.integers(18, 80, n),
        "fnlgt": rng.integers(20_000, 400_000, n),
        "education_num": rng.integers(1, 17, n),
        "capital_gain": rng.integers(0, 5_000, n),
        "capital_loss": rng.integers(0, 2_000, n),
        "hours_per_week": rng.integers(10, 70, n),
    }
    for column, values in CATEGORIES.items():
        data[column] = rng.choice(values, n)
    df = pd.DataFrame(data)
    df["salary"] = np.where(df["education_num"] + df["hours_per_week"] / 10 > 13, ">50k", "<=50k")
    return df


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Raw-looking rows: spaces, upper case, '?', a duplicate and dotted labels."""
    row = {
        "age": 39, "workclass": " State-gov", "fnlgt": 77516, "education": " Bachelors",
        "education_num": 13, "marital_status": " Never-married", "occupation": " Adm-clerical",
        "relationship": " Not-in-family", "race": " White", "sex": " Male", "capital_gain": 2174,
        "capital_loss": 0, "hours_per_week": 40, "native_country": " United-States",
        "salary": " <=50K",
    }
    unknown = {**row, "age": 50, "occupation": " ?"}
    rich = {**row, "age": 52, "salary": " >50K."}
    return pd.DataFrame([row, row, unknown, rich])
