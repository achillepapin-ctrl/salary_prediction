import pytest

from salary_prediction.io.config_loader import (
    DEFAULT_CATALOG_PATH,
    CatalogKeyError,
    load_dataset_catalog,
)


def test_catalog_loads_adult_settings(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text(
        """
datasets:
  adult:
    raw_path: data/raw/adult.csv
    target_column: salary
""".strip()
    )

    catalog = load_dataset_catalog(catalog_file)

    assert catalog.datasets.adult.raw_path == "data/raw/adult.csv"
    assert catalog.datasets.adult.target_column == "salary"


def test_project_catalog_is_valid():
    catalog = load_dataset_catalog()  # default path relative to the project root
    assert DEFAULT_CATALOG_PATH.name == "data_catalog.yaml"
    assert catalog.datasets.adult.target_column == "salary"
    assert catalog.datasets.adult.random_seed == 42


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset catalog not found"):
        load_dataset_catalog(tmp_path / "missing.yaml")


def test_missing_required_key_raises_clear_error(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text("datasets:\n  adult:\n    raw_path: data/raw/adult.csv\n")
    with pytest.raises(CatalogKeyError, match="datasets.adult.target_column"):
        load_dataset_catalog(catalog_file)


def test_missing_datasets_section_raises(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text("other: 1\n")
    with pytest.raises(CatalogKeyError, match="datasets"):
        load_dataset_catalog(catalog_file)
