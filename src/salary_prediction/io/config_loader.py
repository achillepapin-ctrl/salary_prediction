"""Load the dataset catalog (confs/data_catalog.yaml) with OmegaConf."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from salary_prediction.commons.constants import PROJECT_ROOT

DEFAULT_CATALOG_PATH = PROJECT_ROOT / "confs" / "data_catalog.yaml"
REQUIRED_DATASET_KEYS = ("raw_path", "target_column")


class CatalogKeyError(KeyError):
    """Raised when a required key is missing from the dataset catalog."""

    def __str__(self) -> str:  # KeyError adds quotes by default; keep the message readable
        return str(self.args[0]) if self.args else ""


def load_dataset_catalog(path: str | Path | None = None) -> DictConfig:
    """Read and validate the dataset catalog.

    Args:
        path: catalog file. Defaults to ``<project root>/confs/data_catalog.yaml``.

    Returns:
        The catalog as an OmegaConf ``DictConfig`` (attribute access supported).

    Raises:
        FileNotFoundError: the catalog file does not exist.
        CatalogKeyError: ``datasets`` or a required dataset key is missing.
    """
    catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"Dataset catalog not found: {catalog_path}. "
            "Create confs/data_catalog.yaml or pass an explicit path."
        )

    catalog = OmegaConf.load(catalog_path)
    if not isinstance(catalog, DictConfig) or not catalog.get("datasets"):
        raise CatalogKeyError(f"Missing required key 'datasets' in {catalog_path}")

    for dataset_name, dataset in catalog.datasets.items():
        if not isinstance(dataset, DictConfig):
            raise CatalogKeyError(
                f"Dataset '{dataset_name}' in {catalog_path} must be a mapping"
            )
        for key in REQUIRED_DATASET_KEYS:
            if dataset.get(key) in (None, ""):
                raise CatalogKeyError(
                    f"Missing required key 'datasets.{dataset_name}.{key}' in {catalog_path}"
                )
    return catalog


def resolve_project_path(path: str | Path) -> Path:
    """Turn a catalog path (relative to the project root) into an absolute path."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path
