"""Read, download and write datasets. All file I/O of the project lives here."""

from __future__ import annotations

import urllib.request
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from salary_prediction.commons.constants import RAW_COLUMNS, TARGET_COLUMN
from salary_prediction.commons.utils import get_logger

logger = get_logger(__name__)


def download_raw_data(urls: Iterable[str], destination: Path, timeout: int = 60) -> Path:
    """Download the raw CSV from the first URL that answers with data."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            logger.info("Downloading raw data from %s", url)
            request = urllib.request.Request(url, headers={"User-Agent": "salary-prediction"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content = response.read()
            head = content[:200].lstrip().lower()
            if head.startswith((b"<!doctype", b"<html")) or len(content) < 1000:
                raise ValueError("the URL returned an HTML page instead of a CSV file")
            destination.write_bytes(content)
            logger.info("Saved %s (%d bytes)", destination, len(content))
            return destination
        except Exception as error:  # try the next source
            errors.append(f"{url}: {error}")
            logger.warning("Download failed: %s", error)
    raise RuntimeError(
        "Could not download the dataset. Copy the CSV manually to "
        f"{destination}.\n" + "\n".join(errors)
    )


def ensure_raw_data(raw_path: Path, urls: Iterable[str] = ()) -> Path:
    """Return the raw file path, downloading it first if it is missing."""
    raw_path = Path(raw_path)
    if raw_path.is_file():
        return raw_path
    return download_raw_data(urls, raw_path)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """'education-num ' -> 'education_num'. Also maps 'income' to the target name."""
    df = df.copy()
    df.columns = [
        str(column).strip().lower().replace("-", "_").replace(" ", "_")
        for column in df.columns
    ]
    if TARGET_COLUMN not in df.columns and "income" in df.columns:
        df = df.rename(columns={"income": TARGET_COLUMN})
    return df


def load_raw_data(path: Path) -> pd.DataFrame:
    """Read the raw census CSV, with or without a header line."""
    path = Path(path)
    with path.open(encoding="utf-8", errors="replace") as handle:
        first_line = handle.readline().lower()
    has_header = "age" in first_line
    df = pd.read_csv(
        path,
        header=0 if has_header else None,
        names=None if has_header else RAW_COLUMNS,
        skipinitialspace=True,
        comment="|",  # adult.test starts with a '|1x3 Cross validator' line
    )
    return normalize_column_names(df).dropna(how="all")


def save_processed_data(
    df: pd.DataFrame,
    parquet_path: Path | None = None,
    delta_path: Path | None = None,
) -> dict:
    """Save the cleaned dataset as Parquet and/or a versioned Delta Lake table."""
    info: dict = {}
    if parquet_path is not None:
        parquet_path = Path(parquet_path)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
        info["parquet_path"] = str(parquet_path)
    if delta_path is not None:
        from deltalake import DeltaTable, write_deltalake

        delta_path = Path(delta_path)
        delta_path.parent.mkdir(parents=True, exist_ok=True)
        write_deltalake(str(delta_path), df.reset_index(drop=True), mode="overwrite")
        info["delta_path"] = str(delta_path)
        info["delta_version"] = DeltaTable(str(delta_path)).version()
    return info


def load_delta_version(delta_path: Path, version: int | None = None) -> pd.DataFrame:
    """Read a Delta table, optionally at a previous version (time travel)."""
    from deltalake import DeltaTable

    return DeltaTable(str(delta_path), version=version).to_pandas()
