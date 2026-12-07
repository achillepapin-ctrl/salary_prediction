"""Logging and small reusable utilities."""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path

from salary_prediction.commons.constants import PROJECT_ROOT


def get_logger(name: str = "salary_prediction") -> logging.Logger:
    """Return a logger with a single, readable stream handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def get_git_commit(repo_dir: Path = PROJECT_ROOT) -> str:
    """Return the current Git commit SHA, or 'unknown' outside a Git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def file_sha256(path: Path, length: int = 12) -> str:
    """Return a short SHA-256 fingerprint of a file, used as a dataset version."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


def get_mlflow_tracking_uri() -> str:
    """Read the tracking URI from the environment, defaulting to a local SQLite DB."""
    default_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
    return os.environ.get("MLFLOW_TRACKING_URI", default_uri)
