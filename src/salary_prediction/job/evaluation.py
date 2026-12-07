"""Compute, compare and format classification metrics."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from salary_prediction.commons.constants import NEGATIVE_LABEL, POSITIVE_LABEL

METRIC_NAMES = ("accuracy", "precision", "recall", "f1")


def compute_metrics(y_true, y_pred, positive_label: str = POSITIVE_LABEL) -> dict:
    """Accuracy, precision, recall, F1 (positive label '>50k') and confusion matrix.

    The confusion matrix rows/columns are ordered [<=50k, >50k]:
    [[TN, FP], [FN, TP]].
    """
    labels = [NEGATIVE_LABEL, positive_label]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def select_best_model(results: dict[str, dict], metric: str = "f1") -> str:
    """Name of the model with the highest metric."""
    return max(results, key=lambda name: results[name][metric])


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per model, metrics and confusion-matrix cells as columns."""
    rows = []
    for name, metrics in results.items():
        (tn, fp), (fn, tp) = metrics["confusion_matrix"]
        row = {"model": name, **{m: round(metrics[m], 4) for m in METRIC_NAMES}}
        row.update({"TN": tn, "FP": fp, "FN": fn, "TP": tp})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("f1", ascending=False)


def comparison_markdown(results: dict[str, dict]) -> str:
    """Markdown version of the comparison table (needs 'tabulate')."""
    return comparison_table(results).to_markdown()
