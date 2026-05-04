from __future__ import annotations
"""
Standard classification metrics for deepfake detection.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_metrics(labels: list[int], preds: list[int], probs: list[float]) -> dict:
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "auc_roc": roc_auc_score(labels, probs),
    }


def aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    keys = fold_metrics[0].keys()
    result = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics if k in m]
        result[f"{k}_mean"] = float(np.mean(vals))
        result[f"{k}_std"] = float(np.std(vals))
    return result


def save_metrics(metrics: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
