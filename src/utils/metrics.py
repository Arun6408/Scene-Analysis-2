from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float]

    def as_dict(self) -> Dict[str, float]:
        d: Dict[str, float] = {
            "accuracy": float(self.accuracy),
            "precision": float(self.precision),
            "recall": float(self.recall),
            "f1": float(self.f1),
        }
        if self.roc_auc is not None:
            d["roc_auc"] = float(self.roc_auc)
        return d


@torch.no_grad()
def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    average: str = "macro",
) -> Metrics:
    y_pred = y_prob.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)

    roc = None
    try:
        # multi-class one-vs-rest
        roc = roc_auc_score(y_true, y_prob, multi_class="ovr", average=average)
    except Exception:
        roc = None

    return Metrics(accuracy=float(acc), precision=float(prec), recall=float(rec), f1=float(f1), roc_auc=roc)


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

