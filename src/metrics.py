"""Standard classification metrics, the relative-cost model, and helpers.

The cost convention (from the project plan):

    FN  -> predicted non-default, actually defaulted   (cost C_FN, the costly one)
    FP  -> predicted default, actually non-default      (cost C_FP)
    Expected Cost = (FN * C_FN + FP * C_FP) / N
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix,
)

from . import config as C


def confusion_counts(y_true, y_pred):
    """Return (tn, fp, fn, tp) robust to single-class predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def expected_cost(y_true, y_pred, c_fn: float, c_fp: float = C.C_FP) -> float:
    """Average relative misclassification cost per observation."""
    _, fp, fn, _ = confusion_counts(y_true, y_pred)
    n = len(y_true)
    return (fn * c_fn + fp * c_fp) / n


def standard_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Threshold-dependent + threshold-free metrics for one model."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)

    # ROC-AUC / PR-AUC need both classes present and varying scores.
    try:
        roc = roc_auc_score(y_true, proba)
    except ValueError:
        roc = float("nan")
    try:
        pr = average_precision_score(y_true, proba)
    except ValueError:
        pr = float("nan")

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc,
        "pr_auc": pr,
        "brier": brier_score_loss(y_true, proba),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "n": int(len(y_true)),
    }


def cost_ratio_to_weights(ratio: float, c_fp: float = C.C_FP):
    """Convert a C_FN:C_FP ratio into (c_fn, c_fp)."""
    return float(ratio) * c_fp, float(c_fp)
