"""Cost-sensitive threshold sweeps and selection.

Thresholds are always *selected on validation probabilities* and then applied
once to the test set -- the test set never participates in tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .metrics import confusion_counts, expected_cost, cost_ratio_to_weights


def sweep(y_true, proba, c_fn: float, c_fp: float = C.C_FP,
          grid: np.ndarray | None = None) -> pd.DataFrame:
    """Expected cost (and confusion counts) at every threshold in the grid."""
    if grid is None:
        grid = C.THRESHOLD_GRID
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    rows = []
    for t in grid:
        y_pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_counts(y_true, y_pred)
        n = len(y_true)
        rows.append({
            "threshold": round(float(t), 4),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "expected_cost": (fn * c_fn + fp * c_fp) / n,
        })
    return pd.DataFrame(rows)


def best_threshold_by_cost(y_val, p_val, c_fn: float, c_fp: float = C.C_FP,
                           grid: np.ndarray | None = None) -> float:
    """Threshold that minimises validation expected cost (ties -> highest
    threshold, i.e. the most conservative / fewest false positives)."""
    sw = sweep(y_val, p_val, c_fn, c_fp, grid)
    min_cost = sw["expected_cost"].min()
    best = sw[np.isclose(sw["expected_cost"], min_cost)]["threshold"].max()
    return float(best)


def select_threshold_for_ratio(y_val, p_val, ratio: float,
                               grid: np.ndarray | None = None) -> float:
    c_fn, c_fp = cost_ratio_to_weights(ratio)
    return best_threshold_by_cost(y_val, p_val, c_fn, c_fp, grid)


def evaluate_at_threshold(y_true, proba, threshold: float, c_fn: float,
                          c_fp: float = C.C_FP) -> dict:
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)
    n = len(y_true)
    return {
        "threshold": round(float(threshold), 4),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "expected_cost": (fn * c_fn + fp * c_fp) / n,
    }
