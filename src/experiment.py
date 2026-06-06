"""End-to-end training/evaluation for a single (model, feature-set).

Used by notebooks 02/03 (and 07 for TabNet via a thin wrapper).  Guarantees
that every model shares: the same splits, leakage-safe preprocessing,
validation-based tuning (no test peeking), prediction schema and on-disk
layout.
"""
from __future__ import annotations

import time
import joblib
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import config as C
from . import models as M
from . import preprocessing as P
from . import io_utils as IO
from .metrics import standard_metrics


def load_design_matrices(df: pd.DataFrame, splits: dict):
    """Return dict of train/val/test frames + target arrays."""
    tr, va, te = splits["train"], splits["val"], splits["test"]
    return {
        "X_train": df.iloc[tr], "y_train": df.iloc[tr][C.TARGET].values,
        "X_val": df.iloc[va], "y_val": df.iloc[va][C.TARGET].values,
        "X_test": df.iloc[te], "y_test": df.iloc[te][C.TARGET].values,
    }


def _scale_pos_weight(y_train) -> float:
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    return neg / pos if pos else 1.0


def run_model(name: str, feature_set: str, df: pd.DataFrame, splits: dict,
              save_model: bool = True, verbose: bool = True) -> dict:
    key = C.model_key(name, feature_set)
    d = load_design_matrices(df, splits)
    spw = _scale_pos_weight(d["y_train"])
    spec = M.registry(scale_pos_weight=spw)[name]

    t0 = time.time()
    best = {"ap": -1.0, "pipe": None, "params": None}
    for params in spec.grid:
        est = spec.make(**params)
        pipe = P.make_pipeline(est, feature_set, spec.scale)
        pipe.fit(d["X_train"], d["y_train"])
        p_val = pipe.predict_proba(d["X_val"])[:, 1]
        ap = average_precision_score(d["y_val"], p_val) if name != "majority" else 0.0
        if ap > best["ap"]:
            best = {"ap": ap, "pipe": pipe, "params": params}
    pipe = best["pipe"]
    fit_seconds = round(time.time() - t0, 2)

    p_val = pipe.predict_proba(d["X_val"])[:, 1]
    p_test = pipe.predict_proba(d["X_test"])[:, 1]

    IO.save_predictions(key, p_val, p_test)
    if save_model:
        joblib.dump(pipe, os.path.join(C.MODELS_DIR, f"{key}.joblib"))

    val_metrics = standard_metrics(d["y_val"], p_val, threshold=0.5)
    test_metrics = standard_metrics(d["y_test"], p_test, threshold=0.5)

    backend = M.boosting_backend_display() if name == "gbm" else None
    payload = {
        "key": key, "model": name, "model_display": C.MODEL_DISPLAY[name],
        "feature_set": feature_set,
        "feature_set_display": C.FEATURESET_DISPLAY[feature_set],
        "backend": backend,
        "best_params": _jsonable(best["params"]),
        "val_ap": float(best["ap"]),
        "fit_seconds": fit_seconds,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    IO.save_metrics(key, payload)

    if verbose:
        disp = C.MODEL_DISPLAY[name] + (f" [{backend}]" if backend else "")
        print(f"  {disp:28s} {C.FEATURESET_DISPLAY[feature_set]:16s} "
              f"PR-AUC(test)={test_metrics['pr_auc']:.4f} "
              f"ROC-AUC(test)={test_metrics['roc_auc']:.4f} "
              f"recall@.5={test_metrics['recall']:.3f} ({fit_seconds}s)")
    return payload


def _jsonable(params):
    if not params:
        return {}
    out = {}
    for k, v in params.items():
        out[k] = list(v) if isinstance(v, tuple) else v
    return out
