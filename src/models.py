"""Model registry: estimator factories, small validation-tuning grids, and the
gradient-boosting backend resolver.

Each entry exposes:
    make(**params) -> sklearn-compatible estimator
    grid           -> list[dict] of params to try (validation-selected)
    scale          -> bool, whether numeric features should be standardised
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from . import config as C


# --------------------------------------------------------------------------- #
# Gradient-boosting backend (prefer XGBoost, then LightGBM, then sklearn HGB)
# --------------------------------------------------------------------------- #
def resolve_boosting_backend() -> str:
    try:
        import xgboost  # noqa: F401
        return "xgboost"
    except Exception:
        pass
    try:
        import lightgbm  # noqa: F401
        return "lightgbm"
    except Exception:
        pass
    return "histgb"


BOOSTING_BACKEND = resolve_boosting_backend()


def make_boosting(scale_pos_weight: float = 1.0, **params):
    backend = BOOSTING_BACKEND
    if backend == "xgboost":
        from xgboost import XGBClassifier
        kw = dict(n_estimators=400, max_depth=4, learning_rate=0.1,
                  subsample=0.9, colsample_bytree=0.9, min_child_weight=1.0,
                  tree_method="hist", eval_metric="logloss",
                  scale_pos_weight=scale_pos_weight, n_jobs=-1,
                  random_state=C.RANDOM_SEED)
        kw.update(params)
        return XGBClassifier(**kw)
    if backend == "lightgbm":
        from lightgbm import LGBMClassifier
        kw = dict(n_estimators=400, num_leaves=31, learning_rate=0.1,
                  subsample=0.9, colsample_bytree=0.9,
                  scale_pos_weight=scale_pos_weight, n_jobs=-1,
                  random_state=C.RANDOM_SEED, verbose=-1)
        kw.update(params)
        return LGBMClassifier(**kw)
    # sklearn fallback
    from sklearn.ensemble import HistGradientBoostingClassifier
    kw = dict(max_iter=400, max_depth=None, learning_rate=0.1,
              class_weight="balanced", random_state=C.RANDOM_SEED)
    kw.update({k: v for k, v in params.items() if k in
               {"max_iter", "max_depth", "learning_rate", "l2_regularization"}})
    return HistGradientBoostingClassifier(**kw)


def boosting_backend_display() -> str:
    return {"xgboost": "XGBoost", "lightgbm": "LightGBM",
            "histgb": "HistGradientBoosting"}[BOOSTING_BACKEND]


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    make: Callable
    grid: list = field(default_factory=lambda: [{}])
    scale: bool = False
    needs_class_weight: bool = False


def _logreg(**p):
    kw = dict(max_iter=3000, class_weight="balanced",
              solver="lbfgs", random_state=C.RANDOM_SEED)
    kw.update(p)
    return LogisticRegression(**kw)


def _rf(**p):
    kw = dict(n_estimators=400, max_depth=None, min_samples_leaf=1,
              class_weight="balanced", n_jobs=-1, random_state=C.RANDOM_SEED)
    kw.update(p)
    return RandomForestClassifier(**kw)


def _mlp(**p):
    kw = dict(hidden_layer_sizes=(128, 64), alpha=1e-4, learning_rate_init=1e-3,
              max_iter=300, early_stopping=True, n_iter_no_change=15,
              validation_fraction=0.15, random_state=C.RANDOM_SEED)
    kw.update(p)
    return MLPClassifier(**kw)


def registry(scale_pos_weight: float = 1.0) -> dict:
    return {
        "majority": ModelSpec(
            make=lambda **p: DummyClassifier(strategy="prior"),
            grid=[{}], scale=False),
        "logreg": ModelSpec(
            make=_logreg,
            grid=[{"C": c} for c in (0.05, 0.1, 0.5, 1.0)],
            scale=True),
        "rf": ModelSpec(
            make=_rf,
            grid=[{"max_depth": d, "min_samples_leaf": l}
                  for d in (None, 12) for l in (1, 5)],
            scale=False),
        "gbm": ModelSpec(
            make=lambda **p: make_boosting(scale_pos_weight=scale_pos_weight, **p),
            grid=[{"max_depth": d, "learning_rate": lr}
                  for d in (3, 5) for lr in (0.05, 0.1)],
            scale=False),
        "mlp": ModelSpec(
            make=_mlp,
            grid=[{"hidden_layer_sizes": h, "alpha": a}
                  for h in ((64,), (128, 64)) for a in (1e-4, 1e-3)],
            scale=True),
    }
