"""Leakage-safe preprocessing pipelines.

A :class:`ColumnTransformer` is built per (feature_set, model_kind).  It is
fit *inside* the model pipeline, i.e. only on the training fold, so scalers and
encoders never see validation/test data.

* ``scale`` models (logreg, mlp, tabnet): standardise numeric columns,
  one-hot encode the low-cardinality categoricals.
* ``tree`` models (rf, gbm): pass numeric columns through unscaled, one-hot
  the categoricals.
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from . import features as F


# OneHotEncoder kwarg name changed across sklearn versions (sparse -> sparse_output)
def _ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:                                   # pragma: no cover
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(feature_set: str, scale: bool) -> ColumnTransformer:
    num_cols, cat_cols = F.feature_columns(feature_set)
    numeric_tf = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric_tf, num_cols),
            ("cat", _ohe(), cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator, feature_set: str, scale: bool) -> Pipeline:
    return Pipeline([
        ("pre", build_preprocessor(feature_set, scale)),
        ("clf", estimator),
    ])


def feature_names_after_preprocess(pipeline: Pipeline) -> list[str]:
    """Output feature names of a *fitted* pipeline's preprocessor."""
    pre = pipeline.named_steps["pre"]
    return list(pre.get_feature_names_out())
