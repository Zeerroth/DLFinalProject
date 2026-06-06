"""Central configuration: paths, constants, feature groups, cost model.

Everything else in ``src`` imports from here so that splits, costs, feature
definitions and output locations are defined in exactly one place.
"""
from __future__ import annotations

import os
import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_RAW = os.path.join(ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")
TABLES = os.path.join(RESULTS, "tables")
PREDS = os.path.join(RESULTS, "predictions")
MODELS_DIR = os.path.join(RESULTS, "models")
METRICS_DIR = os.path.join(RESULTS, "metrics")
FIGURES = os.path.join(ROOT, "figures")
PAPER = os.path.join(ROOT, "paper")

for _d in (DATA_RAW, DATA_PROCESSED, TABLES, PREDS, MODELS_DIR, METRICS_DIR, FIGURES, PAPER):
    os.makedirs(_d, exist_ok=True)

RAW_XLS = os.path.join(DATA_RAW, "default of credit card clients.xls")
PROCESSED_PARQUET = os.path.join(DATA_PROCESSED, "credit_default_processed.parquet")
SPLITS_JSON = os.path.join(DATA_PROCESSED, "splits.json")

# --------------------------------------------------------------------------- #
# Reproducibility / split design
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
SPLIT_FRACTIONS = {"train": 0.60, "val": 0.20, "test": 0.20}

TARGET = "default"          # renamed from "default payment next month"
ID_COL = "ID"

# --------------------------------------------------------------------------- #
# Raw column groups (Default of Credit Card Clients, UCI id=350)
# Repayment-status / bill / payment columns are listed MOST-RECENT -> OLDEST.
# The dataset quirk: the first repayment-status column is named PAY_0 (Sept
# 2005, most recent) and there is no PAY_1; PAY_2..PAY_6 follow Aug..Apr.
# --------------------------------------------------------------------------- #
REPAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]   # recent -> old
BILL_COLS = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
PAY_AMT_COLS = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]
DEMOGRAPHIC_NUMERIC = ["LIMIT_BAL", "AGE"]

# Base numeric features = credit limit + age + repayment status + bills + payments
BASE_NUMERIC_COLS = DEMOGRAPHIC_NUMERIC + REPAY_COLS + BILL_COLS + PAY_AMT_COLS

# Human-readable feature-group map (used for the feature-group summary table).
FEATURE_GROUPS = {
    "Credit limit": ["LIMIT_BAL"],
    "Demographic": ["SEX", "EDUCATION", "MARRIAGE", "AGE"],
    "Repayment status": REPAY_COLS,
    "Bill amount": BILL_COLS,
    "Payment amount": PAY_AMT_COLS,
}

# --------------------------------------------------------------------------- #
# Cost model
#   FN = predict non-default but client defaults   (costly: missed default)
#   FP = predict default but client does not        (less costly: lost customer)
#   Expected Cost = (FN * C_FN + FP * C_FP) / N
# --------------------------------------------------------------------------- #
C_FP = 1.0
PRIMARY_COST_RATIO = 5            # C_FN : C_FP = 5 : 1
COST_RATIOS = [2, 5, 10]          # sensitivity analysis

THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)

# --------------------------------------------------------------------------- #
# Model registry -- (key -> display name).  feature_set is encoded in the key
# suffix: "__base" or "__eng".
# --------------------------------------------------------------------------- #
MODEL_DISPLAY = {
    "majority": "Majority baseline",
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "gbm": "Gradient Boosting",      # XGBoost / LightGBM / HistGB (resolved at runtime)
    "mlp": "MLP",
    "tabnet": "TabNet",
}
FEATURESET_DISPLAY = {"base": "Base", "eng": "Base+Engineered"}


def model_key(name: str, feature_set: str) -> str:
    return f"{name}__{feature_set}"


def split_key(key: str):
    name, fs = key.split("__")
    return name, fs
