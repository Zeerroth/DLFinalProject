"""Data loading, cleaning and reproducible train/validation/test splits.

The raw file is the UCI *Default of Credit Card Clients* workbook.  Its first
row is a super-header ("X1, X2, ...") and the second row holds the real column
names, so we read with ``header=1``.
"""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


# --------------------------------------------------------------------------- #
# Loading & cleaning
# --------------------------------------------------------------------------- #
def load_raw() -> pd.DataFrame:
    """Read the raw .xls and return a frame with cleaned column names."""
    df = pd.read_excel(C.RAW_XLS, header=1)
    df = df.rename(columns={"default payment next month": C.TARGET,
                            "PAY_0": "PAY_0"})  # explicit no-op: keep the quirk name
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Light, leakage-free cleaning.

    * Recode the undocumented ``EDUCATION`` codes {0,5,6} into the documented
      "others" category (4) and ``MARRIAGE`` code {0} into "others" (3).
    * Cast categoricals to integer category codes (kept numeric for one-hot).
    * Leave repayment-status codes (-2,-1,0,...,9) untouched -- they are
      meaningful ordered values handled as numeric / ordinal features.
    """
    df = df.copy()

    # Undocumented category codes -> "others"
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

    # Drop exact duplicate rows if any (none expected) -- keep ID for traceability
    n_before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != C.ID_COL]).reset_index(drop=True)
    n_after = len(df)
    if n_after != n_before:
        print(f"[clean] dropped {n_before - n_after} duplicate rows")

    return df


def get_clean_frame() -> pd.DataFrame:
    """Load + clean the raw data (no engineered features, no split)."""
    return clean(load_raw())


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(df: pd.DataFrame, save: bool = True) -> dict:
    """Stratified train/val/test split on the default target.

    Returns a dict of positional index arrays (into ``df``) for each split and
    optionally persists them to ``splits.json`` so every notebook/script uses
    the identical partition.
    """
    idx = np.arange(len(df))
    y = df[C.TARGET].values
    f = C.SPLIT_FRACTIONS

    # First carve out the test set, then split the remainder into train/val.
    idx_trainval, idx_test = train_test_split(
        idx, test_size=f["test"], stratify=y, random_state=C.RANDOM_SEED)
    val_relative = f["val"] / (f["train"] + f["val"])
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_relative,
        stratify=y[idx_trainval], random_state=C.RANDOM_SEED)

    splits = {
        "train": np.sort(idx_train).tolist(),
        "val": np.sort(idx_val).tolist(),
        "test": np.sort(idx_test).tolist(),
    }
    if save:
        with open(C.SPLITS_JSON, "w") as fh:
            json.dump(splits, fh)
    return splits


def load_splits() -> dict:
    with open(C.SPLITS_JSON) as fh:
        s = json.load(fh)
    return {k: np.asarray(v, dtype=int) for k, v in s.items()}


def split_frame(df: pd.DataFrame, splits: dict | None = None):
    """Return (df_train, df_val, df_test) using saved/passed split indices."""
    if splits is None:
        splits = load_splits()
    return (df.iloc[splits["train"]].reset_index(drop=True),
            df.iloc[splits["val"]].reset_index(drop=True),
            df.iloc[splits["test"]].reset_index(drop=True))


def split_summary(df: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Per-split observation counts and default rates (for Table 1)."""
    rows = []
    for name in ["train", "val", "test"]:
        sub = df.iloc[splits[name]]
        n = len(sub)
        d = int(sub[C.TARGET].sum())
        rows.append({
            "split": name,
            "n_observations": n,
            "n_default": d,
            "default_rate": round(d / n, 4),
            "n_non_default": n - d,
            "non_default_rate": round((n - d) / n, 4),
        })
    full = df
    n = len(full); d = int(full[C.TARGET].sum())
    rows.append({"split": "all", "n_observations": n, "n_default": d,
                 "default_rate": round(d / n, 4), "n_non_default": n - d,
                 "non_default_rate": round((n - d) / n, 4)})
    return pd.DataFrame(rows)
