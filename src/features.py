"""Interpretable, leakage-free engineered features.

Every engineered feature is a deterministic function of pre-outcome columns
(repayment status, bills, payments, credit limit).  No target information is
used.  Ratios are computed with safe division and clipped to a sane range so
they do not destabilise the linear / MLP models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


# Engineered feature names, grouped (kept in one list for column selection).
ENGINEERED_COLS = [
    # repayment-history summaries
    "eng_pay_max", "eng_pay_mean", "eng_n_delayed", "eng_pay_recent", "eng_pay_trend",
    # bill-amount summaries
    "eng_bill_mean", "eng_bill_max", "eng_bill_recent", "eng_bill_trend",
    # payment-amount summaries
    "eng_payamt_mean", "eng_payamt_max", "eng_payamt_recent", "eng_payamt_trend",
    # utilisation-style ratios (bill / limit)
    "eng_util_mean", "eng_util_recent",
    # payment-to-bill ratios
    "eng_pay_to_bill_recent", "eng_pay_to_bill_mean",
    # behavioural flags
    "eng_any_delay", "eng_repeated_delay", "eng_high_util",
    "eng_low_recent_payment", "eng_low_repayment_flag",
]


def _safe_ratio(num: pd.Series, den: pd.Series, clip=(0.0, 2.0)) -> pd.Series:
    """num/den, returning 0 when the denominator is non-positive, clipped."""
    den = den.astype(float)
    num = num.astype(float)
    out = np.where(den > 0, num / den.replace(0, np.nan), 0.0)
    out = np.nan_to_num(out, nan=0.0, posinf=clip[1], neginf=0.0)
    return pd.Series(np.clip(out, clip[0], clip[1]), index=num.index)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the engineered columns appended.

    Computed purely row-wise, so it is safe to apply before or after splitting
    (it induces no train/test leakage).
    """
    df = df.copy()
    repay = df[C.REPAY_COLS]
    bill = df[C.BILL_COLS]
    payamt = df[C.PAY_AMT_COLS]
    limit = df["LIMIT_BAL"].astype(float)

    # --- repayment-history summaries (codes >0 == delayed by >=1 month) ---
    df["eng_pay_max"] = repay.max(axis=1)
    df["eng_pay_mean"] = repay.mean(axis=1)
    df["eng_n_delayed"] = (repay > 0).sum(axis=1)
    df["eng_pay_recent"] = df[C.REPAY_COLS[0]]                 # PAY_0 (most recent)
    df["eng_pay_trend"] = df[C.REPAY_COLS[0]] - df[C.REPAY_COLS[-1]]   # recent - oldest

    # --- bill-amount summaries ---
    df["eng_bill_mean"] = bill.mean(axis=1)
    df["eng_bill_max"] = bill.max(axis=1)
    df["eng_bill_recent"] = df[C.BILL_COLS[0]]
    df["eng_bill_trend"] = df[C.BILL_COLS[0]] - df[C.BILL_COLS[-1]]

    # --- payment-amount summaries ---
    df["eng_payamt_mean"] = payamt.mean(axis=1)
    df["eng_payamt_max"] = payamt.max(axis=1)
    df["eng_payamt_recent"] = df[C.PAY_AMT_COLS[0]]
    df["eng_payamt_trend"] = df[C.PAY_AMT_COLS[0]] - df[C.PAY_AMT_COLS[-1]]

    # --- utilisation-style ratios (bill / credit limit) ---
    df["eng_util_mean"] = _safe_ratio(df["eng_bill_mean"], limit)
    df["eng_util_recent"] = _safe_ratio(df["eng_bill_recent"], limit)

    # --- payment-to-bill ratios ---
    # recent payment (Sept, PAY_AMT1) pays toward the previous (Aug) bill BILL_AMT2.
    df["eng_pay_to_bill_recent"] = _safe_ratio(df["PAY_AMT1"], df["BILL_AMT2"])
    df["eng_pay_to_bill_mean"] = _safe_ratio(df["eng_payamt_mean"], df["eng_bill_mean"])

    # --- behavioural flags ---
    df["eng_any_delay"] = (df["eng_n_delayed"] >= 1).astype(int)
    df["eng_repeated_delay"] = (df["eng_n_delayed"] >= 2).astype(int)
    df["eng_high_util"] = (df["eng_util_recent"] > 0.8).astype(int)
    df["eng_low_recent_payment"] = (df["PAY_AMT1"] <= 0).astype(int)
    df["eng_low_repayment_flag"] = (df["eng_pay_to_bill_recent"] < 0.05).astype(int)

    return df


# --------------------------------------------------------------------------- #
# Feature-set column selection
# --------------------------------------------------------------------------- #
def base_numeric_columns() -> list[str]:
    return list(C.BASE_NUMERIC_COLS)


def base_categorical_columns() -> list[str]:
    return list(C.CATEGORICAL_COLS)


def feature_columns(feature_set: str) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for 'base' or 'eng'."""
    num = base_numeric_columns()
    cat = base_categorical_columns()
    if feature_set == "eng":
        num = num + ENGINEERED_COLS
    elif feature_set != "base":
        raise ValueError(f"unknown feature_set {feature_set!r}")
    return num, cat


def engineered_feature_table() -> pd.DataFrame:
    """Definition table (Table 3 in the paper)."""
    defs = [
        ("eng_pay_max", "max(PAY_0,PAY_2..PAY_6)", "repayment status", "worst recent delay severity"),
        ("eng_pay_mean", "mean(PAY_0,PAY_2..PAY_6)", "repayment status", "overall delinquency level"),
        ("eng_n_delayed", "count(PAY_* > 0)", "repayment status", "how many months were delayed"),
        ("eng_pay_recent", "PAY_0", "repayment status", "most recent repayment status"),
        ("eng_pay_trend", "PAY_0 - PAY_6", "repayment status", "delinquency worsening (>0) vs improving"),
        ("eng_bill_mean", "mean(BILL_AMT1..6)", "bill amount", "typical outstanding balance"),
        ("eng_bill_max", "max(BILL_AMT1..6)", "bill amount", "peak exposure"),
        ("eng_bill_recent", "BILL_AMT1", "bill amount", "latest balance"),
        ("eng_bill_trend", "BILL_AMT1 - BILL_AMT6", "bill amount", "balance growth over 6 months"),
        ("eng_payamt_mean", "mean(PAY_AMT1..6)", "payment amount", "typical repayment size"),
        ("eng_payamt_max", "max(PAY_AMT1..6)", "payment amount", "largest repayment"),
        ("eng_payamt_recent", "PAY_AMT1", "payment amount", "latest repayment size"),
        ("eng_payamt_trend", "PAY_AMT1 - PAY_AMT6", "payment amount", "repayment growth over 6 months"),
        ("eng_util_mean", "mean bill / LIMIT_BAL", "bill+limit", "average credit utilisation"),
        ("eng_util_recent", "BILL_AMT1 / LIMIT_BAL", "bill+limit", "latest credit utilisation"),
        ("eng_pay_to_bill_recent", "PAY_AMT1 / BILL_AMT2", "pay+bill", "recent repayment coverage of prior bill"),
        ("eng_pay_to_bill_mean", "mean pay / mean bill", "pay+bill", "average repayment coverage"),
        ("eng_any_delay", "1 if any PAY_* > 0", "repayment status", "any delinquency present"),
        ("eng_repeated_delay", "1 if >=2 months delayed", "repayment status", "persistent delinquency"),
        ("eng_high_util", "1 if recent util > 0.8", "bill+limit", "near credit-limit exposure"),
        ("eng_low_recent_payment", "1 if PAY_AMT1 <= 0", "payment amount", "no recent repayment"),
        ("eng_low_repayment_flag", "1 if pay/bill < 0.05", "pay+bill", "very low repayment vs bill"),
    ]
    return pd.DataFrame(defs, columns=["engineered_feature", "formula", "source_group", "intuition"])
