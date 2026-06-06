# %% [markdown]
# # Notebook 01 — Data & Exploratory Data Analysis
#
# Loads the UCI *Default of Credit Card Clients* data, cleans it, builds the
# engineered features, creates the stratified train/val/test split, and runs
# the EDA that motivates the modelling and feature-engineering choices.
# Outputs: processed parquet, `splits.json`, Tables 1–3 + EDA tables, Figs 1–3.

# %%
import os, sys
def _find_root():
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    while here != os.path.dirname(here):
        if os.path.isdir(os.path.join(here, "src")):
            return here
        here = os.path.dirname(here)
    return os.getcwd()
sys.path.insert(0, _find_root())
try:  # UTF-8 console so non-ASCII summaries print under any Windows code page
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from src import config as C, data, features, io_utils as IO, plotting as PL

pd.set_option("display.width", 160)

# %% [markdown]
# ## 1. Load, clean, and engineer features

# %%
df_raw = data.load_raw()
print("raw shape:", df_raw.shape)
df = data.clean(df_raw)
df = features.add_engineered_features(df)
print("processed shape:", df.shape)
df.to_parquet(C.PROCESSED_PARQUET)
print("saved ->", C.PROCESSED_PARQUET)

# %% [markdown]
# ## 2. Data-quality checks

# %%
quality = pd.DataFrame({
    "n_missing": df.isna().sum(),
    "n_unique": df.nunique(),
    "min": df.min(numeric_only=True),
    "max": df.max(numeric_only=True),
})
quality = quality.reset_index().rename(columns={"index": "column"})
IO.save_table(quality, "eda_data_quality")
print("total missing values:", int(df.isna().sum().sum()))
print("rows dropped as exact duplicates vs raw:", len(df_raw) - len(df))
print("EDUCATION categories after recode:", sorted(df["EDUCATION"].unique()))
print("MARRIAGE categories after recode:", sorted(df["MARRIAGE"].unique()))
print("PAY_0 value set:", sorted(df["PAY_0"].unique()))

# %% [markdown]
# ## 3. Stratified split + Table 1 (split summary)

# %%
splits = data.make_splits(df)
IO.save_targets(df.iloc[splits["train"]][C.TARGET].values,
                df.iloc[splits["val"]][C.TARGET].values,
                df.iloc[splits["test"]][C.TARGET].values)
t1 = data.split_summary(df, splits)
IO.save_table(t1, "table01_split_summary")
print(t1.to_string(index=False))

# %% [markdown]
# ## 4. Table 2 (feature groups) and Table 3 (engineered definitions)

# %%
rel = {
    "Credit limit": "Higher limit usually signals lower risk",
    "Demographic": "Weak/secondary signal expected",
    "Repayment status": "Expected strongest default signal",
    "Bill amount": "Exposure / utilisation context",
    "Payment amount": "Repayment capacity / behaviour",
}
t2 = pd.DataFrame([
    {"feature_group": g, "example_variables": ", ".join(cols[:3]) + ("..." if len(cols) > 3 else ""),
     "n_variables": len(cols), "expected_relevance": rel[g]}
    for g, cols in C.FEATURE_GROUPS.items()
])
IO.save_table(t2, "table02_feature_groups")
print(t2.to_string(index=False))

t3 = features.engineered_feature_table()
IO.save_table(t3, "table03_engineered_definitions")
print("\nengineered features:", len(t3))

# %% [markdown]
# ## 5. Class distribution (Figure 1)

# %%
PL.plot_class_distribution(df[C.TARGET].values)
print("default rate:", round(df[C.TARGET].mean(), 4))

# %% [markdown]
# ## 6. Default rate by repayment status (Figure 2)
# The most recent repayment-status code `PAY_0` is the central credit-risk signal.

# %%
pay0 = (df.groupby("PAY_0")[C.TARGET].agg(["mean", "count"])
        .reset_index().rename(columns={"mean": "default_rate", "count": "n"}))
IO.save_table(pay0, "eda_default_rate_by_pay0")
PL.plot_default_rate_by_category(
    df, "PAY_0", C.TARGET, "fig02_default_rate_by_repayment_status",
    order=sorted(df["PAY_0"].unique()),
    title="Default rate by most-recent repayment status (PAY_0)",
    xlabel="PAY_0 (−2,−1 = no delay/paid · 0 = revolving · ≥1 = months delayed)")
print(pay0.to_string(index=False))

# %% [markdown]
# ## 7. Default rate by demographics and by engineered risk flags (Figure 3)

# %%
demo_rows = []
for col, mapping in [("SEX", {1: "male", 2: "female"}),
                     ("EDUCATION", {1: "grad", 2: "univ", 3: "high-school", 4: "other"}),
                     ("MARRIAGE", {1: "married", 2: "single", 3: "other"})]:
    g = df.groupby(col)[C.TARGET].agg(["mean", "count"]).reset_index()
    for _, r in g.iterrows():
        demo_rows.append({"variable": col, "category": mapping.get(int(r[col]), int(r[col])),
                          "default_rate": round(r["mean"], 4), "n": int(r["count"])})
demo = pd.DataFrame(demo_rows)
IO.save_table(demo, "eda_default_rate_by_demographics")
print(demo.to_string(index=False))

flag_rows = []
for flag in ["eng_any_delay", "eng_repeated_delay", "eng_high_util", "eng_low_recent_payment"]:
    for v in [0, 1]:
        sub = df[df[flag] == v]
        flag_rows.append({"flag": flag, "value": v,
                          "default_rate": round(sub[C.TARGET].mean(), 4), "n": len(sub)})
flags = pd.DataFrame(flag_rows)
IO.save_table(flags, "eda_default_rate_by_eng_flags")
print("\n", flags.to_string(index=False))

# default rate by engineered risk flag = value 1, for the figure
flag1 = flags[flags["value"] == 1].copy()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(flag1["flag"], flag1["default_rate"], color="#2c3e50")
ax.axhline(df[C.TARGET].mean(), color="#e74c3c", ls="--", label=f"overall = {df[C.TARGET].mean():.2%}")
ax.set_ylabel("Default rate (flag = 1)"); ax.set_title("Default rate by engineered risk flag")
ax.set_xticklabels(flag1["flag"], rotation=20, ha="right", fontsize=8); ax.legend()
fig.savefig(os.path.join(C.FIGURES, "fig03_default_rate_by_eng_flags.png"), bbox_inches="tight")
plt.close(fig)

# %% [markdown]
# ## 8. Redundancy among bill variables and recent-vs-old repayment

# %%
bill_corr = df[C.BILL_COLS].corr()
IO.save_table(bill_corr.round(3).reset_index(), "eda_bill_correlation")
off = bill_corr.values[np.triu_indices(len(C.BILL_COLS), 1)]
print("BILL_AMT* mean pairwise correlation:", round(float(off.mean()), 3),
      "(high -> redundant monthly bills)")
print("default rate | recent PAY_0>0:", round(df[df.PAY_0 > 0][C.TARGET].mean(), 3),
      "| old PAY_6>0:", round(df[df.PAY_6 > 0][C.TARGET].mean(), 3))

# %% [markdown]
# ## 9. EDA takeaways
# * Classes are imbalanced (~22% default) → accuracy is a weak headline metric.
# * Recent repayment status (PAY_0) shows a strong monotone link to default.
# * Engineered delay/utilisation flags separate risk well above the base rate.
# * Monthly bill amounts are highly correlated (redundant) → motivates summaries.
print("\nNotebook 01 complete.")
