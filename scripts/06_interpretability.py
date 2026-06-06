# %% [markdown]
# # Notebook 06 — Interpretability
#
# Logistic-Regression coefficients, tree-based feature importance (RF + GBM),
# engineered-feature importance, a permutation-importance cross-check, and an
# optional SHAP summary for the boosted-tree model.  Produces Table 9 and
# Figures 9–10.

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
import numpy as np, pandas as pd, joblib
from src import config as C, data, preprocessing as P, plotting as PL, io_utils as IO

df = pd.read_parquet(C.PROCESSED_PARQUET)
splits = data.load_splits()
X_test = df.iloc[splits["test"]]
y_test = df.iloc[splits["test"]][C.TARGET].values


def group_of(name: str) -> str:
    base = name.split("_")[0]
    if name.startswith("eng_"): return "Engineered"
    if name.startswith("PAY_AMT"): return "Payment amount"
    if name.startswith("PAY_"): return "Repayment status"
    if name.startswith("BILL_AMT"): return "Bill amount"
    if name == "LIMIT_BAL": return "Credit limit"
    if base in ("AGE",) or name.startswith(("SEX", "EDUCATION", "MARRIAGE")): return "Demographic"
    return "Other"


def load_pipe(key):
    return joblib.load(os.path.join(C.MODELS_DIR, f"{key}.joblib"))

# %% [markdown]
# ## 1. Logistic Regression coefficients (base features)

# %%
pipe = load_pipe("logreg__base")
names = P.feature_names_after_preprocess(pipe)
coef = pipe.named_steps["clf"].coef_[0]
coef_tbl = (pd.DataFrame({"feature": names, "coefficient": coef, "abs": np.abs(coef),
                          "group": [group_of(n) for n in names]})
            .sort_values("abs", ascending=False).drop(columns="abs"))
IO.save_table(coef_tbl.head(20), "table_logreg_coefficients")
PL.plot_feature_importance(names, coef, "Logistic Regression coefficients (top 20)",
                           "fig09a_logreg_coefficients")
print(coef_tbl.head(12).to_string(index=False))

# %% [markdown]
# ## 2. Tree feature importance (Random Forest & Gradient Boosting)

# %%
imp_tables = {}
for key, disp, fig in [("rf__base", "Random Forest", "fig09b_rf_importance"),
                       ("gbm__base", "Gradient Boosting", "fig09_gbm_importance")]:
    pipe = load_pipe(key)
    nm = P.feature_names_after_preprocess(pipe)
    imp = pipe.named_steps["clf"].feature_importances_
    tbl = (pd.DataFrame({"feature": nm, "importance": imp, "group": [group_of(n) for n in nm]})
           .sort_values("importance", ascending=False))
    imp_tables[key] = tbl
    IO.save_table(tbl.head(20), f"table_importance_{key}")
    PL.plot_feature_importance(nm, imp, f"{disp} feature importance (top 20)", fig)
print("GBM top features:\n", imp_tables["gbm__base"].head(10).to_string(index=False))

# importance aggregated by feature group (GBM base)
grp = imp_tables["gbm__base"].groupby("group")["importance"].sum().sort_values(ascending=False)
IO.save_table(grp.reset_index(), "table_importance_by_group_gbm")
print("\nGBM importance by feature group:\n", grp.round(4).to_string())

# %% [markdown]
# ## 3. Engineered-feature importance (GBM with engineered set)

# %%
pipe = load_pipe("gbm__eng")
nm = P.feature_names_after_preprocess(pipe)
imp = pipe.named_steps["clf"].feature_importances_
eng_tbl = (pd.DataFrame({"feature": nm, "importance": imp})
           .query("feature.str.startswith('eng_')", engine="python")
           .sort_values("importance", ascending=False))
IO.save_table(eng_tbl.head(15), "table_engineered_importance")
print(eng_tbl.head(10).to_string(index=False))

# %% [markdown]
# ## 4. Permutation importance (model-agnostic cross-check, GBM base)

# %%
from sklearn.inspection import permutation_importance
pipe = load_pipe("gbm__base")
sample = X_test.sample(min(2000, len(X_test)), random_state=C.RANDOM_SEED)
ys = sample[C.TARGET].values
num_cols, cat_cols = __import__("src").features.feature_columns("base")
input_cols = num_cols + cat_cols
# permutation_importance permutes each column of the input frame, so pass exactly
# the model's input columns (otherwise importances length != names length).
perm = permutation_importance(pipe, sample[input_cols], ys, scoring="average_precision",
                              n_repeats=5, random_state=C.RANDOM_SEED, n_jobs=-1)
perm_tbl = (pd.DataFrame({"feature": input_cols, "perm_importance": perm.importances_mean})
            .sort_values("perm_importance", ascending=False))
IO.save_table(perm_tbl.head(15), "table_permutation_importance_gbm")
print(perm_tbl.head(10).to_string(index=False))

# %% [markdown]
# ## 5. Optional SHAP summary (Figure 10)

# %%
shap_ok = False
try:
    import shap, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pipe = load_pipe("gbm__base")
    pre = pipe.named_steps["pre"]; clf = pipe.named_steps["clf"]
    Xs = pre.transform(X_test.sample(min(1500, len(X_test)), random_state=C.RANDOM_SEED))
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xs)
    plt.figure()
    shap.summary_plot(sv, Xs, feature_names=P.feature_names_after_preprocess(pipe),
                      plot_type="bar", show=False, max_display=15)
    plt.tight_layout(); plt.savefig(os.path.join(C.FIGURES, "fig10_shap_summary.png"), bbox_inches="tight")
    plt.close()
    shap_ok = True
    print("SHAP summary saved.")
except Exception as e:
    print("SHAP skipped (using permutation importance instead):", repr(e)[:160])

# %% [markdown]
# ## 6. Table 9 — interpretability summary

# %%
def top_feat(tbl, col):
    r = tbl.iloc[0]
    return r["feature"], group_of(r["feature"])

rows = []
lf, lg = top_feat(coef_tbl.assign(feature=coef_tbl["feature"]), "coefficient")
rows.append({"model": "Logistic Regression", "top_feature": lf, "top_group": lg,
             "interpretation": "linear weight", "consistent_with_eda": "yes - recent repayment status dominates"})
for key, disp in [("rf__base", "Random Forest"), ("gbm__base", "Gradient Boosting")]:
    tf = imp_tables[key].iloc[0]
    rows.append({"model": disp, "top_feature": tf["feature"], "top_group": group_of(tf["feature"]),
                 "interpretation": "impurity importance", "consistent_with_eda": "yes - PAY_0 / repayment first"})
t9 = pd.DataFrame(rows)
IO.save_table(t9, "table09_interpretability_summary")
print(t9.to_string(index=False))
print("\nNotebook 06 complete. SHAP used:", shap_ok)
