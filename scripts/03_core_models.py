# %% [markdown]
# # Notebook 03 — Core Models
#
# Random Forest, Gradient Boosting (XGBoost) and MLP, each on base and
# engineered feature sets.  Produces the standard model-comparison table
# (Table 5), the base-vs-engineered table (Table 4) and the ROC/PR figures.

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
from src import config as C, data, experiment as E, io_utils as IO, plotting as PL

df = pd.read_parquet(C.PROCESSED_PARQUET)
splits = data.load_splits()

# %% [markdown]
# ## 1. Train core models (base + engineered)

# %%
results = []
for name in ["rf", "gbm", "mlp"]:
    for fs in ["base", "eng"]:
        results.append(E.run_model(name, fs, df, splits))

# %% [markdown]
# ## 2. Table 5 — standard model comparison (base features, test set)

# %%
def metric_row(key):
    p = IO.load_metrics(key); m = p["test_metrics"]
    return {"model": p["model_display"], "feature_set": p["feature_set_display"],
            "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "brier": m["brier"]}

base_keys = ["majority__base", "logreg__base", "rf__base", "gbm__base", "mlp__base"]
t5 = pd.DataFrame([metric_row(k) for k in base_keys]).sort_values("pr_auc", ascending=False)
IO.save_table(t5, "table05_standard_comparison")
print(t5.to_string(index=False))

# %% [markdown]
# ## 3. Table 4 — base vs engineered feature comparison

# %%
pairs = []
for name in ["logreg", "rf", "gbm", "mlp"]:
    for fs in ["base", "eng"]:
        pairs.append(metric_row(C.model_key(name, fs)))
t4 = pd.DataFrame(pairs)
IO.save_table(t4, "table04_base_vs_engineered")
# delta in PR-AUC (eng - base) per model
delta = (t4.pivot_table(index="model", columns="feature_set", values="pr_auc"))
delta["pr_auc_gain"] = delta["Base+Engineered"] - delta["Base"]
IO.save_table(delta.reset_index(), "table04b_engineered_gain")
print(t4.to_string(index=False))
print("\nPR-AUC gain from engineered features:")
print(delta[["pr_auc_gain"]].round(4).to_string())

# %% [markdown]
# ## 4. ROC and PR curves (Figures 4–5, base feature set, test)

# %%
_, _, y_test = IO.load_targets()
labels = {"logreg__base": "Logistic Regression", "rf__base": "Random Forest",
          "gbm__base": "Gradient Boosting", "mlp__base": "MLP",
          "majority__base": "Majority"}
curves = {}
for key, lab in labels.items():
    _, p_test = IO.load_predictions(key)
    curves[lab] = (y_test, p_test)
PL.plot_roc(curves)
PL.plot_pr({k: v for k, v in curves.items() if k != "Majority"}, baseline=float(y_test.mean()))
print("saved ROC + PR figures")
print("\nNotebook 03 complete.")
