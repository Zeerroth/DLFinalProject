# %% [markdown]
# # Notebook 04 — Cost-Sensitive Threshold Analysis
#
# Converts predicted probabilities into lending decisions under the relative
# cost model (C_FN:C_FP).  Thresholds are tuned on **validation** and applied
# once to **test**.  Produces Table 6 (threshold selection), Table 7 (cost
# sensitivity) and Figures 6–7.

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
from src import config as C, io_utils as IO, thresholding as T, plotting as PL
from src.metrics import cost_ratio_to_weights, standard_metrics

_, y_val, y_test = IO.load_targets()

MODELS = {"logreg__base": "Logistic Regression", "rf__base": "Random Forest",
          "gbm__base": "Gradient Boosting", "mlp__base": "MLP",
          "gbm__eng": "Gradient Boosting (eng)"}
preds = {k: IO.load_predictions(k) for k in MODELS}   # (p_val, p_test)

# %% [markdown]
# ## 1. Table 6 — threshold selection at the primary ratio (5:1)
# Compare the default 0.5 threshold against the validation-optimised threshold.

# %%
c_fn, c_fp = cost_ratio_to_weights(C.PRIMARY_COST_RATIO)
rows = []
sweeps_val = {}
selected = {}
for key, disp in MODELS.items():
    p_val, p_test = preds[key]
    sweeps_val[disp] = T.sweep(y_val, p_val, c_fn, c_fp)
    t_opt = T.best_threshold_by_cost(y_val, p_val, c_fn, c_fp)
    selected[disp] = t_opt
    cost_05_test = T.evaluate_at_threshold(y_test, p_test, 0.5, c_fn, c_fp)
    cost_opt_val = T.evaluate_at_threshold(y_val, p_val, t_opt, c_fn, c_fp)
    cost_opt_test = T.evaluate_at_threshold(y_test, p_test, t_opt, c_fn, c_fp)
    rows.append({
        "model": disp, "default_threshold": 0.5,
        "test_cost@0.5": round(cost_05_test["expected_cost"], 4),
        "opt_threshold": t_opt,
        "val_cost@opt": round(cost_opt_val["expected_cost"], 4),
        "test_cost@opt": round(cost_opt_test["expected_cost"], 4),
        "test_recall@opt": round(cost_opt_test["recall"], 4),
        "test_fp@opt": cost_opt_test["fp"], "test_fn@opt": cost_opt_test["fn"],
        "cost_reduction_%": round(100 * (cost_05_test["expected_cost"] - cost_opt_test["expected_cost"])
                                  / cost_05_test["expected_cost"], 1),
    })
t6 = pd.DataFrame(rows)
IO.save_table(t6, "table06_threshold_selection")
print(t6.to_string(index=False))

PL.plot_threshold_cost(sweeps_val, selected)

# %% [markdown]
# ## 2. Table 7 — cost-ratio sensitivity (2:1, 5:1, 10:1)
# Select the threshold on validation for each ratio, then evaluate on test.

# %%
sens_rows = []
for key, disp in MODELS.items():
    p_val, p_test = preds[key]
    for ratio in C.COST_RATIOS:
        cfn, cfp = cost_ratio_to_weights(ratio)
        t_opt = T.best_threshold_by_cost(y_val, p_val, cfn, cfp)
        ev = T.evaluate_at_threshold(y_test, p_test, t_opt, cfn, cfp)
        sens_rows.append({"model": disp, "cost_ratio": ratio, "selected_threshold": t_opt,
                          "test_fp": ev["fp"], "test_fn": ev["fn"],
                          "test_recall": round(ev["recall"], 4),
                          "expected_cost": round(ev["expected_cost"], 4)})
t7 = pd.DataFrame(sens_rows)
IO.save_table(t7, "table07_cost_sensitivity")
print(t7.to_string(index=False))
PL.plot_cost_ratio_sensitivity(t7)

# %% [markdown]
# ## 3. Ranking under different lenses (PR-AUC vs expected cost @5:1)

# %%
rank_rows = []
for key, disp in MODELS.items():
    m = IO.load_metrics(key)["test_metrics"]
    cost = t6.loc[t6["model"] == disp, "test_cost@opt"].iloc[0]
    rank_rows.append({"model": disp, "test_pr_auc": m["pr_auc"],
                      "test_roc_auc": m["roc_auc"], "test_cost@opt(5:1)": cost})
rank = pd.DataFrame(rank_rows)
rank["rank_pr_auc"] = rank["test_pr_auc"].rank(ascending=False).astype(int)
rank["rank_cost"] = rank["test_cost@opt(5:1)"].rank(ascending=True).astype(int)
IO.save_table(rank, "table_rank_pr_vs_cost")
print(rank.to_string(index=False))
print("\nNotebook 04 complete.")
