# %% [markdown]
# # Notebook 05 — Calibration Analysis
#
# Evaluates probability reliability separately from classification.  Brier
# score + calibration curves for the core models, and Platt / isotonic
# recalibration fit on validation and applied to test.  (Both recalibration
# maps are monotone, so ROC-AUC / PR-AUC are unchanged — only probability
# reliability moves.)  Produces Table 8 and Figure 8.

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
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from src import config as C, io_utils as IO, plotting as PL

_, y_val, y_test = IO.load_targets()
MODELS = {"logreg__base": "Logistic Regression", "rf__base": "Random Forest",
          "gbm__base": "Gradient Boosting", "mlp__base": "MLP"}


def platt(p_val, y_val, p_test):
    lr = LogisticRegression()
    lr.fit(p_val.reshape(-1, 1), y_val)
    return lr.predict_proba(p_test.reshape(-1, 1))[:, 1]


def isotonic(p_val, y_val, p_test):
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(p_val, y_val)
    return ir.predict(p_test)

# %% [markdown]
# ## 1. Table 8 — Brier score: uncalibrated vs Platt vs isotonic (test set)

# %%
rows = []
uncal_curves = {}
for key, disp in MODELS.items():
    p_val, p_test = IO.load_predictions(key)
    uncal_curves[disp] = (y_test, p_test)
    b_uncal = brier_score_loss(y_test, p_test)
    b_platt = brier_score_loss(y_test, platt(p_val, y_val, p_test))
    b_iso = brier_score_loss(y_test, isotonic(p_val, y_val, p_test))
    m = IO.load_metrics(key)["test_metrics"]
    rows.append({"model": disp, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                 "brier_uncalibrated": round(b_uncal, 4),
                 "brier_platt": round(b_platt, 4),
                 "brier_isotonic": round(b_iso, 4),
                 "best_brier": round(min(b_uncal, b_platt, b_iso), 4)})
t8 = pd.DataFrame(rows).sort_values("best_brier")
IO.save_table(t8, "table08_calibration")
print(t8.to_string(index=False))

# %% [markdown]
# ## 2. Figure 8 — calibration curves (uncalibrated, test)

# %%
PL.plot_calibration(uncal_curves)

# %% [markdown]
# ## 3. Figure 8b — Gradient Boosting before/after recalibration

# %%
p_val, p_test = IO.load_predictions("gbm__base")
PL.plot_calibration({
    "GBM uncalibrated": (y_test, p_test),
    "GBM + Platt": (y_test, platt(p_val, y_val, p_test)),
    "GBM + isotonic": (y_test, isotonic(p_val, y_val, p_test)),
}, name="fig08b_calibration_gbm")

# %% [markdown]
# ## 4. Is the best classifier the best probability estimator?

# %%
rank = t8.copy()
rank["rank_pr_auc"] = rank["pr_auc"].rank(ascending=False).astype(int)
rank["rank_brier"] = rank["best_brier"].rank(ascending=True).astype(int)
IO.save_table(rank[["model", "pr_auc", "best_brier", "rank_pr_auc", "rank_brier"]],
              "table_rank_pr_vs_brier")
print(rank[["model", "pr_auc", "best_brier", "rank_pr_auc", "rank_brier"]].to_string(index=False))
print("\nNotebook 05 complete.")
