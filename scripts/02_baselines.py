# %% [markdown]
# # Notebook 02 — Baselines
#
# Majority-class baseline and Logistic Regression (base vs engineered features).
# Establishes the reference points for the "accuracy is not enough" argument and
# saves predictions/metrics for the downstream cost & calibration notebooks.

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
from src.metrics import confusion_counts

df = pd.read_parquet(C.PROCESSED_PARQUET)
splits = data.load_splits()
print("loaded:", df.shape, "| boosting backend:", __import__("src").models.boosting_backend_display())

# %% [markdown]
# ## 1. Train baselines

# %%
results = []
for name, fs in [("majority", "base"), ("logreg", "base"), ("logreg", "eng")]:
    results.append(E.run_model(name, fs, df, splits))

# %% [markdown]
# ## 2. Baseline metric table (test set, threshold 0.5)

# %%
def row(p):
    m = p["test_metrics"]
    return {"model": p["model_display"], "feature_set": p["feature_set_display"],
            "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
            "f1": m["f1"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"]}
tbl = pd.DataFrame([row(p) for p in results])
IO.save_table(tbl, "table_baselines")
print(tbl.to_string(index=False))

# %% [markdown]
# ## 3. Confusion matrices at threshold 0.5 (Argument 1)
# Note how the majority baseline reaches ~78% accuracy while catching **zero**
# defaulters — the central illustration that accuracy alone misleads.

# %%
_, _, y_test = IO.load_targets()
for key, fname, title in [("majority__base", "fig_cm_majority", "Majority baseline (acc≈78%, 0 defaults caught)"),
                          ("logreg__base", "fig_cm_logreg", "Logistic Regression @ 0.5")]:
    _, p_test = IO.load_predictions(key)
    yhat = (p_test >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_counts(y_test, yhat)
    PL.plot_confusion(np.array([[tn, fp], [fn, tp]]), title, fname)
    print(f"{key}: TN={tn} FP={fp} FN={fn} TP={tp}  (missed defaults FN={fn})")

print("\nNotebook 02 complete.")
