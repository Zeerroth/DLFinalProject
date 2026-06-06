# %% [markdown]
# # Notebook 07 — TabNet Extension
#
# Trains TabNet (a specialised attentive neural model for tabular data) on the
# base feature set, using the same splits and metric protocol as the core
# models.  Treated as an extension: if torch/TabNet are unavailable or training
# fails, the notebook records that and skips gracefully.  Produces Table 10.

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
import numpy as np, pandas as pd, time
from src import config as C, data, preprocessing as P, io_utils as IO
from src.metrics import standard_metrics

df = pd.read_parquet(C.PROCESSED_PARQUET)
splits = data.load_splits()
FEATURE_SET = "base"

# %% [markdown]
# ## 1. Prepare TabNet-compatible dense matrices (scaled, one-hot)

# %%
tabnet_ok = False
note = ""
try:
    import torch
    from pytorch_tabnet.tab_model import TabNetClassifier
    torch.manual_seed(C.RANDOM_SEED)

    pre = P.build_preprocessor(FEATURE_SET, scale=True)
    Xtr = pre.fit_transform(df.iloc[splits["train"]]).astype("float32")
    Xva = pre.transform(df.iloc[splits["val"]]).astype("float32")
    Xte = pre.transform(df.iloc[splits["test"]]).astype("float32")
    ytr = df.iloc[splits["train"]][C.TARGET].values.astype(int)
    yva = df.iloc[splits["val"]][C.TARGET].values.astype(int)
    yte = df.iloc[splits["test"]][C.TARGET].values.astype(int)
    print("TabNet input dims:", Xtr.shape, "| device:", "cpu")

    # Train TabNet (limited budget, early stopping on validation AUC)
    t0 = time.time()
    clf = TabNetClassifier(seed=C.RANDOM_SEED, verbose=0,
                           n_d=16, n_a=16, n_steps=4, gamma=1.5,
                           optimizer_params=dict(lr=2e-2))
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric=["auc"],
            max_epochs=120, patience=20, batch_size=2048, virtual_batch_size=256,
            weights=1)   # weights=1 -> class-balanced sampling
    fit_seconds = round(time.time() - t0, 1)

    p_val = clf.predict_proba(Xva)[:, 1]
    p_test = clf.predict_proba(Xte)[:, 1]
    key = C.model_key("tabnet", FEATURE_SET)
    IO.save_predictions(key, p_val, p_test)
    val_m = standard_metrics(yva, p_val, 0.5)
    test_m = standard_metrics(yte, p_test, 0.5)
    IO.save_metrics(key, {"key": key, "model": "tabnet", "model_display": "TabNet",
                          "feature_set": FEATURE_SET, "feature_set_display": "Base",
                          "backend": "pytorch-tabnet", "best_params": {"n_d": 16, "n_steps": 4},
                          "fit_seconds": fit_seconds, "val_metrics": val_m, "test_metrics": test_m})
    tabnet_ok = True
    print(f"TabNet trained in {fit_seconds}s | test PR-AUC={test_m['pr_auc']:.4f} "
          f"ROC-AUC={test_m['roc_auc']:.4f} recall@.5={test_m['recall']:.3f}")
except Exception as e:
    note = repr(e)[:300]
    print("TabNet extension skipped:", note)

# %% [markdown]
# ## 3. Table 10 — extension comparison vs core models

# %%
compare_keys = ["logreg__base", "rf__base", "gbm__base", "mlp__base"]
if tabnet_ok:
    compare_keys.append("tabnet__base")
rows = []
for k in compare_keys:
    p = IO.load_metrics(k); m = p["test_metrics"]
    rows.append({"model": p["model_display"], "feature_set": p["feature_set_display"],
                 "accuracy": m["accuracy"], "recall": m["recall"], "f1": m["f1"],
                 "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"]})
t10 = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
IO.save_table(t10, "table10_extension_results")
print(t10.to_string(index=False))

with open(os.path.join(C.METRICS_DIR, "tabnet_status.txt"), "w") as fh:
    fh.write(f"tabnet_ok={tabnet_ok}\nnote={note}\n")
print("\nNotebook 07 complete. TabNet trained:", tabnet_ok)
