# %% [markdown]
# # Notebook 08 — Final Results Summary
#
# Aggregates every model's metrics into the final comparison table, builds the
# cross-lens ranking table (Argument 4), and writes machine-readable findings +
# a results-summary markdown that the paper draws on.

# %%
import os, sys, json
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
from src import config as C, io_utils as IO, models as M

# %% [markdown]
# ## 1. Full standard-metric table (all models / feature sets, test set)

# %%
rows = []
for key in IO.all_metric_keys():
    p = IO.load_metrics(key)
    if "test_metrics" not in p:        # skip non-model json (e.g. findings.json)
        continue
    m = p["test_metrics"]
    rows.append({"model": p["model_display"], "feature_set": p["feature_set_display"],
                 "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
                 "f1": m["f1"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"],
                 "fit_seconds": p.get("fit_seconds")})
full = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
IO.save_table(full, "table_final_all_models")
print(full.to_string(index=False))

# %% [markdown]
# ## 2. Cross-lens comparison (base analysis models)

# %%
t6 = pd.read_csv(os.path.join(C.TABLES, "table06_threshold_selection.csv"))
t8 = pd.read_csv(os.path.join(C.TABLES, "table08_calibration.csv"))
analysis = ["Logistic Regression", "Random Forest", "Gradient Boosting", "MLP"]
xlens = []
for disp in analysis:
    base_key = {"Logistic Regression": "logreg__base", "Random Forest": "rf__base",
                "Gradient Boosting": "gbm__base", "MLP": "mlp__base"}[disp]
    m = IO.load_metrics(base_key)["test_metrics"]
    c = t6[t6["model"] == disp].iloc[0]
    b = t8[t8["model"] == disp].iloc[0]
    xlens.append({"model": disp, "accuracy@0.5": round(m["accuracy"], 4),
                  "test_pr_auc": round(m["pr_auc"], 4),
                  "test_roc_auc": round(m["roc_auc"], 4),
                  "cost@opt(5:1)": round(c["test_cost@opt"], 4),
                  "brier_uncal": round(b["brier_uncalibrated"], 4),
                  "brier_best": round(b["best_brier"], 4)})
xl = pd.DataFrame(xlens)
# rank within each lens (1 = best)
xl["rank_accuracy"] = xl["accuracy@0.5"].rank(ascending=False).astype(int)
xl["rank_pr_auc"] = xl["test_pr_auc"].rank(ascending=False).astype(int)
xl["rank_cost"] = xl["cost@opt(5:1)"].rank(ascending=True).astype(int)
xl["rank_brier_uncal"] = xl["brier_uncal"].rank(ascending=True).astype(int)
xl["rank_brier_best"] = xl["brier_best"].rank(ascending=True).astype(int)
IO.save_table(xl, "table_cross_lens_ranking")
print(xl.to_string(index=False))
# which model wins each lens
lens_winners = {
    "accuracy": xl.sort_values("accuracy@0.5", ascending=False).iloc[0]["model"],
    "pr_auc": xl.sort_values("test_pr_auc", ascending=False).iloc[0]["model"],
    "expected_cost_5to1": xl.sort_values("cost@opt(5:1)").iloc[0]["model"],
    "brier_uncalibrated": xl.sort_values("brier_uncal").iloc[0]["model"],
    "brier_calibrated": xl.sort_values("brier_best").iloc[0]["model"],
}
print("\nlens winners:", lens_winners)

# %% [markdown]
# ## 3. Derive the headline findings

# %%
def best(df, col, ascending):
    r = df.sort_values(col, ascending=ascending).iloc[0]
    return r["model"], r[col]

best_pr_model, best_pr = best(full[full.model != "Majority baseline"], "pr_auc", False)
best_cost_model, best_cost = best(t6, "test_cost@opt", True)
best_brier_model, best_brier = best(t8, "best_brier", True)
max_thr_reduction = t6.sort_values("cost_reduction_%", ascending=False).iloc[0]

# engineered gain (PR-AUC eng - base) per model
gain = pd.read_csv(os.path.join(C.TABLES, "table04b_engineered_gain.csv"))

findings = {
    "boosting_backend": M.boosting_backend_display(),
    "best_pr_auc": {"model": best_pr_model, "pr_auc": float(round(best_pr, 4))},
    "best_roc_auc": dict(zip(["model", "roc_auc"], best(full[full.model != "Majority baseline"], "roc_auc", False))),
    "lowest_cost_5to1": {"model": best_cost_model, "test_expected_cost": float(round(best_cost, 4))},
    "best_calibration": {"model": best_brier_model, "best_brier": float(round(best_brier, 4))},
    "largest_threshold_cost_reduction": {
        "model": max_thr_reduction["model"],
        "reduction_pct": float(max_thr_reduction["cost_reduction_%"]),
        "opt_threshold": float(max_thr_reduction["opt_threshold"])},
    "engineered_pr_auc_gain": {r["model"]: float(round(r["pr_auc_gain"], 4)) for _, r in gain.iterrows()},
    "lens_winners": lens_winners,
    "ranking_changes_across_lenses": bool(
        len(set(lens_winners.values())) > 1),
}
with open(os.path.join(C.METRICS_DIR, "findings.json"), "w") as fh:
    json.dump(findings, fh, indent=2)
print(json.dumps(findings, indent=2))

# %% [markdown]
# ## 4. Results-summary markdown (feeds the Discussion section)

# %%
lines = ["# Results Summary (auto-generated)\n",
         f"- Boosting backend: **{findings['boosting_backend']}**",
         f"- Best PR-AUC: **{best_pr_model}** ({best_pr:.4f})",
         f"- Best ROC-AUC: **{findings['best_roc_auc']['model']}** ({findings['best_roc_auc']['roc_auc']:.4f})",
         f"- Lowest expected cost @5:1 (optimised threshold): **{best_cost_model}** ({best_cost:.4f})",
         f"- Best calibration (Brier): **{best_brier_model}** ({best_brier:.4f})",
         f"- Largest threshold-tuning benefit: **{max_thr_reduction['model']}** "
         f"({max_thr_reduction['cost_reduction_%']:.1f}% cost reduction, opt threshold "
         f"{max_thr_reduction['opt_threshold']:.2f})",
         f"- Ranking changes across evaluation lenses: **{findings['ranking_changes_across_lenses']}**",
         "\n## Lens winners (base analysis models)",
         f"- Accuracy: **{lens_winners['accuracy']}**",
         f"- PR-AUC: **{lens_winners['pr_auc']}**",
         f"- Expected cost @5:1: **{lens_winners['expected_cost_5to1']}**",
         f"- Brier (uncalibrated): **{lens_winners['brier_uncalibrated']}**",
         f"- Brier (recalibrated): **{lens_winners['brier_calibrated']}**",
         "\n## Engineered-feature PR-AUC gain (eng - base)"]
for mdl, g in findings["engineered_pr_auc_gain"].items():
    lines.append(f"- {mdl}: {g:+.4f}")
with open(os.path.join(C.RESULTS, "results_summary.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nNotebook 08 complete.")
