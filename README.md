# Beyond Accuracy: Practical Evaluation of ML Models for Loan Default Prediction

A class deep-learning project that compares six model families for credit-card
default prediction on the UCI *Default of Credit Card Clients* dataset, and
evaluates them through **four practical lenses** rather than accuracy alone:

1. standard predictive performance (PR-AUC / ROC-AUC / recall / F1),
2. cost-sensitive thresholding (expected cost at C_FN:C_FP = 2:1, 5:1, 10:1),
3. probability calibration (Brier, calibration curves, Platt / isotonic),
4. interpretability (coefficients, tree & permutation importance, SHAP).

**Headline finding:** the "best" model depends on the lens. A naïve *accuracy*
ranking picks the MLP (81.3% accuracy, but only 38% recall); on the
decision-relevant lenses (PR-AUC 0.560, expected cost @5:1, recalibrated Brier)
**gradient-boosted trees (XGBoost)** win, while the MLP has the best
*uncalibrated* probabilities and Logistic Regression is the most interpretable.
TabNet does not beat the boosted trees.

## Project layout

```
data/raw/            UCI .xls (downloaded) + extracted file
data/processed/      cleaned + engineered parquet, splits.json
src/                 reusable library
  config.py          paths, constants, feature groups, cost model
  data.py            load / clean / stratified split
  features.py        22 leakage-free engineered features
  preprocessing.py   leakage-safe sklearn pipelines (scale vs tree)
  metrics.py         standard metrics + relative-cost model
  thresholding.py    validation-tuned cost-optimal thresholds
  models.py          model registry + XGBoost/LightGBM/HGB resolver
  experiment.py      run_model(): fit -> predict -> persist
  plotting.py        all figures
  io_utils.py        tables (csv+md), metrics (json), predictions (npz)
scripts/             pipeline as jupytext percent-format .py (01..08)
notebooks/           executed .ipynb generated from scripts
results/
  tables/            Tables 1-10 + EDA/ranking tables (.csv + .md)
  predictions/       per-model val/test probabilities (.npz)
  models/            fitted pipelines (.joblib)
  metrics/           per-model metrics + findings.json
  results_summary.md auto-generated headline findings
figures/             Figures 1-10 (.png)
paper/               paper.md (assembled), _facts.md (ground truth)
```

## Reproduce

Requires the Anaconda Python at `C:\ProgramData\Anaconda3\python.exe`
(see `requirements.txt`; **keep `numpy==1.26.4`** — newer numpy breaks pandas 1.5.3).

```powershell
# one-shot: run the whole pipeline as scripts
& C:\ProgramData\Anaconda3\python.exe run_all.py

# or run notebooks 01..08 in order, or execute them headless:
& C:\ProgramData\Anaconda3\python.exe -m nbconvert --to notebook --execute --inplace notebooks\*.ipynb
```

The pipeline is deterministic (seed 42); re-running reproduces every table and
figure. The dataset is downloaded automatically on first run (UCI id 350).

## Pipeline (notebooks 01–08)

| # | Notebook | Produces |
|---|----------|----------|
| 01 | data & EDA | processed data, splits, Tables 1–3, Figs 1–3 |
| 02 | baselines | Majority + Logistic Regression, confusion matrices |
| 03 | core models | Random Forest, XGBoost, MLP (base + engineered), Tables 4–5, ROC/PR |
| 04 | cost & threshold | Tables 6–7, threshold-cost & cost-ratio figures |
| 05 | calibration | Table 8, calibration curves + recalibration |
| 06 | interpretability | Table 9, importance / coefficient / SHAP figures |
| 07 | TabNet extension | Table 10 |
| 08 | final summary | aggregate tables, `findings.json`, `results_summary.md` |

## The paper

`paper/paper.md` is the full write-up (Introduction → Conclusion), grounded in
the real numbers in `paper/_facts.md`. Every figure/table it cites is generated
by the pipeline above. Portable renders: **`paper/paper.pdf`** (submission copy)
and `paper/paper.html` (images inlined). To rebuild them:

```powershell
& C:\ProgramData\Anaconda3\python.exe paper\_to_html.py
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --headless=new --disable-gpu `
    --no-pdf-header-footer --print-to-pdf="paper\paper.pdf" "paper\paper.html"
```
