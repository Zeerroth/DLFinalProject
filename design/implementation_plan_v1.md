# Implementation Plan V1

## Purpose

This document translates the project idea in `project_plan_v2.md` into a notebook-level execution plan. It does not change the research premise. Its purpose is to define which notebooks or scripts are needed, what each one should contain, and what outputs each should produce for the final paper.

The implementation should be built incrementally so that each stage produces reusable tables, figures, or intermediate artifacts for the paper.

## Proposed Project Structure

```text
data/
  raw/
  processed/
notebooks/
  01_data_eda.ipynb
  02_baselines.ipynb
  03_core_models.ipynb
  04_cost_threshold_analysis.ipynb
  05_calibration_analysis.ipynb
  06_interpretability.ipynb
  07_tabnet_extension.ipynb
  08_final_results_summary.ipynb
src/
  data.py
  preprocessing.py
  metrics.py
  thresholding.py
  models.py
  plotting.py
results/
  tables/
  predictions/
  models/
figures/
```

The exact structure can be simplified if the class deliverable is mainly notebooks, but the conceptual separation should remain.

## Shared Outputs

Several notebooks should save shared artifacts so later notebooks do not duplicate work.

Important shared outputs:

- cleaned dataset or split indices,
- train, validation, and test split definitions,
- fitted model predictions,
- standard metric tables,
- threshold-tuning tables,
- calibration tables,
- final figures for the paper.

The test set should be used only for final reporting, not for repeated model or threshold decisions.

## Notebook 01: Data and EDA

Filename:

```text
notebooks/01_data_eda.ipynb
```

Purpose:

Introduce the dataset, inspect data quality, understand class balance, generate modeling hypotheses, identify useful feature-engineering ideas, and create descriptive figures for the paper.

Main contents:

1. Load the Default of Credit Card Clients dataset.
2. Clean column names.
3. Identify feature groups:
   - demographic variables,
   - credit limit,
   - repayment status variables,
   - bill amount variables,
   - payment amount variables,
   - target variable.
4. Check missing values, invalid values, unusual encodings, and duplicate rows.
5. Analyze class distribution.
6. Plot important feature distributions.
7. Compare default rates across selected feature groups.
8. Examine correlations among bill and payment variables.
9. Analyze default-rate trends across repayment delay levels.
10. Analyze default-rate trends across binned credit limits, bill amounts, and payment amounts.
11. Compare recent repayment behavior with older repayment behavior.
12. Evaluate whether payment-to-bill ratios and utilization-style ratios appear useful.
13. Look for nonlinear patterns that may explain why tree-based or neural models could help.
14. Identify redundant or highly correlated feature groups.
15. Create train, validation, and test split definitions.

Expected outputs:

- dataset summary table,
- class distribution table,
- EDA plots for the paper,
- hypothesis notes about which feature groups are likely most predictive,
- proposed engineered feature list,
- saved split indices or processed split files,
- short written observations that can become the dataset section of the paper.

## Notebook 01B: Feature Engineering Design

Filename:

```text
notebooks/01b_feature_engineering_design.ipynb
```

Purpose:

Create a small, interpretable engineered feature set based on the EDA findings. This notebook should be used only if the feature engineering logic becomes too large for `01_data_eda.ipynb`.

Main contents:

1. Define repayment history summary features.
2. Define bill amount summary features.
3. Define payment amount summary features.
4. Define utilization-style ratios.
5. Define payment-to-bill ratios.
6. Define behavioral flags such as recent delay, repeated delay, high utilization, and low recent payment.
7. Compare base features against base plus engineered features using simple validation checks.
8. Save the engineered dataset or feature transformation logic.

Expected outputs:

- engineered feature definition table,
- processed dataset with engineered features,
- short explanation of why each engineered feature group is included,
- comparison-ready feature sets:
  - base features only,
  - base plus engineered features.

## Notebook 02: Baselines

Filename:

```text
notebooks/02_baselines.ipynb
```

Purpose:

Establish simple reference models before training more complex models.

Models:

- majority-class baseline,
- Logistic Regression.

Main contents:

1. Load the prepared splits from Notebook 01.
2. Define preprocessing for Logistic Regression.
3. Train the majority baseline.
4. Train Logistic Regression with base features.
5. Train Logistic Regression with engineered features if available.
6. Evaluate standard metrics on validation and test sets.
7. Generate initial confusion matrices.
8. Save model predictions and metric tables.

Expected outputs:

- baseline metric table,
- Logistic Regression coefficient table,
- base-versus-engineered feature comparison for Logistic Regression,
- confusion matrix figures,
- saved predicted probabilities for later threshold and calibration analysis.

## Notebook 03: Core Models

Filename:

```text
notebooks/03_core_models.ipynb
```

Purpose:

Train and compare the main non-baseline model families.

Models:

- Random Forest,
- XGBoost or LightGBM,
- Multi-Layer Perceptron.

Main contents:

1. Load the same train, validation, and test splits.
2. Define model-specific preprocessing.
3. Train Random Forest with the selected feature set.
4. Train the selected boosted-tree model with the selected feature set.
5. Train MLP with the selected feature set.
6. Optionally compare base features against engineered features for the boosted-tree model.
7. Tune only a small number of important hyperparameters.
8. Evaluate standard metrics consistently across all models.
9. Save predicted probabilities for each model.

Expected outputs:

- core model metric table,
- base-versus-engineered feature comparison for the boosted-tree model if included,
- validation and test prediction files,
- ROC and PR curve figures,
- initial ranking by ROC-AUC and PR-AUC.

## Notebook 04: Cost and Threshold Analysis

Filename:

```text
notebooks/04_cost_threshold_analysis.ipynb
```

Purpose:

Evaluate whether model rankings change when predictions are converted into lending decisions under relative misclassification costs.

Main contents:

1. Load saved predicted probabilities from previous notebooks.
2. Define expected cost:

```text
Expected Cost = (False Negatives * C_FN + False Positives * C_FP) / N
```

3. Evaluate default threshold `0.5`.
4. Tune thresholds on the validation set for `C_FN:C_FP = 5:1`.
5. Apply selected thresholds to the test set.
6. Repeat cost analysis for `2:1`, `5:1`, and `10:1`.
7. Compare model ranking under ROC-AUC, PR-AUC, F1, and expected cost.

Expected outputs:

- threshold sweep table,
- selected threshold per model,
- expected cost table,
- cost sensitivity table,
- threshold-versus-cost plot,
- discussion notes for the cost-sensitive evaluation section.

## Notebook 05: Calibration Analysis

Filename:

```text
notebooks/05_calibration_analysis.ipynb
```

Purpose:

Evaluate whether model probabilities are reliable enough for risk-based decision support.

Main contents:

1. Load saved model probabilities.
2. Compute Brier score for each model.
3. Plot calibration curves.
4. Apply Platt scaling to selected models.
5. Apply isotonic calibration to selected models.
6. Compare uncalibrated and calibrated results.
7. Check whether calibration changes threshold-based cost results.

Expected outputs:

- Brier score table,
- calibration curve figures,
- calibrated probability files if needed,
- comparison of classification ranking versus calibration ranking.

## Notebook 06: Interpretability

Filename:

```text
notebooks/06_interpretability.ipynb
```

Purpose:

Explain whether the models rely on plausible credit-risk signals.

Main contents:

1. Analyze Logistic Regression coefficients.
2. Analyze Random Forest feature importance.
3. Analyze boosted-tree feature importance.
4. Run SHAP analysis for the best tree-based model if feasible.
5. Compare important features to credit-risk intuition.
6. Identify whether repayment history dominates demographic variables.

Expected outputs:

- coefficient table,
- feature importance table,
- feature importance plots,
- optional SHAP summary plot,
- interpretation notes for the paper.

## Notebook 07: TabNet Extension

Filename:

```text
notebooks/07_tabnet_extension.ipynb
```

Purpose:

Evaluate TabNet as an additional neural tabular model after the main pipeline is stable.

Main contents:

1. Load the same train, validation, and test splits.
2. Prepare TabNet-compatible inputs.
3. Train TabNet with a limited tuning budget.
4. Evaluate using the same metrics as the core models.
5. Save predictions.
6. Compare TabNet against Logistic Regression, Random Forest, boosted trees, and MLP.
7. Include TabNet in cost and calibration analysis if time allows.

Expected outputs:

- TabNet metric row,
- TabNet predicted probabilities,
- comparison table against core models,
- brief conclusion on whether TabNet added value.

## Notebook 08: Final Results Summary

Filename:

```text
notebooks/08_final_results_summary.ipynb
```

Purpose:

Collect final tables and figures into a paper-ready results package.

Main contents:

1. Load all result tables.
2. Create final model comparison table.
3. Create final cost-sensitive comparison table.
4. Create final calibration table.
5. Select final figures for the paper.
6. Summarize the key empirical findings.
7. Identify limitations and future work.

Expected outputs:

- final standard-metric table,
- final cost-sensitive table,
- final calibration table,
- final selected figures,
- concise results notes for the paper.

## Suggested Execution Order

1. `01_data_eda.ipynb`
2. `01b_feature_engineering_design.ipynb` if feature engineering is separated from EDA
3. `02_baselines.ipynb`
4. `03_core_models.ipynb`
5. `04_cost_threshold_analysis.ipynb`
6. `05_calibration_analysis.ipynb`
7. `06_interpretability.ipynb`
8. `07_tabnet_extension.ipynb`
9. `08_final_results_summary.ipynb`

TabNet should remain after the core analysis. If time runs short, the paper can still be strong without it.

## Paper Mapping

The notebooks map to paper sections as follows:

| Paper Section | Main Source Notebook |
|---|---|
| Dataset Description | `01_data_eda.ipynb` |
| Feature Engineering | `01_data_eda.ipynb`, `01b_feature_engineering_design.ipynb` |
| Methodology | `02_baselines.ipynb`, `03_core_models.ipynb` |
| Evaluation Design | `04_cost_threshold_analysis.ipynb`, `05_calibration_analysis.ipynb` |
| Results | `03_core_models.ipynb`, `04_cost_threshold_analysis.ipynb`, `08_final_results_summary.ipynb` |
| Calibration Analysis | `05_calibration_analysis.ipynb` |
| Interpretability Analysis | `06_interpretability.ipynb` |
| TabNet Extension | `07_tabnet_extension.ipynb` |
| Discussion and Limitations | `08_final_results_summary.ipynb` |

## Minimum Viable Project

If time becomes limited, the minimum viable version is:

1. Dataset and EDA.
2. Small interpretable engineered feature set.
3. Majority baseline.
4. Logistic Regression.
5. Random Forest.
6. XGBoost or LightGBM.
7. Standard metrics.
8. Cost-sensitive threshold tuning.
9. Basic calibration analysis.
10. Feature importance for the best tree-based model.

MLP, TabNet, isotonic calibration, and SHAP can be treated as extensions if needed.
