# Experimental Design Plan

## Purpose

This document defines the concrete experimental comparisons for the project. It sits between the research plan and the implementation plan:

- `project_plan_v2.md` defines the project idea and methodology.
- `paper_argument_plan.md` defines the claims the paper should support.
- `implementation_plan_v1.md` defines the notebook workflow.
- This document defines the exact experimental comparisons and decision rules.

## Core Experimental Principle

Every model should be evaluated under the same data split, target definition, feature set definitions, and metric protocol. The project should avoid changing multiple conditions at once unless the comparison is explicitly designed to test that change.

The main controlled dimensions are:

1. model family,
2. feature set,
3. classification threshold,
4. cost ratio,
5. calibration method.

## Data Split Design

The project will use a three-way split:

```text
training set   -> model fitting
validation set -> hyperparameter selection, threshold tuning, calibration fitting
test set       -> final reporting only
```

The split should be stratified by the default target so that each split preserves the default/non-default class balance.

Recommended split:

```text
train:      60%
validation: 20%
test:       20%
```

Alternative acceptable split:

```text
train:      70%
validation: 15%
test:       15%
```

The paper should report the final split percentages and class distribution in each split.

## Feature Set Definitions

The project will compare two feature sets.

### Feature Set A: Base Features

The base feature set includes the original usable dataset columns after cleaning and excluding identifiers.

Expected base feature groups:

- credit limit,
- sex,
- education,
- marital status,
- age,
- repayment status variables,
- bill amount variables,
- payment amount variables.

The ID column should not be used as a predictive feature.

### Feature Set B: Base Plus Engineered Features

The engineered feature set includes all base features plus a small set of interpretable derived features.

Planned engineered features:

- maximum repayment delay,
- average repayment status,
- count of delayed months,
- recent repayment status,
- repayment status trend,
- average bill amount,
- recent bill amount,
- bill amount trend,
- average payment amount,
- recent payment amount,
- payment amount trend,
- average bill-to-credit-limit ratio,
- recent bill-to-credit-limit ratio,
- average payment-to-bill ratio,
- recent payment-to-bill ratio,
- any recent delay flag,
- repeated delay flag,
- high utilization flag,
- low recent payment flag.

The exact final list can be adjusted after EDA, but the feature groups should remain interpretable and limited.

## Feature Engineering Decision Rule

Feature engineering should be evaluated as a planned experimental condition, not silently mixed into all models.

The paper should report:

1. model performance with base features,
2. model performance with base plus engineered features,
3. whether engineered features improve performance, calibration, or interpretability.

Minimum required comparison:

- Logistic Regression with base features versus engineered features.
- Boosted-tree model with base features versus engineered features.

Optional comparison:

- Random Forest, MLP, and TabNet with both feature sets.

This keeps the feature-engineering experiment manageable while still meaningful.

## Model Set

### Required Models

| Model | Role |
|---|---|
| Majority-class baseline | Sanity-check baseline for class imbalance |
| Logistic Regression | Interpretable linear baseline |
| Random Forest | Classical nonlinear ML model |
| XGBoost or LightGBM | Main high-performing tabular model |
| MLP | Standard neural network baseline |

### Extension Model

| Model | Role |
|---|---|
| TabNet | Specialized neural tabular model tested after the core pipeline |

## Model Training Conditions

Each model should be trained under a limited, class-paper-appropriate tuning budget.

### Majority Baseline

- Predict the majority class for all observations.
- Does not require probability calibration beyond reporting the class prior if needed.

### Logistic Regression

- Use scaled numerical features.
- Use class weighting if needed.
- Tune regularization strength lightly.
- Report coefficients for interpretability.

### Random Forest

- Use unscaled features unless preprocessing requires otherwise.
- Tune a small set of parameters:
  - number of trees,
  - maximum depth,
  - minimum samples per leaf,
  - class weight.

### XGBoost or LightGBM

- Use one boosted-tree library as the main boosting model.
- Tune a small set of parameters:
  - number of estimators,
  - learning rate,
  - maximum depth or number of leaves,
  - subsampling if used,
  - class imbalance parameter if used.

### MLP

- Use scaled numerical features.
- Use a simple architecture.
- Tune only a small number of settings:
  - hidden layer size,
  - learning rate,
  - regularization or dropout,
  - early stopping.

### TabNet

- Train only after the core models and evaluation pipeline are stable.
- Use a limited tuning budget.
- Compare against boosted trees and MLP.
- Treat the result as an extension, not a project dependency.

## Hyperparameter Tuning Policy

Hyperparameter tuning should be intentionally limited. The goal is a fair class-paper comparison, not a leaderboard-style optimization project.

Acceptable tuning methods:

- small grid search,
- small random search,
- manually selected values justified by validation performance.

Rules:

1. Tune using validation data only.
2. Do not tune on the test set.
3. Use the same evaluation target when comparing models.
4. Report that the tuning budget was limited.
5. Prefer simple, reproducible settings over extensive search.

## Standard Metric Evaluation

Each model should report:

- accuracy,
- precision,
- recall,
- F1-score,
- ROC-AUC,
- PR-AUC,
- confusion matrix.

Primary ranking metrics:

1. PR-AUC, because the positive class is default and class imbalance matters.
2. ROC-AUC, because it measures ranking quality across thresholds.
3. Recall and F1, because missed defaults are practically important.

Accuracy should be reported but not treated as the main success metric.

## Threshold Evaluation

Each model that produces predicted probabilities should be evaluated at:

1. default threshold `0.5`,
2. validation-optimized cost-sensitive threshold.

Thresholds should be selected on the validation set and applied once to the test set.

Recommended threshold grid:

```text
0.01, 0.02, ..., 0.99
```

Primary threshold objective:

```text
minimize expected cost under C_FN:C_FP = 5:1
```

Secondary threshold reporting:

- threshold selected under `2:1`,
- threshold selected under `5:1`,
- threshold selected under `10:1`.

## Cost-Sensitive Evaluation

The cost matrix is:

| Actual / Predicted | Predict Non-Default | Predict Default |
|---|---:|---:|
| Actual Non-Default | 0 | `C_FP` |
| Actual Default | `C_FN` | 0 |

Primary cost ratio:

```text
C_FN:C_FP = 5:1
```

Sensitivity cost ratios:

```text
2:1, 5:1, 10:1
```

Expected cost:

```text
Expected Cost = (False Negatives * C_FN + False Positives * C_FP) / N
```

The paper should compare:

1. expected cost at threshold `0.5`,
2. expected cost at optimized threshold,
3. expected cost across different cost ratios.

## Calibration Evaluation

Calibration should be evaluated separately from classification performance.

Required:

- Brier score,
- calibration curve.

Calibration methods:

- uncalibrated probabilities,
- Platt scaling,
- isotonic calibration.

Minimum calibration comparison:

- Logistic Regression,
- boosted-tree model,
- MLP if time allows.

Optional:

- Random Forest,
- TabNet.

Calibration should be fit on validation data or through an appropriate calibration split. The test set should remain final reporting only.

## Interpretability Evaluation

Interpretability should connect model behavior back to EDA and credit-risk intuition.

Required:

- Logistic Regression coefficients,
- boosted-tree feature importance.

Recommended:

- Random Forest feature importance,
- engineered feature importance,
- comparison between base and engineered feature importance.

Optional:

- SHAP summary for the best tree-based model.

Interpretability questions:

1. Do repayment variables dominate?
2. Do engineered risk features appear useful?
3. Do demographic variables play a large or small role?
4. Are model explanations consistent with EDA findings?

## Main Comparison Matrix

The core matrix should be:

| Model | Base Features | Engineered Features | Standard Metrics | Cost Threshold | Calibration | Interpretability |
|---|---:|---:|---:|---:|---:|---:|
| Majority baseline | Required | Not needed | Required | Not needed | Not needed | Not needed |
| Logistic Regression | Required | Required | Required | Required | Required | Required |
| Random Forest | Required | Optional | Required | Required | Optional | Recommended |
| XGBoost/LightGBM | Required | Required | Required | Required | Required | Required |
| MLP | Required | Optional | Required | Required | Recommended | Limited |
| TabNet | Extension | Optional | Extension | Extension | Optional | Optional |

## Planned Result Tables

### Table 1: Dataset and Split Summary

Columns:

- split,
- number of observations,
- number of defaults,
- default rate,
- number of non-defaults,
- non-default rate.

### Table 2: Feature Group Summary

Columns:

- feature group,
- example variables,
- role in project,
- expected credit-risk relevance.

### Table 3: Engineered Feature Definitions

Columns:

- engineered feature,
- formula or description,
- source variables,
- intuition.

### Table 4: Base Versus Engineered Feature Performance

Columns:

- model,
- feature set,
- accuracy,
- precision,
- recall,
- F1,
- ROC-AUC,
- PR-AUC.

Minimum rows:

- Logistic Regression with base features,
- Logistic Regression with engineered features,
- boosted-tree model with base features,
- boosted-tree model with engineered features.

### Table 5: Standard Model Comparison

Columns:

- model,
- feature set used,
- accuracy,
- precision,
- recall,
- F1,
- ROC-AUC,
- PR-AUC.

### Table 6: Threshold Selection

Columns:

- model,
- default threshold,
- optimized threshold,
- validation expected cost at optimized threshold,
- test expected cost at optimized threshold.

### Table 7: Cost Sensitivity

Columns:

- model,
- cost ratio,
- selected threshold,
- false positives,
- false negatives,
- expected cost.

### Table 8: Calibration

Columns:

- model,
- calibration method,
- Brier score,
- ROC-AUC if unchanged or restated,
- PR-AUC if unchanged or restated.

### Table 9: Interpretability Summary

Columns:

- model,
- top feature,
- top feature group,
- interpretation,
- consistency with EDA.

### Table 10: Extension Results

Columns:

- model,
- feature set,
- standard metrics,
- expected cost,
- Brier score if available,
- notes.

This table is mainly for TabNet and other optional extensions.

## Planned Figures

### Figure 1: Class Distribution

Shows default versus non-default counts and supports the argument that accuracy alone can be misleading.

### Figure 2: Default Rate by Repayment Status

Shows whether repayment delay is strongly associated with default.

### Figure 3: Default Rate by Engineered Risk Group

Examples:

- repeated delay flag,
- high utilization flag,
- low recent payment flag.

### Figure 4: ROC Curves

Compares ranking performance across models.

### Figure 5: PR Curves

Compares performance under class imbalance.

### Figure 6: Threshold Versus Expected Cost

Shows why threshold `0.5` is not necessarily optimal.

### Figure 7: Cost Ratio Sensitivity

Shows whether model ranking changes as false negatives become more costly.

### Figure 8: Calibration Curves

Shows probability reliability for selected models.

### Figure 9: Feature Importance

Shows whether important features align with repayment and payment behavior.

### Figure 10: Optional SHAP Summary

Used only if SHAP is feasible and adds explanatory value.

## Decision Rules for Final Paper Claims

### Claim: Accuracy is insufficient

Supported if:

- majority baseline or simple models achieve deceptively high accuracy,
- default recall or PR-AUC reveals weaker performance than accuracy suggests.

### Claim: Engineered features help

Supported if:

- engineered features improve PR-AUC, recall, expected cost, or interpretability for at least one important model.

If not supported:

- report that engineered features were tested but the raw dataset already captured much of the signal.

### Claim: Boosted trees are strongest

Supported if:

- the boosted-tree model ranks best or near-best across PR-AUC, ROC-AUC, expected cost, and calibration.

If not supported:

- discuss which model performed better and under which lens.

### Claim: Threshold optimization matters

Supported if:

- optimized thresholds differ from `0.5`,
- expected cost improves meaningfully after threshold tuning.

### Claim: Calibration matters

Supported if:

- models with strong classification performance differ in Brier score or calibration curves,
- calibration improves probability reliability.

### Claim: TabNet adds value

Supported if:

- TabNet beats or matches boosted trees under important metrics.

If not supported:

- frame TabNet as an informative negative or mixed result.

## Minimum Viable Experiment Set

If time becomes limited, the project should complete at least:

1. dataset split summary,
2. EDA focused on repayment behavior and class imbalance,
3. engineered feature definitions,
4. Logistic Regression base versus engineered comparison,
5. boosted-tree base versus engineered comparison,
6. standard comparison across baseline, Logistic Regression, Random Forest, boosted trees,
7. cost-sensitive threshold optimization,
8. Brier score and calibration curves for Logistic Regression and boosted trees,
9. feature importance for Logistic Regression and boosted trees.

MLP, TabNet, SHAP, and full cost-ratio figures can be completed after the minimum experiment set is stable.
