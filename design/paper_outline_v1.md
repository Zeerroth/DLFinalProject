# Paper Outline V1

## Purpose

This document outlines the final class paper. It maps each paper section to its argument, required evidence, and likely tables or figures.

The paper should read as a practical evaluation study, not as a simple model leaderboard.

## Working Title

**Beyond Accuracy: Practical Evaluation of Machine Learning Models for Loan Default Prediction**

## Central Paper Argument

Loan default prediction should not be evaluated only by accuracy or a single classification metric. A practically useful model must be assessed across multiple dimensions: predictive performance, cost-sensitive threshold behavior, probability calibration, and interpretability. This project tests whether model conclusions change when these practical criteria are considered.

## 1. Introduction

### Purpose

Introduce loan default prediction as a classification problem with practical decision-making consequences.

### Main Points

- Loan default prediction is important for credit-risk decision support.
- In this setting, false negatives and false positives have different practical consequences.
- Accuracy alone can be misleading when classes are imbalanced and error costs differ.
- Predicted probabilities and thresholds matter because lending decisions are often based on risk estimates.
- The paper compares several model families under standard and practical evaluation criteria.

### End-of-Section Research Question

**Which model family provides the most useful loan default prediction on structured credit-risk data when evaluated under predictive performance, relative error cost, probability calibration, and interpretability?**

### Tables/Figures

None required.

## 2. Background and Motivation

### Purpose

Explain why loan default prediction requires more than a standard classification comparison.

### Main Points

- Loan default prediction is a binary classification problem.
- The positive class is default.
- Missed defaults are often more costly than incorrectly flagging low-risk clients.
- Model outputs can be used either as class labels or as probabilities.
- Tabular credit-risk data often performs well with tree-based models, but neural models may still be worth testing.

### Tables/Figures

Optional:

- short conceptual cost matrix.

## 3. Dataset Description

### Purpose

Describe the Default of Credit Card Clients dataset and explain why it is appropriate for the project.

### Main Points

- Dataset contains demographic, credit limit, repayment status, bill amount, and payment amount variables.
- Target is default payment in the following month.
- The dataset supports both classification and probability-based evaluation.
- The project uses one dataset to keep the scope feasible for a class paper.

### Required Evidence

- Number of observations.
- Number of features.
- Target class distribution.
- Train/validation/test split distribution.
- Description of major feature groups.

### Tables/Figures

- Table 1: Dataset and split summary.
- Table 2: Feature group summary.
- Figure 1: Class distribution.

## 4. Exploratory Data Analysis

### Purpose

Use EDA to identify default-risk patterns and motivate the modeling and feature-engineering decisions.

### Main Points

- Class imbalance affects evaluation.
- Repayment history is expected to be one of the strongest predictors.
- Payment behavior and bill amount trends may provide useful signal.
- Demographic variables may be less predictive than repayment behavior.
- EDA can reveal nonlinear relationships that justify tree-based and neural models.

### Required Evidence

- Default rate by repayment status.
- Default rate by selected demographic or credit groups.
- Default rate by engineered risk groups if available.
- Correlation or redundancy observations among bill/payment variables.

### Tables/Figures

- Figure 2: Default rate by repayment status.
- Figure 3: Default rate by selected engineered risk group.
- Optional table: default rate by selected feature bins.

## 5. Feature Engineering

### Purpose

Explain the engineered features and why they are reasonable for credit-risk prediction.

### Main Points

- Feature engineering is limited and interpretable.
- Engineered features summarize repayment behavior, bill/payment amounts, utilization, and payment-to-bill behavior.
- Features are derived only from pre-outcome information.
- The paper compares base features against base plus engineered features.

### Required Evidence

- List of engineered feature groups.
- Explanation of why each group is credit-risk relevant.
- Base-versus-engineered feature comparison later in the results section.

### Tables/Figures

- Table 3: Engineered feature definitions.

## 6. Methodology

### Purpose

Describe the modeling setup, preprocessing, model families, and evaluation protocol.

### Main Points

- Binary classification target.
- Train/validation/test split.
- Preprocessing fit only on training data to avoid leakage.
- Standardized preprocessing for models that require scaling.
- Tree-based models use appropriate feature handling.
- Class imbalance is handled through class weights and threshold tuning rather than making resampling the default.

### Model Families

- Majority-class baseline.
- Logistic Regression.
- Random Forest.
- XGBoost or LightGBM.
- Multi-Layer Perceptron.
- TabNet as an extension.

### Tables/Figures

- Optional table: model family summary.

## 7. Evaluation Design

### Purpose

Define how model usefulness will be measured.

### Main Points

- Standard metrics include accuracy, precision, recall, F1, ROC-AUC, and PR-AUC.
- Accuracy is reported but not treated as the primary metric.
- Cost-sensitive evaluation uses a relative cost model.
- Thresholds are tuned on the validation set and evaluated on the test set.
- Calibration is evaluated separately using Brier score and calibration curves.
- Interpretability is evaluated through coefficients, feature importance, and optional SHAP.

### Cost Model

Primary cost ratio:

```text
C_FN:C_FP = 5:1
```

Sensitivity ratios:

```text
2:1, 5:1, 10:1
```

Expected cost:

```text
Expected Cost = (False Negatives * C_FN + False Positives * C_FP) / N
```

### Tables/Figures

- Conceptual cost matrix.

## 8. Results: Standard Predictive Performance

### Purpose

Compare model families using standard classification metrics.

### Main Points

- Establish baseline performance.
- Compare Logistic Regression, Random Forest, boosted trees, and MLP.
- Include TabNet only if the extension is completed.
- Discuss which model performs best under ROC-AUC, PR-AUC, recall, and F1.
- Avoid selecting a final best model based only on accuracy.

### Required Evidence

- Standard metric table.
- ROC curves.
- PR curves.
- Confusion matrices for key models.

### Tables/Figures

- Table 4: Base versus engineered feature performance.
- Table 5: Standard model comparison.
- Figure 4: ROC curves.
- Figure 5: PR curves.

## 9. Results: Cost-Sensitive Threshold Analysis

### Purpose

Show how model performance changes when predictions are treated as lending decisions under asymmetric costs.

### Main Points

- Compare threshold `0.5` against optimized thresholds.
- Show selected thresholds for each model.
- Evaluate expected cost on the test set.
- Compare model rankings under cost-sensitive evaluation.
- Test sensitivity under multiple cost ratios.

### Required Evidence

- Threshold sweep results.
- Expected cost at default threshold and optimized threshold.
- Cost sensitivity results for `2:1`, `5:1`, and `10:1`.

### Tables/Figures

- Table 6: Threshold selection.
- Table 7: Cost sensitivity.
- Figure 6: Threshold versus expected cost.
- Figure 7: Cost ratio sensitivity.

## 10. Results: Calibration Analysis

### Purpose

Evaluate whether predicted probabilities are reliable, not just whether classifications are accurate.

### Main Points

- Compare Brier scores across models.
- Plot calibration curves.
- Compare uncalibrated probabilities with Platt scaling and isotonic calibration for selected models.
- Discuss whether the best classifier is also the best probability estimator.

### Required Evidence

- Brier score table.
- Calibration curves.
- Before/after calibration comparison for selected models.

### Tables/Figures

- Table 8: Calibration results.
- Figure 8: Calibration curves.

## 11. Results: Interpretability Analysis

### Purpose

Assess whether model behavior aligns with credit-risk intuition.

### Main Points

- Logistic Regression coefficients show interpretable linear relationships.
- Tree-based feature importance shows which variables drive nonlinear models.
- Engineered features can be checked for practical relevance.
- SHAP can be included if feasible.
- Interpretability should be compared with EDA findings.

### Required Evidence

- Top Logistic Regression coefficients.
- Top boosted-tree features.
- Optional SHAP summary.
- Discussion of repayment behavior, utilization, payment behavior, and demographics.

### Tables/Figures

- Table 9: Interpretability summary.
- Figure 9: Feature importance.
- Optional Figure 10: SHAP summary.

## 12. TabNet Extension

### Purpose

Report TabNet as an additional experiment without making it the core contribution.

### Main Points

- TabNet is tested because it is a specialized neural model for tabular data.
- Compare TabNet against MLP and boosted trees.
- Discuss whether it adds practical value.
- If TabNet performs poorly or is difficult to tune, treat that as a useful finding rather than a failure.

### Required Evidence

- TabNet standard metrics.
- Optional TabNet cost-sensitive and calibration results.

### Tables/Figures

- Table 10: Extension results.
- Optional ROC/PR curve including TabNet.

## 13. Discussion

### Purpose

Synthesize the findings across evaluation lenses.

### Main Points

- Did the best standard-metric model also minimize expected cost?
- Did engineered features improve performance or interpretation?
- Did threshold tuning materially change decision performance?
- Did calibration reveal weaknesses not visible in ROC-AUC or PR-AUC?
- Did interpretability align with EDA and financial intuition?
- Was TabNet useful compared with boosted trees?

### Possible Discussion Patterns

If boosted trees perform best:

- Discuss why tree-based models work well for structured credit-risk data.

If Logistic Regression remains competitive:

- Discuss interpretability and the value of simple models.

If engineered features help:

- Discuss the value of domain-inspired feature construction.

If engineered features do not help:

- Discuss that the original repayment and bill/payment variables already contain strong signal.

If threshold optimization improves expected cost:

- Discuss why default threshold `0.5` is inappropriate for asymmetric credit-risk decisions.

## 14. Limitations

### Purpose

State the boundaries of the study clearly.

### Main Points

- Only one dataset is used.
- The relative cost model is illustrative, not institution-specific.
- The dataset does not provide exact real lending profit or loss.
- Hyperparameter tuning is limited.
- TabNet and deep learning models may need more tuning than feasible.
- Interpretability analysis is not a full fairness, regulatory, or compliance audit.

### Tables/Figures

None required.

## 15. Conclusion

### Purpose

Restate the main result and contribution.

### Main Points

- Loan default prediction should be evaluated beyond accuracy.
- Practical evaluation changes how models are compared.
- Threshold choice, cost assumptions, calibration, and interpretability all matter.
- The paper provides a manageable comparative framework for evaluating credit-risk models in a class-project setting.

### Final Sentence Direction

The final paragraph should emphasize that model selection for credit-risk prediction depends on the decision context, not only on a single predictive metric.

## Minimum Paper Version

If the paper must be shortened, keep these sections:

1. Introduction.
2. Dataset Description.
3. EDA.
4. Feature Engineering.
5. Methodology and Evaluation Design.
6. Standard Predictive Performance.
7. Cost-Sensitive Threshold Analysis.
8. Calibration Analysis.
9. Interpretability Analysis.
10. Discussion and Limitations.
11. Conclusion.

The TabNet extension can be omitted or briefly included in the standard results section if space is limited.
