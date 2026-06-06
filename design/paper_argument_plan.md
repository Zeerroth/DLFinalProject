# Paper Argument Plan

## Purpose

This document defines the argument structure of the final paper. It connects the research questions in `project_plan_v2.md` to the experiments, tables, figures, and conclusions needed to support the paper.

The goal is to prevent the project from becoming a loose collection of models and metrics. Each experiment should support a specific claim about practical loan default prediction.

## Central Thesis

The central thesis of the paper is:

**The best model for loan default prediction is not necessarily the model with the highest accuracy. Model usefulness depends on predictive performance, engineered credit-risk features, threshold-dependent decision cost, probability calibration, and interpretability.**

The paper should evaluate this thesis by showing how model rankings and conclusions change across different practical evaluation lenses.

## Argument 1: Accuracy Alone Is Not Enough

### Claim

Accuracy can be misleading for loan default prediction because the target classes are imbalanced and the cost of different errors is asymmetric.

### Evidence Needed

- Class distribution of default and non-default clients.
- Majority-class baseline performance.
- Accuracy compared with recall, F1, ROC-AUC, and PR-AUC.
- Confusion matrices showing how many default cases are missed.

### Main Tables

- Dataset class distribution table.
- Baseline model performance table.
- Standard model comparison table.

### Main Figures

- Class distribution plot.
- Confusion matrix for majority baseline.
- Confusion matrix for Logistic Regression or the first strong model.

### Possible Interpretation

If a simple model has high accuracy but weak recall for default cases, the paper can argue that accuracy does not reflect the practical risk of missed defaults.

## Argument 2: Repayment Behavior Should Be the Strongest Signal

### Claim

Repayment history and payment behavior are expected to provide stronger default-prediction signal than demographic variables alone.

### Evidence Needed

- Default rates across repayment status levels.
- Default rates across recent payment behavior groups.
- Correlation and redundancy analysis among bill/payment variables.
- Feature importance or coefficient analysis.

### Main Tables

- Feature group summary table.
- Default rate by repayment status table.
- Feature importance table.

### Main Figures

- Default rate by repayment status.
- Default rate by recent delay flag.
- Feature importance plot.

### Possible Interpretation

If repayment status variables dominate model importance rankings, the paper can argue that the model behavior aligns with credit-risk intuition. If demographic variables dominate unexpectedly, that becomes a point for caution and discussion.

## Argument 3: Engineered Credit-Risk Features May Improve Practical Modeling

### Claim

Simple domain-inspired engineered features may improve model performance or interpretability compared with using only the raw dataset fields.

### Evidence Needed

- Base-feature model results.
- Base plus engineered-feature model results.
- Comparison for at least Logistic Regression and the boosted-tree model.
- Analysis of which engineered features are most important.

### Main Tables

- Engineered feature definition table.
- Base versus engineered feature comparison table.
- Feature importance table including engineered features.

### Main Figures

- Performance change from engineered features.
- Importance of engineered features.

### Possible Interpretation

If engineered features improve Logistic Regression more than boosted trees, the paper can argue that explicit domain features help simpler models capture patterns that tree-based models may already infer. If engineered features do not improve performance, the paper can still discuss that the base dataset already contains strong raw predictors.

## Argument 4: Model Ranking Depends on the Evaluation Lens

### Claim

The model with the best ROC-AUC or PR-AUC may not be the same model that performs best under cost-sensitive thresholding or calibration.

### Evidence Needed

- Standard metric ranking.
- Expected-cost ranking after threshold optimization.
- Calibration ranking using Brier score and calibration curves.
- Side-by-side comparison of model ranks across evaluation lenses.

### Main Tables

- Standard model comparison table.
- Cost-sensitive model comparison table.
- Calibration table.
- Model ranking summary table.

### Main Figures

- ROC curves.
- PR curves.
- Threshold versus expected cost plot.
- Calibration curves.

### Possible Interpretation

If rankings differ across metrics, the paper can argue that model selection depends on the actual decision objective. If one model dominates across all lenses, the paper can present that as evidence of a robust choice.

## Argument 5: Threshold Optimization Changes Decision Performance

### Claim

The default classification threshold of `0.5` is unlikely to be optimal for loan default prediction under asymmetric error costs.

### Evidence Needed

- Confusion matrices at threshold `0.5`.
- Validation threshold sweeps.
- Selected cost-minimizing threshold per model.
- Test-set expected cost at default and optimized thresholds.

### Main Tables

- Threshold selection table.
- Default threshold versus optimized threshold comparison table.
- Expected cost table.

### Main Figures

- Threshold versus expected cost plot.
- Recall and precision versus threshold plot if useful.

### Possible Interpretation

If optimized thresholds are lower than `0.5`, the paper can argue that identifying more potential defaulters is preferred when false negatives are more costly than false positives. The interpretation should also discuss the tradeoff: lower thresholds usually increase false positives.

## Argument 6: Cost Assumptions Affect Model Preference

### Claim

Because the dataset does not provide institution-specific financial losses, the paper should test whether conclusions are stable across multiple relative cost assumptions.

### Evidence Needed

- Expected cost under `2:1`, `5:1`, and `10:1` false-negative to false-positive cost ratios.
- Model ranking under each cost ratio.
- Selected threshold changes under each cost ratio.

### Main Tables

- Cost sensitivity table.
- Model rank by cost ratio table.

### Main Figures

- Cost ratio versus expected cost by model.
- Selected threshold by cost ratio.

### Possible Interpretation

If the same model performs best across cost ratios, the paper can argue that the model is robust under different practical assumptions. If the best model changes, the paper can argue that cost assumptions must be stated explicitly in credit-risk evaluation.

## Argument 7: Calibration Matters Separately from Classification

### Claim

For credit-risk decisions, predicted probabilities should be evaluated separately from classification labels because probability reliability affects thresholding and risk interpretation.

### Evidence Needed

- Brier score for each model.
- Calibration curves.
- Comparison of uncalibrated and calibrated probabilities.
- Optional check of whether calibration changes expected-cost results.

### Main Tables

- Calibration metric table.
- Before-and-after calibration table for selected models.

### Main Figures

- Calibration curves.
- Brier score comparison plot.

### Possible Interpretation

If a high-performing classifier is poorly calibrated, the paper can argue that classification performance and probability reliability are different model qualities. If calibration improves probability quality without improving classification metrics, that distinction should be emphasized.

## Argument 8: Interpretability Supports Trust but Does Not Replace Evaluation

### Claim

Interpretability helps assess whether models rely on plausible credit-risk signals, but interpretability alone does not determine whether a model is practically best.

### Evidence Needed

- Logistic Regression coefficients.
- Tree-based feature importance.
- Optional SHAP summary for the best tree-based model.
- Comparison of important features with EDA findings.

### Main Tables

- Top coefficient table.
- Top feature importance table.

### Main Figures

- Feature importance plot.
- Optional SHAP summary plot.

### Possible Interpretation

If important features match EDA findings, the paper can argue that the model behavior is plausible. If the most accurate model is difficult to interpret, the paper can discuss the tradeoff between performance and transparency.

## Argument 9: TabNet Is an Extension, Not the Core Contribution

### Claim

TabNet can be evaluated as a modern neural tabular model, but the project should not depend on TabNet outperforming boosted trees.

### Evidence Needed

- TabNet standard metrics.
- TabNet expected-cost results if time allows.
- TabNet calibration results if time allows.
- Comparison with MLP and boosted trees.

### Main Tables

- Extended model comparison table including TabNet.
- Optional TabNet cost-sensitive comparison table.

### Main Figures

- Optional ROC or PR curve including TabNet.

### Possible Interpretation

If TabNet performs well, the paper can discuss whether specialized neural architectures add value for structured credit data. If it performs similarly or worse, the paper can argue that boosted trees remain strong baselines and that deep learning is not automatically superior for tabular credit-risk tasks.

## Final Result Tables

The paper should aim to include these tables:

1. Dataset summary table.
2. Class distribution table.
3. Engineered feature definition table.
4. Standard model performance table.
5. Base versus engineered feature comparison table.
6. Threshold selection table.
7. Expected cost comparison table.
8. Cost sensitivity table.
9. Calibration table.
10. Feature importance table.
11. Optional extended model table including TabNet.

## Final Figures

The paper should aim to include these figures:

1. Class distribution plot.
2. Default rate by repayment status.
3. Default rate by selected engineered risk groups.
4. ROC curves.
5. PR curves.
6. Threshold versus expected cost plot.
7. Calibration curves.
8. Feature importance plot.
9. Optional SHAP summary plot.

## Minimum Argument Set

If time becomes limited, the minimum paper argument should still include:

1. Accuracy alone is insufficient.
2. Repayment behavior is the strongest signal.
3. Engineered features are tested against base features.
4. Model ranking is compared under standard metrics and cost-sensitive metrics.
5. Threshold optimization changes practical decision outcomes.
6. Calibration is evaluated separately from classification.

TabNet, SHAP, and deeper feature-engineering analysis can be treated as extensions if needed.
