# Project Plan V2

## Project Title

**Beyond Accuracy: Practical Evaluation of Machine Learning Models for Loan Default Prediction**

## 1. Project Premise

Loan default prediction is usually presented as a binary classification task, but a useful credit-risk model is not only the model with the highest accuracy. In lending decisions, different kinds of mistakes have different consequences, predicted probabilities need to be reliable, and model behavior should be explainable enough to support trust and analysis.

This project will compare several machine learning and deep learning approaches for loan default prediction using a single structured credit-risk dataset. The main contribution is not simply ranking models by accuracy, but evaluating whether the best predictive model is also the best practical decision model under threshold tuning, relative misclassification cost, probability calibration, and interpretability criteria.

## 2. Research Question

**Which model family provides the most useful loan default prediction on structured credit-risk data when evaluated under predictive performance, relative error cost, probability calibration, and interpretability?**

Supporting questions:

1. Does the model with the best ROC-AUC or PR-AUC also produce the lowest cost-sensitive decision outcome?
2. How much does threshold optimization change each model's practical performance?
3. Are the strongest classifiers also well-calibrated probability estimators?
4. Do the most important model features align with reasonable credit-risk intuition?
5. Does a neural tabular model provide a meaningful advantage over classical and gradient-boosted models?

## 3. Dataset

The project will use the **Default of Credit Card Clients** dataset as the primary and only required dataset.

This dataset is appropriate because it contains:

- demographic information,
- credit limit information,
- repayment status history,
- bill statement amounts,
- previous payment amounts,
- a binary default target for the following month.

Using one dataset keeps the project focused and manageable for a class paper. External validation datasets and larger lending datasets are intentionally out of scope for the initial project version.

## 4. Prediction Task

The task is binary classification:

- `0`: non-default
- `1`: default

The project will treat model outputs in two ways:

1. **Class labels**, for standard classification evaluation.
2. **Predicted probabilities**, for threshold tuning, cost-sensitive decisions, and calibration analysis.

The positive class is default. This means recall for the positive class measures how many actual defaulters the model identifies.

## 5. Scope of Model Comparison

The project will compare a representative set of model families rather than every possible algorithm.

### 5.1 Required Models

1. **Majority-class baseline**
   - Establishes the minimum reference point.
   - Useful for detecting misleading accuracy due to class imbalance.

2. **Logistic Regression**
   - Simple, interpretable baseline.
   - Commonly used in risk modeling.
   - Provides coefficients that can be compared with credit-risk intuition.

3. **Random Forest**
   - Classical nonlinear machine learning model.
   - Captures feature interactions without requiring a neural network.

4. **Gradient Boosting**
   - Use either **XGBoost** or **LightGBM** as the main boosted-tree model.
   - Expected to be a strong performer on structured tabular data.

5. **Multi-Layer Perceptron**
   - Basic deep learning baseline for tabular data.
   - Tests whether a standard neural network improves over classical models.

### 5.2 Extension Model

6. **TabNet**
   - Included as an additional model after the initial modeling and evaluation pipeline is complete.
   - Used to test a more specialized neural architecture for tabular data.
   - Treated as an extension so the project does not depend on TabNet working well or training quickly.

### 5.3 Out of Scope

The following are intentionally excluded from the core comparison:

- K-Nearest Neighbors,
- Support Vector Machines,
- CatBoost if XGBoost or LightGBM is already used,
- FT-Transformer,
- multiple external datasets,
- large-scale Lending Club experiments.

These exclusions keep the project focused on a strong evaluation design rather than an oversized model checklist.

## 6. Preprocessing Plan

The preprocessing pipeline will be designed to avoid data leakage.

Planned steps:

1. Load and inspect the dataset.
2. Verify target encoding and feature names.
3. Check for missing, invalid, or unusual values.
4. Separate features from the target variable.
5. Split the data into training, validation, and test sets using stratification.
6. Fit preprocessing steps only on training data.
7. Scale numerical features for models that require normalization:
   - Logistic Regression,
   - MLP,
   - TabNet if needed.
8. Use unscaled or separately prepared features for tree-based models when appropriate.
9. Handle class imbalance using class weights and threshold tuning rather than making resampling the default.

The preferred split structure is:

- training set: model fitting,
- validation set: hyperparameter selection, calibration fitting, and threshold tuning,
- test set: final reporting only.

## 7. Exploratory Data Analysis

EDA will focus on understanding the credit-risk problem, generating modeling hypotheses, and supporting the interpretation section of the paper. It should do more than describe the dataset; it should help explain why certain model families may perform better and which feature groups carry the strongest default signal.

Planned analyses:

1. Class distribution of default and non-default clients.
2. Distribution of credit limit, age, repayment history, bill amounts, and payment amounts.
3. Default rate by repayment status variables.
4. Default rate by selected demographic groups.
5. Correlation structure among bill and payment amount variables.
6. Comparison of repayment-history variables versus demographic variables.
7. Identification of potentially invalid or special-coded feature values.
8. Default-rate trends across ordered repayment delay levels.
9. Default-rate trends across binned credit limits, bill amounts, and payment amounts.
10. Comparison of recent repayment behavior versus older repayment behavior.
11. Analysis of whether payment amount relative to bill amount is more informative than raw payment amount.
12. Analysis of whether utilization-style variables appear predictive.
13. Identification of nonlinear patterns that may favor tree-based or neural models over Logistic Regression.
14. Identification of highly redundant feature groups that may affect interpretation.

The EDA section should support later modeling decisions and interpretation rather than become a separate descriptive report.

Key EDA questions:

1. Is default risk mostly explained by repayment delay history?
2. Do recent payment and bill variables provide stronger signal than older months?
3. Are raw monetary amounts or ratio-style variables more informative?
4. Are there nonlinear threshold effects in credit limit, utilization, or repayment status?
5. Do demographic variables add meaningful predictive signal beyond repayment behavior?
6. Are there obvious feature interactions that justify using Random Forest, boosted trees, MLP, or TabNet?

## 8. Feature Engineering Plan

The project will include limited, interpretable feature engineering. The goal is not to create a large feature search process, but to test whether domain-inspired features improve model performance and make the analysis more meaningful.

Feature engineering will be based only on information available before the target outcome. It should not use any post-outcome or target-derived information.

Planned engineered feature groups:

1. **Repayment history summaries**
   - maximum repayment delay across previous months,
   - average repayment status,
   - number of months with delayed payment,
   - most recent repayment status,
   - change in repayment status from older to more recent months.

2. **Bill amount summaries**
   - average bill amount,
   - maximum bill amount,
   - recent bill amount,
   - bill amount trend over time.

3. **Payment amount summaries**
   - average payment amount,
   - maximum payment amount,
   - recent payment amount,
   - payment amount trend over time.

4. **Utilization-style ratios**
   - bill amount divided by credit limit,
   - recent bill amount divided by credit limit,
   - average bill amount divided by credit limit.

5. **Payment-to-bill ratios**
   - recent payment divided by previous bill amount,
   - average payment divided by average bill amount,
   - indicators for very low repayment relative to bill size.

6. **Behavioral flags**
   - any recent delay,
   - repeated delay across multiple months,
   - high utilization,
   - low or zero recent payment.

The paper should compare models using:

1. base features only,
2. base features plus engineered features.

This comparison will show whether simple credit-risk-inspired features add value beyond the original dataset fields. If time is limited, feature engineering can be applied only to Logistic Regression and the boosted-tree model.

## 9. Evaluation Framework

The evaluation will use four complementary lenses:

1. **Standard predictive performance**
2. **Cost-sensitive decision performance**
3. **Probability calibration**
4. **Interpretability**

This structure supports the central argument that practical credit-risk models should be evaluated beyond raw accuracy.

## 10. Standard Metrics

Each model will be evaluated using:

- accuracy,
- precision,
- recall,
- F1-score,
- ROC-AUC,
- PR-AUC,
- confusion matrix.

Because default prediction is often imbalanced, ROC-AUC and PR-AUC will be more important than accuracy. Recall for the default class will also be emphasized because missed defaults are costly in lending decisions.

## 11. Relative Cost Model

The dataset does not provide enough information to estimate exact real-world financial loss, so the project will use a transparent relative misclassification cost model.

The cost matrix is:

| Actual / Predicted | Predict Non-Default | Predict Default |
|---|---:|---:|
| Actual Non-Default | 0 | `C_FP` |
| Actual Default | `C_FN` | 0 |

Definitions:

- **False negative**: the model predicts non-default, but the client defaults.
- **False positive**: the model predicts default, but the client does not default.

The primary cost setting will be:

```text
C_FN : C_FP = 5 : 1
```

This means missing a defaulting client is treated as five times more costly than incorrectly flagging a non-defaulting client.

The expected cost will be calculated as:

```text
Expected Cost = (False Negatives * C_FN + False Positives * C_FP) / N
```

## 12. Cost Sensitivity Analysis

To avoid depending on a single arbitrary cost ratio, the project will repeat cost-sensitive evaluation under:

```text
2:1, 5:1, and 10:1
```

This will show whether the ranking of models is stable under different assumptions about the relative cost of missed defaults.

Key analysis question:

**Does the same model remain best when the cost of missed defaults becomes more severe?**

## 13. Threshold Optimization Protocol

The default threshold of `0.5` may not be appropriate for default prediction.

For each model:

1. Train the model on the training set.
2. Generate predicted probabilities on the validation set.
3. Evaluate thresholds across a fixed range, such as `0.01` to `0.99`.
4. Select the threshold that minimizes expected cost on the validation set.
5. Apply that selected threshold once to the test set.
6. Report test-set performance under both:
   - default threshold `0.5`,
   - optimized cost-sensitive threshold.

This avoids tuning the threshold directly on the test set.

## 14. Calibration Experiment

Because credit-risk models often support probability-based decisions, calibration will be evaluated separately from classification performance.

Planned calibration metrics and visuals:

- Brier score,
- calibration curve,
- comparison of predicted default probability versus observed default rate.

Calibration methods:

- uncalibrated model probabilities,
- Platt scaling,
- isotonic calibration.

The calibration experiment will focus on the strongest few models rather than every model if time is limited.

Key analysis question:

**Is the best classifier also the best probability estimator?**

## 15. Interpretability Analysis

Interpretability will be used to determine whether model behavior is plausible for credit-risk prediction.

Planned methods:

1. Logistic Regression coefficient analysis.
2. Tree-based feature importance for Random Forest and the boosted model.
3. SHAP analysis for the best tree-based model if time allows.
4. Comparison of important features with credit-risk intuition, especially repayment history and previous payment behavior.

Interpretability will be framed as model understanding, not as a complete fairness or compliance audit.

## 16. Methodological Boundaries

The project is designed as a focused comparative study, not a production credit-scoring system.

The study will:

- use one dataset,
- compare a small set of representative model families,
- evaluate models through multiple practical lenses,
- use relative rather than institution-specific financial costs,
- treat TabNet as an extension rather than a required core result.

The study will not:

- attempt a full lending-profit simulation,
- claim regulatory readiness,
- solve fairness or compliance questions in depth,
- evaluate every possible tabular modeling method,
- use multiple datasets as a required part of the core paper.

These boundaries keep the project feasible while preserving a clear research contribution.

## 17. Expected Results

The expected result is that the boosted-tree model will perform strongly on standard predictive metrics. However, the best model by ROC-AUC or PR-AUC may not necessarily be the best model under cost-sensitive thresholding or probability calibration.

The project may find that:

- threshold optimization changes practical model performance substantially,
- cost assumptions affect which model is preferred,
- calibration quality differs from classification quality,
- simpler models remain useful because they are easier to interpret,
- TabNet may or may not improve over boosted trees on this dataset.

The paper should present these outcomes as empirical findings rather than assuming one model family will dominate.

## 18. Paper Structure

The final paper can be organized as:

1. Introduction
2. Background and Motivation
3. Dataset Description
4. Methodology
5. Model Families
6. Evaluation Design
7. Experimental Results
8. Cost-Sensitive Threshold Analysis
9. Calibration and Interpretability Analysis
10. Discussion
11. Limitations
12. Conclusion
13. References

## 19. Limitations

The project should explicitly acknowledge:

- the dataset is limited to one credit-card default dataset,
- the relative cost model is illustrative rather than institution-specific,
- exact financial losses cannot be derived from the dataset,
- deep learning models may require more tuning than is feasible for a class paper,
- interpretability analysis does not fully address fairness, policy, or regulatory requirements.

These limitations are acceptable because the project focuses on comparing evaluation perspectives within a manageable class-paper scope.

## 20. Final Contribution Statement

This project contributes a practical comparison of loan default prediction models by evaluating not only predictive performance, but also threshold-dependent decision cost, probability calibration, and interpretability. The study shows how model selection can change when credit-risk prediction is treated as a decision-support problem rather than a standard accuracy maximization task.
