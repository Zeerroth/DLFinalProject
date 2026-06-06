# Beyond Accuracy: Practical Evaluation of Machine Learning Models for Loan Default Prediction

**Course project — Deep Learning**

---

## Abstract

Loan default prediction is usually framed as a binary classification problem and judged by accuracy, but a credit-risk model that is useful for lending decisions must also rank risk well under class imbalance, make good decisions under asymmetric error costs, produce reliable probabilities, and rely on plausible signals. This study compares six model families — a majority-class baseline, Logistic Regression, Random Forest, gradient-boosted trees (XGBoost), a Multi-Layer Perceptron, and TabNet — on the UCI *Default of Credit Card Clients* dataset (29,965 clients after cleaning; 22.13% default), using a single leakage-safe 60/20/20 stratified split and two feature sets (base vs. base plus 22 interpretable engineered features). Each model is evaluated through four lenses: standard predictive metrics, cost-sensitive thresholding (expected cost at C_FN:C_FP ratios of 2:1, 5:1, 10:1, with thresholds tuned only on validation), probability calibration (Brier score, calibration curves, Platt and isotonic recalibration), and interpretability (coefficients, tree and permutation importance, SHAP).

The results show that conclusions depend on the evaluation lens. A naïve accuracy ranking would select the MLP (81.3% accuracy) even though it recovers only 38% of defaulters; on the decision-relevant lenses — PR-AUC (0.560), expected cost at 5:1, and recalibrated Brier — gradient-boosted trees are the most useful model, while the MLP nonetheless produces the best *uncalibrated* probabilities and Logistic Regression remains the most interpretable. Threshold optimisation materially lowers expected cost (up to a 21% reduction for the MLP, whose optimal threshold falls to 0.16), recent repayment status (PAY_0) dominates every model's importance (63.6% of the boosted-tree importance mass), simple domain-inspired features help the linear model the most (+0.010 PR-AUC), and TabNet does not beat the boosted trees. We conclude that model selection for credit-risk prediction should be treated as a decision-support problem rather than single-metric accuracy maximisation.

**Keywords:** credit-risk modelling, loan default prediction, class imbalance, cost-sensitive learning, probability calibration, interpretability, gradient boosting, tabular deep learning.
