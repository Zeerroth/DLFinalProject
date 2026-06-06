# Results Summary (auto-generated)

- Boosting backend: **XGBoost**
- Best PR-AUC: **Gradient Boosting** (0.5597)
- Best ROC-AUC: **Gradient Boosting** (0.7770)
- Lowest expected cost @5:1 (optimised threshold): **Gradient Boosting** (0.5685)
- Best calibration (Brier): **Gradient Boosting** (0.1368)
- Largest threshold-tuning benefit: **MLP** (21.0% cost reduction, opt threshold 0.16)
- Ranking changes across evaluation lenses: **True**

## Lens winners (base analysis models)
- Accuracy: **MLP**
- PR-AUC: **Gradient Boosting**
- Expected cost @5:1: **Gradient Boosting**
- Brier (uncalibrated): **MLP**
- Brier (recalibrated): **Gradient Boosting**

## Engineered-feature PR-AUC gain (eng - base)
- Gradient Boosting: +0.0094
- Logistic Regression: +0.0100
- MLP: -0.0027
- Random Forest: +0.0031
