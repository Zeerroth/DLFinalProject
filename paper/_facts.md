# Ground-truth results facts (single source of truth for the paper)

All numbers below are produced by the pipeline (scripts 01–08) on the held-out
**test set** unless stated otherwise. Do not invent or round differently.

## Dataset & split
- Source: UCI *Default of Credit Card Clients* (id 350), 30,000 raw rows × 24 features + target.
- After dropping 35 exact-duplicate rows: **29,965** rows. Zero missing values.
- Target `default` (1 = default next month). **Default rate = 22.13%** (6,630 / 29,965).
- Stratified split 60/20/20 → train 17,979 / val 5,993 / test 5,993, each at 22.13% default.
- EDUCATION codes {0,5,6}→4 ("other"); MARRIAGE {0}→3 ("other"). Repayment codes kept (-2..8).
- Repayment-status columns: PAY_0 (most recent, Sept), PAY_2..PAY_6 (older); no PAY_1 (dataset quirk).

## Feature sets
- **Base**: 23 predictors = LIMIT_BAL, AGE, SEX, EDUCATION, MARRIAGE, PAY_0/PAY_2..PAY_6, BILL_AMT1..6, PAY_AMT1..6.
- **Engineered (+22)**: repayment summaries (eng_pay_max, eng_pay_mean, eng_n_delayed, eng_pay_recent, eng_pay_trend),
  bill summaries, payment summaries, utilisation ratios (bill/limit), payment-to-bill ratios, behavioural flags
  (any_delay, repeated_delay, high_util, low_recent_payment, low_repayment_flag).

## EDA highlights
- Default rate by PAY_0: −2→13.2%, −1→16.8%, 0→12.8%, 1→34.0%, 2→69.1%, 3→75.8% (monotone jump once delayed ≥1 month).
- Demographics weak: SEX male 24.2% vs female 20.8%; EDUCATION grad 19.2% / univ 23.7% / high-school 25.2%.
- Engineered flags separate risk: any_delay 11.7% (no) vs 42.8% (yes); repeated_delay 15.0% vs 52.8%;
  low_recent_payment 19.2% vs 36.1%.
- BILL_AMT1..6 mean pairwise correlation = 0.886 (highly redundant monthly bills → motivates summaries).

## Boosting backend used: XGBoost 3.2.0.

## Standard test metrics (threshold 0.5)
| Model | feat | accuracy | precision | recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|
| Majority | base | 0.7787 | 0.000 | 0.000 | 0.000 | 0.5000 | 0.2213 | 0.1723 |
| Logistic Regression | base | 0.6883 | 0.3769 | 0.6259 | 0.4705 | 0.7179 | 0.5027 | 0.2055 |
| Logistic Regression | eng | 0.7490 | 0.4499 | 0.6033 | 0.5155 | 0.7554 | 0.5128 | 0.1916 |
| Random Forest | base | 0.7888 | 0.5222 | 0.5332 | 0.5276 | 0.7722 | 0.5487 | 0.1630 |
| Random Forest | eng | 0.7944 | 0.5358 | 0.5302 | 0.5330 | 0.7742 | 0.5518 | 0.1575 |
| Gradient Boosting | base | 0.7540 | 0.4586 | 0.6176 | 0.5263 | 0.7713 | 0.5503 | 0.1792 |
| Gradient Boosting | eng | 0.7500 | 0.4538 | 0.6373 | 0.5301 | 0.7770 | 0.5597 | 0.1778 |
| MLP | base | 0.8133 | 0.6279 | 0.3831 | 0.4759 | 0.7655 | 0.5325 | 0.1389 |
| MLP | eng | 0.8129 | 0.6426 | 0.3484 | 0.4518 | 0.7661 | 0.5298 | 0.1394 |
| TabNet | base | 0.7681 | 0.4795 | 0.5633 | 0.5180 | 0.7634 | 0.5239 | 0.1806 |

- **TabNet** (extension): trained 210s on CPU, early-stopped at epoch 96 (best epoch 76, val AUC 0.781). Test PR-AUC 0.5239, ROC-AUC 0.7634 — **below XGBoost (0.5503/0.5597) and Random Forest (0.5487)**, slightly below MLP on ROC-AUC. Informative negative: the specialised attentive neural architecture does NOT beat boosted trees on this structured dataset.

- Best PR-AUC overall: **Gradient Boosting + engineered = 0.5597** (best ROC-AUC too, 0.7770).
- Best ROC-AUC among base models: Random Forest 0.7722 (GBM base 0.7713, essentially tied).
- MLP has the **highest accuracy (0.813)** yet the **lowest recall (0.383)** — it earns accuracy by under-predicting the minority class.

## Engineered-feature PR-AUC gain (eng − base)
- Logistic Regression +0.0100 (largest); Gradient Boosting +0.0094; Random Forest +0.0031; MLP −0.0027.
- Interpretation: explicit domain features help the *linear* model most; the boosted trees already infer much of it; MLP unaffected/slightly hurt.

## Cost model
- FN (missed default) cost C_FN; FP (false alarm) cost C_FP. Expected Cost = (FN·C_FN + FP·C_FP)/N.
- Primary ratio C_FN:C_FP = 5:1; sensitivity 2:1, 5:1, 10:1. Thresholds tuned on validation, applied once to test.

## Threshold selection @5:1 (test)
| Model | test cost @0.5 | opt threshold | test cost @opt | recall@opt | cost reduction |
|---|---|---|---|---|---|
| Logistic Regression | 0.6427 | 0.50 | 0.6427 | 0.6259 | 0.0% |
| Random Forest | 0.6244 | 0.33 | 0.5737 | 0.7594 | 8.1% |
| Gradient Boosting | 0.5843 | 0.37 | **0.5685** | 0.7647 | 2.7% |
| MLP | 0.7327 | 0.16 | 0.5790 | 0.7240 | **21.0%** |
| Gradient Boosting (eng) | 0.5710 | 0.38 | 0.5717 | 0.7466 | −0.1% |
- **Lowest expected cost @5:1 = Gradient Boosting (base), 0.5685.**
- MLP gains most from threshold tuning (21% cost cut; recall 0.383→0.724). Class-weighted LogReg already sits near its optimum at 0.5.

## Cost-ratio sensitivity (test, selected threshold per ratio)
- As C_FN:C_FP rises 2→5→10, thresholds fall, recall rises (up to ~0.93–0.999), FP explodes.
- At 10:1, LogReg threshold collapses to 0.03 (catches 99.85% but flags ~almost everyone, 4,646 FP).
- Boosted trees keep the lowest expected cost at every ratio (GBM/GBM-eng lowest at 5:1 and 10:1).

## Calibration (test)
| Model | Brier uncal | Brier Platt | Brier isotonic | best |
|---|---|---|---|---|
| Gradient Boosting | 0.1792 | 0.1368 | 0.1372 | 0.1368 |
| Random Forest | 0.1630 | 0.1369 | 0.1373 | 0.1369 |
| MLP | 0.1389 | 0.1386 | 0.1381 | 0.1381 |
| Logistic Regression | 0.2055 | 0.1458 | 0.1431 | 0.1431 |
- **Uncalibrated divergence**: MLP best uncalibrated Brier (0.139) despite lower PR-AUC; GBM worst-but-one uncalibrated (0.179) despite best PR-AUC.
- Recalibration (Platt/isotonic, fit on val) sharply improves GBM (0.179→0.137) and LogReg (0.206→0.143); after calibration GBM is best Brier.
- So the best *classifier* is not automatically the best *probability estimator* until recalibrated.

## Interpretability
- GBM importance by group: **Repayment status 63.6%**, Demographic 13.1%, Payment 12.3%, Bill 8.5%, Credit limit 2.5%.
- Top single feature for LogReg, RF, GBM all = **PAY_0** (most-recent repayment status). LogReg coef PAY_0 = +0.60.
- Most useful engineered features (GBM-eng): eng_pay_max (0.239), eng_n_delayed (0.182), eng_repeated_delay (0.114).
- Permutation importance (GBM base) agrees: PAY_0 dominant (0.169), then BILL_AMT1, LIMIT_BAL.
- SHAP TreeExplainer summary produced for GBM (fig10).
- Conclusion: models rely on plausible credit-risk signals (recent repayment behaviour) — consistent with EDA.

## Cross-lens verdict (base analysis models; verified by script 08)
Lens winners: **accuracy → MLP (0.8133)**, PR-AUC → Gradient Boosting, expected-cost@5:1 → Gradient Boosting,
**Brier uncalibrated → MLP (0.139)**, Brier recalibrated → Gradient Boosting, interpretability → Logistic Regression.
- `ranking_changes_across_lenses = True`. The honest nuance: the boosted tree (XGBoost) is robustly best on the
  *decision-relevant* lenses (PR-AUC, expected cost, recalibrated Brier), BUT a naïve **accuracy** ranking would have
  crowned MLP (0.813 acc / 0.383 recall), and MLP also has the best *uncalibrated* probabilities. So single-metric
  (accuracy) model selection misleads, and probability quality must be judged separately from classification.
- Overall best single configuration: **Gradient Boosting (XGBoost) + engineered features** (PR-AUC 0.5597, ROC-AUC 0.7770);
  for pure cost@5:1 the base GBM edges it (0.5685 vs 0.5717).

## Figures (in figures/)
fig01 class dist · fig02 default-rate-by-PAY_0 · fig03 default-rate-by-eng-flags · fig_cm_majority · fig_cm_logreg ·
fig04 ROC · fig05 PR · fig06 threshold-cost · fig07 cost-ratio · fig08 calibration · fig08b GBM recalibration ·
fig09 GBM importance · fig09a LogReg coef · fig09b RF importance · fig10 SHAP summary.
