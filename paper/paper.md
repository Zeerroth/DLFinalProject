# Beyond Accuracy: Practical Evaluation of Machine Learning Models for Loan Default Prediction

**Course project — Deep Learning**

---

## Abstract

Loan default prediction is usually framed as a binary classification problem and judged by accuracy, but a credit-risk model that is useful for lending decisions must also rank risk well under class imbalance, make good decisions under asymmetric error costs, produce reliable probabilities, and rely on plausible signals. This study compares six model families — a majority-class baseline, Logistic Regression, Random Forest, gradient-boosted trees (XGBoost), a Multi-Layer Perceptron, and TabNet — on the UCI *Default of Credit Card Clients* dataset (29,965 clients after cleaning; 22.13% default), using a single leakage-safe 60/20/20 stratified split and two feature sets (base vs. base plus 22 interpretable engineered features). Each model is evaluated through four lenses: standard predictive metrics, cost-sensitive thresholding (expected cost at C_FN:C_FP ratios of 2:1, 5:1, 10:1, with thresholds tuned only on validation), probability calibration (Brier score, calibration curves, Platt and isotonic recalibration), and interpretability (coefficients, tree and permutation importance, SHAP).

The results show that conclusions depend on the evaluation lens. A naïve accuracy ranking would select the MLP (81.3% accuracy) even though it recovers only 38% of defaulters; on the decision-relevant lenses — PR-AUC (0.560), expected cost at 5:1, and recalibrated Brier — gradient-boosted trees are the most useful model, while the MLP nonetheless produces the best *uncalibrated* probabilities and Logistic Regression remains the most interpretable. Threshold optimisation materially lowers expected cost (up to a 21% reduction for the MLP, whose optimal threshold falls to 0.16), recent repayment status (PAY_0) dominates every model's importance (63.6% of the boosted-tree importance mass), simple domain-inspired features help the linear model the most (+0.010 PR-AUC), and TabNet does not beat the boosted trees. We conclude that model selection for credit-risk prediction should be treated as a decision-support problem rather than single-metric accuracy maximisation.

**Keywords:** credit-risk modelling, loan default prediction, class imbalance, cost-sensitive learning, probability calibration, interpretability, gradient boosting, tabular deep learning.


---


## 1. Introduction

Loan default prediction is a core task in credit-risk decision support: lenders must decide which applicants or existing clients are likely to fail to repay, and these decisions carry real financial consequences. In practice the problem is a binary classification task in which the positive class, default, is both rare and costly to miss. In the UCI *Default of Credit Card Clients* data used in this study, only 22.13% of clients (6,630 of 29,965) default in the following month, so the classes are substantially imbalanced.

This setting has two properties that complicate evaluation. First, the two error types are not equivalent. A false negative, a missed default, exposes the lender to the loss of an outstanding balance, whereas a false positive, a low-risk client flagged as risky, costs only a foregone or delayed lending opportunity. These asymmetric costs mean that a model should not treat both mistakes alike. Second, because defaults are a minority, accuracy alone is misleading: a trivial Majority baseline that predicts "no default" for everyone already reaches 0.7787 accuracy while catching no defaulters at all (recall 0.000). A model can therefore appear strong on accuracy precisely by under-predicting the class that matters most.

These observations motivate evaluating models the way they would actually be used. Lending decisions rest on predicted default probabilities and on a threshold applied to them, so probability quality and threshold choice are themselves objects of study, not afterthoughts. This study compares six model families, a Majority baseline, Logistic Regression, Random Forest, Gradient Boosting (XGBoost), MLP, and TabNet, under four complementary evaluation lenses: standard predictive performance, cost-sensitive threshold behaviour under a relative error-cost model, probability calibration, and interpretability. Across these lenses we ask the central research question:

**Which model family provides the most useful loan default prediction on structured credit-risk data when evaluated under predictive performance, relative error cost, probability calibration, and interpretability?**

The remainder of the paper tests whether the answer, and the resulting model ranking, changes once these practical criteria replace a single accuracy figure.



## 2. Background and Motivation

Loan default prediction is naturally framed as a binary classification problem: for each client, a model must decide whether the account will default in the following billing period. Following standard credit-risk convention, this study treats *default* as the positive class. This choice matters because the two classes are imbalanced and unequal in importance. In the dataset used here, only 22.13% of clients default, so a model can achieve high apparent accuracy simply by predicting the majority (non-default) class. A trivial majority-class predictor reaches 0.7787 accuracy on the test set yet identifies no defaulters at all (recall 0.000). This gap between accuracy and the detection of the minority class is the central reason accuracy alone is an inadequate yardstick for this task.

The two error types also carry asymmetric practical consequences. A false negative corresponds to a missed default: a client predicted as safe who later fails to pay, exposing the lender to the full unpaid balance. A false positive corresponds to a false alarm: a low-risk client incorrectly flagged, which typically costs only a missed lending opportunity or unnecessary review. Because the financial loss from an undetected default usually dwarfs the opportunity cost of a needless flag, this study assigns a higher cost to false negatives than to false positives. Concretely, the conceptual cost matrix charges a cost of zero for correct decisions (true positives and true negatives), a cost C_FN for each false negative, and a smaller cost C_FP for each false positive, with the expected cost per client computed as (FN·C_FN + FP·C_FP)/N. The primary analysis uses a relative ratio C_FN:C_FP of 5:1, with sensitivity checks at 2:1 and 10:1. These are illustrative relative weights for a class project, not institution-specific monetary losses.

A related distinction motivates the broader evaluation: model outputs can be used either as hard class labels or as predicted probabilities of default. Lending decisions often rest on the latter, so probability reliability deserves separate scrutiny from classification correctness. Finally, structured credit-risk tables are a setting where tree-based models tend to excel, but neural approaches such as the MLP and TabNet are worth testing rather than assuming, which this study does.



## 3. Dataset Description

This study uses the UCI *Default of Credit Card Clients* dataset (id 350), a public benchmark of Taiwanese credit card holders that is well suited to a practical evaluation of loan default prediction. Each record describes a single client through demographic attributes, credit terms, and six months of billing history, paired with a binary outcome indicating whether the client defaulted on the next month's payment. Because the dataset combines a realistic class imbalance with rich repayment-history fields, it supports both classification and probability-based evaluation, the two perspectives this paper compares.

The raw data contains 30,000 rows. We identified and removed 35 exact-duplicate rows, leaving 29,965 unique observations with zero missing values. The target variable, `default` (1 = default in the following month), is imbalanced: the default rate is 22.13% (6,630 of 29,965 clients), meaning roughly one client in five defaults. This imbalance is central to the paper's argument that accuracy alone is an inadequate evaluation criterion.

The 23 base predictors fall into five interpretable feature groups, summarised in Table 2. The *credit limit* group is a single field, `LIMIT_BAL`. The *demographic* group covers `SEX`, `EDUCATION`, `MARRIAGE`, and `AGE`. The *repayment status* group records monthly delinquency: `PAY_0` is the most recent month (September) and `PAY_2` through `PAY_6` cover earlier months; the dataset contains no `PAY_1`, a known quirk of the source. The *bill amount* group, `BILL_AMT1` through `BILL_AMT6`, gives the monthly statement balances, and the *payment amount* group, `PAY_AMT1` through `PAY_AMT6`, gives the amounts actually paid. To clean inconsistent category codes, `EDUCATION` values {0, 5, 6} were recoded to 4 ("other") and `MARRIAGE` value {0} to 3 ("other"); the ordinal repayment codes (-2 to 8) were retained unchanged.

The data was partitioned with a stratified 60/20/20 split, preserving the 22.13% default rate in every partition. This yields a training set of 17,979 clients, a validation set of 5,993 clients, and a held-out test set of 5,993 clients (Table 1). The validation set is reserved for threshold and calibration tuning, and the test set is used once for final reporting, ensuring an honest estimate of practical performance. Figure 1 visualises the overall class distribution.

![Figure 1: Class distribution](../figures/fig01_class_distribution.png)

**Table 1. Dataset and split summary.**

| split   |   n_observations |   n_default |   default_rate |   n_non_default |   non_default_rate |
|:--------|-----------------:|------------:|---------------:|----------------:|-------------------:|
| train   |            17979 |        3978 |         0.2213 |           14001 |             0.7787 |
| val     |             5993 |        1326 |         0.2213 |            4667 |             0.7787 |
| test    |             5993 |        1326 |         0.2213 |            4667 |             0.7787 |
| all     |            29965 |        6630 |         0.2213 |           23335 |             0.7787 |


**Table 2. Feature groups.**

| feature_group    | example_variables                  |   n_variables | expected_relevance                      |
|:-----------------|:-----------------------------------|--------------:|:----------------------------------------|
| Credit limit     | LIMIT_BAL                          |             1 | Higher limit usually signals lower risk |
| Demographic      | SEX, EDUCATION, MARRIAGE...        |             4 | Weak/secondary signal expected          |
| Repayment status | PAY_0, PAY_2, PAY_3...             |             6 | Expected strongest default signal       |
| Bill amount      | BILL_AMT1, BILL_AMT2, BILL_AMT3... |             6 | Exposure / utilisation context          |
| Payment amount   | PAY_AMT1, PAY_AMT2, PAY_AMT3...    |             6 | Repayment capacity / behaviour          |




## 4. Exploratory Data Analysis

Exploratory analysis serves two purposes in this study: to surface the default-risk patterns that any useful model must capture, and to motivate the feature-engineering and modelling choices that follow. All exploration was performed on the training portion of the data to avoid leaking information into evaluation.

The target is imbalanced: only 22.13% of clients (6,630 of 29,965) default in the following month. This imbalance has a direct evaluation consequence, since a trivial Majority baseline that always predicts "no default" already attains 77.87% accuracy while detecting zero defaults. Accuracy alone therefore cannot distinguish a useful model from one that simply exploits the majority class, which is precisely the practical concern this paper foregrounds.

The strongest signal is recent repayment status. Figure 2 plots the default rate across levels of PAY_0, the most recent repayment-status code. Among clients in good standing the default rate is low and roughly flat — 12.8% at code 0 (revolving credit), with codes −2 and −1 (no consumption or paid in full) close behind at 13.2% and 16.8% — but it rises sharply once payment actually falls behind: 34.0% at one month late, 69.1% at two months, and 75.8% at three months. The relationship is not linear; it is a steep threshold effect that turns on as soon as a client is delinquent. This shape directly favours models that can represent nonlinear thresholds, namely tree-based ensembles such as Random Forest and Gradient Boosting (XGBoost), and motivates testing them against a linear Logistic Regression baseline.

By contrast, demographic variables carry weak signal. Default rates differ only modestly by sex (24.2% for male versus 20.8% for female clients) and by education (19.2% graduate, 23.7% university, 25.2% high-school), spreads far smaller than those driven by repayment behaviour. This supports the hypothesis that repayment history, not demographics, should dominate any well-behaved model.

The same threshold pattern persists across older billing cycles, not just the most recent month: clients with any history of delayed payment, and especially repeated delays, remain elevated in risk. Figure 3 shows that simple engineered risk flags separate the two classes cleanly. The any_delay flag splits default rates 11.7% (no delay) versus 42.8% (any delay), and the repeated_delay flag separates 15.0% versus 52.8%. These compact, interpretable summaries recover most of the per-column repayment signal in a single indicator.

Finally, the six monthly bill-amount columns (BILL_AMT1 through BILL_AMT6) are highly redundant, with a mean pairwise correlation of 0.886. Carrying all six adds little independent information and inflates dimensionality, which motivates replacing them with a small set of bill summaries rather than feeding each month separately. Together these observations frame the modelling choices: capture nonlinear repayment thresholds, summarise redundant billing history, and treat accuracy with caution given the class imbalance.

![Default rate by repayment status (PAY_0)](../figures/fig02_default_rate_by_repayment_status.png)

![Default rate by engineered risk flags](../figures/fig03_default_rate_by_eng_flags.png)



## 5. Feature Engineering

Building on the exploratory findings, this study augments the **23** base predictors with **22** interpretable engineered features (Table 3). The design philosophy is deliberately conservative: every feature is a transparent, domain-motivated summary of fields already present in the data, derived strictly from pre-outcome information so that no signal about the next-month default label can leak into training. All ratios are computed with safe division (guarding against zero denominators) and clipped to bounded ranges to avoid extreme or undefined values.

The engineered features fall into five groups. **Repayment-history summaries** condense the six monthly repayment-status columns (PAY_0 and PAY_2..PAY_6) into compact behavioural measures: the worst delay observed (eng_pay_max), the mean delay (eng_pay_mean), the count of delayed months (eng_n_delayed), the most recent status (eng_pay_recent), and a simple trend (eng_pay_trend). These directly encode the dominant risk pattern from the EDA, where default rate rises sharply once a client is at least one month late, from 12.8% at code 0 to 34.0%, 69.1%, and 75.8% at one, two, and three months late. **Bill summaries** and **payment summaries** aggregate BILL_AMT1..6 and PAY_AMT1..6 across the six-month window; because the monthly bill columns are highly redundant (mean pairwise correlation 0.886), these summaries reduce duplication while retaining magnitude and recency information. **Utilisation ratios** express bills relative to the credit limit (bill/limit), and **payment-to-bill ratios** capture how much of each statement a client actually pays, both of which translate raw amounts into normalised, comparable risk indicators. Finally, **behavioural flags** mark salient credit-risk states (any_delay, repeated_delay, high_util, low_recent_payment, low_repayment_flag); the EDA shows these cleanly separate risk, with default rates of 11.7% versus 42.8% for any_delay and 15.0% versus 52.8% for repeated_delay.

Crucially, the base-versus-engineered contrast is treated as a planned experimental condition rather than a preprocessing decision applied to all models. Each model family is trained once on the base feature set and once on the base-plus-engineered set, under an otherwise identical protocol, so that any performance difference is attributable to the added features. The resulting comparison and the relative importance of the engineered features are reported later in the results and interpretability sections.

**Table 3. Engineered feature definitions.**

| engineered_feature     | formula                 | source_group     | intuition                               |
|:-----------------------|:------------------------|:-----------------|:----------------------------------------|
| eng_pay_max            | max(PAY_0,PAY_2..PAY_6)       | repayment status | worst recent delay severity             |
| eng_pay_mean           | mean(PAY_0,PAY_2..PAY_6)      | repayment status | overall delinquency level               |
| eng_n_delayed          | count(PAY_* > 0)        | repayment status | how many months were delayed            |
| eng_pay_recent         | PAY_0                   | repayment status | most recent repayment status            |
| eng_pay_trend          | PAY_0 - PAY_6           | repayment status | delinquency worsening (>0) vs improving |
| eng_bill_mean          | mean(BILL_AMT1..6)      | bill amount      | typical outstanding balance             |
| eng_bill_max           | max(BILL_AMT1..6)       | bill amount      | peak exposure                           |
| eng_bill_recent        | BILL_AMT1               | bill amount      | latest balance                          |
| eng_bill_trend         | BILL_AMT1 - BILL_AMT6   | bill amount      | balance growth over 6 months            |
| eng_payamt_mean        | mean(PAY_AMT1..6)       | payment amount   | typical repayment size                  |
| eng_payamt_max         | max(PAY_AMT1..6)        | payment amount   | largest repayment                       |
| eng_payamt_recent      | PAY_AMT1                | payment amount   | latest repayment size                   |
| eng_payamt_trend       | PAY_AMT1 - PAY_AMT6     | payment amount   | repayment growth over 6 months          |
| eng_util_mean          | mean bill / LIMIT_BAL   | bill+limit       | average credit utilisation              |
| eng_util_recent        | BILL_AMT1 / LIMIT_BAL   | bill+limit       | latest credit utilisation               |
| eng_pay_to_bill_recent | PAY_AMT1 / BILL_AMT2    | pay+bill         | recent repayment coverage of prior bill |
| eng_pay_to_bill_mean   | mean pay / mean bill    | pay+bill         | average repayment coverage              |
| eng_any_delay          | 1 if any PAY_* > 0      | repayment status | any delinquency present                 |
| eng_repeated_delay     | 1 if >=2 months delayed | repayment status | persistent delinquency                  |
| eng_high_util          | 1 if recent util > 0.8  | bill+limit       | near credit-limit exposure              |
| eng_low_recent_payment | 1 if PAY_AMT1 <= 0      | payment amount   | no recent repayment                     |
| eng_low_repayment_flag | 1 if pay/bill < 0.05    | pay+bill         | very low repayment vs bill              |




## 6. Methodology

This study frames loan default prediction as a binary classification task: the target `default` equals 1 when a client defaults in the following month and 0 otherwise. After dropping 35 exact-duplicate rows, the working dataset contains 29,965 rows with no missing values and a 22.13% default rate (6,630/29,965). The data were partitioned with a single stratified 60/20/20 split into a training set (17,979 rows), a validation set (5,993 rows), and a held-out test set (5,993 rows), each preserving the 22.13% default rate. The validation set is used for all model and threshold selection; the test set is touched only once, for final reporting.

All preprocessing is leakage-safe: every transformation is fit on the training data alone and then applied unchanged to the validation and test sets. For models sensitive to feature scale, namely Logistic Regression, the MLP, and TabNet, a `StandardScaler` standardises numeric inputs using training-set statistics. For the tree-based models, Random Forest and Gradient Boosting (XGBoost), numeric features are passed through unscaled and categorical fields are one-hot encoded, which suits their split-based learning. Two feature configurations are evaluated under the same protocol: a base set of 23 predictors and an engineered set that adds 22 interpretable features (repayment, bill, and payment summaries together with utilisation and payment-to-bill ratios and behavioural flags), all derived solely from pre-outcome information.

Class imbalance is addressed without resampling. Instead, this study relies on class weights to counter the minority-class deficit during training (using `scale_pos_weight` for XGBoost) combined with downstream threshold tuning on the validation set. This keeps the original data distribution intact and separates the question of probability ranking from the question of where the decision boundary should sit, which is set later under explicit cost assumptions.

Hyperparameters are selected with small grids scored on the validation set; the test set is never used for tuning. The grids are deliberately compact to keep the comparison fair and the scope feasible for a class paper rather than to extract maximal performance from any single family.

Six model families are compared, each with a distinct role. The Majority baseline predicts the dominant non-default class and anchors what accuracy means under imbalance. Logistic Regression provides an interpretable linear reference. Random Forest and Gradient Boosting (XGBoost) represent the bagged and boosted tree families that typically excel on structured tabular data. The MLP is a standard feed-forward neural model, and TabNet is included as an extension to test whether a specialised attentive neural architecture adds value on this dataset.

For reproducibility, a fixed random seed of 42 governs the split, model initialisation, and any stochastic training, so the reported results can be regenerated from the same pipeline. The full evaluation protocol that builds on this setup, including the standard metrics, cost model, calibration, and interpretability lenses, is detailed in the next section.



## 7. Evaluation Design

This study evaluates each model through four complementary lenses, reflecting the premise that a practically useful default predictor must be judged on more than a single number: (1) standard predictive performance, (2) cost-sensitive decision quality, (3) probability calibration, and (4) interpretability. Reporting these lenses separately makes it possible to test whether model rankings are stable, or whether the "best" model depends on the question being asked.

**Standard metrics.** We report accuracy, precision, recall, F1, ROC-AUC, and PR-AUC at the default decision threshold of 0.50. Because the target is imbalanced (22.13% default), accuracy is reported but never treated as the primary metric: a trivial classifier already reaches the Majority baseline accuracy of 0.7787 while detecting no defaults (recall 0.000). We therefore emphasise PR-AUC and recall, which directly reflect performance on the minority (default) class, and ROC-AUC as a threshold-independent ranking measure.

**Relative cost model.** Because the dataset provides no institution-specific monetary losses, we adopt a relative cost model in which a false negative (a missed default, cost C_FN) is treated as more expensive than a false positive (a false alarm on a low-risk client, cost C_FP). For each model and threshold, expected cost is computed on N test cases as:

```text
Expected Cost = (False Negatives * C_FN + False Positives * C_FP) / N
```

The conceptual cost matrix is:

| Actual \ Predicted | Predicted non-default | Predicted default |
|---|---|---|
| Actual non-default | 0 (true negative) | C_FP (false positive) |
| Actual default | C_FN (false negative) | 0 (true positive) |

The primary ratio is C_FN:C_FP = 5:1, with a sensitivity analysis at 2:1, 5:1, and 10:1 to check whether conclusions hold under different cost assumptions. To avoid optimistic bias, cost-minimising thresholds are selected on the validation set and then applied once to the held-out test set; the default 0.50 threshold serves as the comparison point.

**Calibration.** Classification quality and probability reliability are assessed separately. We measure calibration with the Brier score and calibration curves, and we compare uncalibrated probabilities against Platt scaling and isotonic regression (both fit on the validation set) for the analysis models. This isolates whether a strong classifier also yields trustworthy risk estimates.

**Interpretability.** Finally, we examine whether models rely on plausible credit-risk signals using Logistic Regression coefficients, tree-based feature importance, permutation importance, and SHAP values for the boosted-tree model, comparing the dominant features against the EDA findings. Interpretability is treated as a lens on trust, not as a substitute for the performance, cost, and calibration evidence.



## 8. Results: Standard Predictive Performance

This section compares the model families using standard classification metrics on the held-out test set (5,993 clients, 22.13% default). Table 5 reports accuracy, recall, ROC-AUC, PR-AUC, and the Brier score; Table 4 isolates the effect of engineered features. We treat ROC-AUC and PR-AUC as the primary discriminators, because accuracy is unreliable under this 22.13% class imbalance.

The Majority baseline makes this concrete. By predicting "no default" for every client, it attains 0.7787 accuracy yet 0.000 recall, ROC-AUC fixed at 0.5000, and PR-AUC equal to the base rate (0.2213). An apparently strong 78% accuracy therefore corresponds to catching zero defaulters, the accuracy trap this study warns against. The confusion matrices for these two models (below) make this visible: the baseline classifies the entire default column as non-default, whereas base Logistic Regression recovers 0.6259 recall at the cost of more false alarms.

![Confusion matrix: Majority baseline (threshold 0.5)](../figures/fig_cm_majority.png)

![Confusion matrix: Logistic Regression (threshold 0.5)](../figures/fig_cm_logreg.png)


**Table 5. Standard model comparison (base feature set, test set, threshold 0.5).**

| model               | feature_set   |   accuracy |   precision |   recall |     f1 |   roc_auc |   pr_auc |   brier |
|:--------------------|:--------------|-----------:|------------:|---------:|-------:|----------:|---------:|--------:|
| Gradient Boosting   | Base          |     0.7540 |      0.4586 |   0.6176 | 0.5263 |    0.7713 |   0.5503 |  0.1792 |
| Random Forest       | Base          |     0.7888 |      0.5222 |   0.5332 | 0.5276 |    0.7722 |   0.5487 |  0.1630 |
| MLP                 | Base          |     0.8133 |      0.6279 |   0.3831 | 0.4759 |    0.7655 |   0.5325 |  0.1389 |
| Logistic Regression | Base          |     0.6883 |      0.3769 |   0.6259 | 0.4705 |    0.7179 |   0.5027 |  0.2055 |
| Majority baseline   | Base          |     0.7787 |      0.0000 |   0.0000 | 0.0000 |    0.5000 |   0.2213 |  0.1723 |

Among the learned models, Gradient Boosting (XGBoost) with engineered features is the strongest discriminator, achieving the best PR-AUC of 0.5597 and the best ROC-AUC of 0.7770. Random Forest essentially ties on ranking quality (engineered ROC-AUC 0.7742, PR-AUC 0.5518; base ROC-AUC 0.7722). MLP records the highest accuracy of any model at 0.8133, but the lowest recall of any *trained* model at 0.3831 (only the degenerate Majority baseline is lower, at 0.000): it buys accuracy by under-predicting the minority class, missing roughly three of every five defaulters. TabNet, reported in full in Section 12, reaches ROC-AUC 0.7634 and PR-AUC 0.5239, below both boosted trees and Random Forest. The ROC curves (Figure 4) and precision-recall curves (Figure 5) show the same ordering: the curves for Gradient Boosting (XGBoost) and Random Forest sit above the others across most operating points, while all learned models clear the diagonal/base-rate reference of the Majority baseline.

![Figure 4: ROC curves (test set)](../figures/fig04_roc_curves.png)

![Figure 5: Precision-Recall curves (test set)](../figures/fig05_pr_curves.png)

The accuracy-versus-recall divergence is the central observation. Ranking by accuracy would crown MLP (0.8133), yet ranking by PR-AUC or recall favours the boosted trees, which is decisive when missed defaults are the costly error. This motivates the cost-sensitive analysis in Section 9.

**Table 4 — Base versus engineered features (test PR-AUC).** Adding the 22 interpretable features changes PR-AUC by +0.0100 for Logistic Regression (0.5027 to 0.5128, the largest gain), +0.0094 for Gradient Boosting (XGBoost) (0.5503 to 0.5597), +0.0031 for Random Forest (0.5487 to 0.5518), and -0.0027 for MLP (0.5325 to 0.5298, a slight loss). The pattern is consistent with the argument that explicit domain features help the linear model most: Logistic Regression cannot represent the repayment summaries and behavioural flags internally, so supplying them directly yields the biggest lift, whereas the tree-based models already infer much of this structure from the raw repayment columns. The MLP neither benefits nor is meaningfully harmed.

**Table 4. Base vs. base+engineered features (test).**

| model               | feature_set     |   accuracy |   precision |   recall |     f1 |   roc_auc |   pr_auc |   brier |
|:--------------------|:----------------|-----------:|------------:|---------:|-------:|----------:|---------:|--------:|
| Logistic Regression | Base            |     0.6883 |      0.3769 |   0.6259 | 0.4705 |    0.7179 |   0.5027 |  0.2055 |
| Logistic Regression | Base+Engineered |     0.7490 |      0.4499 |   0.6033 | 0.5155 |    0.7554 |   0.5128 |  0.1916 |
| Random Forest       | Base            |     0.7888 |      0.5222 |   0.5332 | 0.5276 |    0.7722 |   0.5487 |  0.1630 |
| Random Forest       | Base+Engineered |     0.7944 |      0.5358 |   0.5302 | 0.5330 |    0.7742 |   0.5518 |  0.1575 |
| Gradient Boosting   | Base            |     0.7540 |      0.4586 |   0.6176 | 0.5263 |    0.7713 |   0.5503 |  0.1792 |
| Gradient Boosting   | Base+Engineered |     0.7500 |      0.4538 |   0.6373 | 0.5301 |    0.7770 |   0.5597 |  0.1778 |
| MLP                 | Base            |     0.8133 |      0.6279 |   0.3831 | 0.4759 |    0.7655 |   0.5325 |  0.1389 |
| MLP                 | Base+Engineered |     0.8129 |      0.6426 |   0.3484 | 0.4518 |    0.7661 |   0.5298 |  0.1394 |


Taken together, the standard metrics establish that the boosted trees are the best discriminators and that accuracy is an actively misleading selection criterion here. They do not yet tell us which model minimises decision cost or produces reliable probabilities, the lenses examined next.



## 9. Results: Cost-Sensitive Threshold Analysis

Standard metrics in Section 8 score every model at the default decision threshold of 0.5, which implicitly treats a missed default and a false alarm as equally costly. In lending this assumption is rarely appropriate: a missed default (false negative) typically carries a far larger loss than an unnecessary flag (false positive). This study therefore re-evaluates each model as a lending decision rule under the relative cost model of Section 7, with primary ratio C_FN:C_FP = 5:1 and expected cost defined as (FN·C_FN + FP·C_FP)/N. Thresholds are tuned once on the validation set and applied a single time to the held-out test set, so the reported gains are not the product of test-set fitting.

Table 6 reports, for each model, the test expected cost at threshold 0.5, the cost-minimising threshold selected on validation, the resulting test cost, recall at that threshold, and the percentage cost reduction. The default 0.5 threshold is almost never optimal. Every selected threshold for the tree ensembles falls in the 0.33–0.38 range, and the MLP's optimum drops as low as 0.16. Lowering the threshold trades false alarms for caught defaults, raising recall in exchange for precision.

**Table 6. Threshold selection at C_FN:C_FP = 5:1 (test set).**

| Model | Cost @0.5 | Opt. threshold | Cost @opt | Recall @opt | Cost cut |
|---|---|---|---|---|---|
| Logistic Regression | 0.6427 | 0.50 | 0.6427 | 0.6259 | 0.0% |
| Random Forest | 0.6244 | 0.33 | 0.5737 | 0.7594 | 8.1% |
| Gradient Boosting (XGBoost) | 0.5843 | 0.37 | **0.5685** | 0.7647 | 2.7% |
| MLP | 0.7327 | 0.16 | 0.5790 | 0.7240 | 21.0% |
| Gradient Boosting (XGBoost, eng) | 0.5710 | 0.38 | 0.5717 | 0.7466 | −0.1% |

The MLP benefits most from tuning: its expected cost falls 21.0%, the largest reduction of any model, as recall climbs from 0.383 at threshold 0.5 to 0.724 at threshold 0.16. This is the cost-sensitive counterpart to the Section 8 observation that the MLP earns high accuracy by under-predicting the minority class; once the threshold accounts for asymmetric costs, that conservative behaviour is corrected. By contrast, the class-weighted Logistic Regression already sits essentially at its optimum at 0.50 (0.0% cost cut), because class weighting has already shifted its operating point toward the minority class. Despite the MLP's large relative improvement, the lowest absolute expected cost at 5:1 is achieved by the base Gradient Boosting (XGBoost) model at 0.5685, narrowly ahead of its engineered variant (0.5717) and the tuned Random Forest (0.5737). Figure 6 shows expected cost as a function of threshold, with each model's validation-selected operating point marked.

![Figure 6. Expected cost versus decision threshold by model (5:1).](../figures/fig06_threshold_cost.png)

Because the cost ratio is an assumption rather than an institution-specific figure, Table 7 and Figure 7 sweep it across 2:1, 5:1, and 10:1. As the relative penalty on missed defaults grows, the cost-minimising thresholds fall and recall rises monotonically, while false positives accumulate. At 10:1 the Logistic Regression threshold collapses to 0.03, catching 99.85% of defaults but flagging almost everyone, producing 4,646 false positives. Crucially, the ranking is largely stable across ratios: the boosted trees retain the lowest expected cost at the decision-relevant 5:1 and 10:1 penalties, and Random Forest edges them only at the mildest 2:1 ratio (0.3117 versus Gradient Boosting's 0.3135). The preference for Gradient Boosting (XGBoost) under cost-sensitive evaluation is therefore robust where missed defaults are penalised most, rather than an artefact of the 5:1 choice.

![Figure 7. Expected cost by model across cost ratios 2:1, 5:1, 10:1.](../figures/fig07_cost_ratio.png)

**Table 7. Cost-ratio sensitivity (validation-selected threshold, test).**

| model                   |   cost_ratio |   selected_threshold |   test_fp |   test_fn |   test_recall |   expected_cost |
|:------------------------|-------------:|---------------------:|----------:|----------:|--------------:|----------------:|
| Logistic Regression     |            2 |               0.6100 |       422 |       758 |        0.4284 |          0.3234 |
| Logistic Regression     |            5 |               0.5000 |      1372 |       496 |        0.6259 |          0.6427 |
| Logistic Regression     |           10 |               0.0300 |      4646 |         2 |        0.9985 |          0.7786 |
| Random Forest           |            2 |               0.5200 |       584 |       642 |        0.5158 |          0.3117 |
| Random Forest           |            5 |               0.3300 |      1843 |       319 |        0.7594 |          0.5737 |
| Random Forest           |           10 |               0.2200 |      3401 |        91 |        0.9314 |          0.7193 |
| Gradient Boosting       |            2 |               0.5800 |       655 |       612 |        0.5385 |          0.3135 |
| Gradient Boosting       |            5 |               0.3700 |      1847 |       312 |        0.7647 |          0.5685 |
| Gradient Boosting       |           10 |               0.2300 |      3396 |        89 |        0.9329 |          0.7152 |
| MLP                     |            2 |               0.3500 |       504 |       690 |        0.4796 |          0.3144 |
| MLP                     |            5 |               0.1600 |      1640 |       366 |        0.7240 |          0.5790 |
| MLP                     |           10 |               0.0800 |      3241 |       111 |        0.9163 |          0.7260 |
| Gradient Boosting (eng) |            2 |               0.6300 |       550 |       663 |        0.5000 |          0.3130 |
| Gradient Boosting (eng) |            5 |               0.3800 |      1746 |       336 |        0.7466 |          0.5717 |
| Gradient Boosting (eng) |           10 |               0.2500 |      2960 |       122 |        0.9080 |          0.6975 |




## 10. Results: Calibration Analysis

The cost-sensitive analysis in Section 9 treats predicted scores as a basis for ranking and thresholding. Lending decisions, however, frequently rely on the predicted probabilities themselves as risk estimates, so this study evaluates probability reliability separately from classification quality. We measure reliability with the Brier score (lower is better) and inspect calibration curves. Probabilities are assessed in three states: as produced by each model (uncalibrated), after Platt scaling, and after isotonic regression, with both recalibration maps fit on the validation set and applied once to the test set.

Table 8 reports test-set Brier scores. The uncalibrated results reveal a clear divergence from the predictive-performance ranking of Section 8. The MLP attains the best uncalibrated Brier score (0.1389) even though its PR-AUC (0.5325) trails the boosted trees, while Gradient Boosting (XGBoost) — the strongest classifier by PR-AUC (0.5503) — is among the worst calibrated raw, at 0.1792. Logistic Regression is the least reliable out of the box (0.2055). In other words, the model that classifies best does not produce the most trustworthy probabilities before recalibration.

Recalibration changes this picture sharply. Platt scaling and isotonic regression both pull the poorly calibrated models toward the others: Gradient Boosting improves from 0.1792 to 0.1368, and Logistic Regression from 0.2055 to 0.1431 (isotonic). Random Forest also improves substantially (0.1630 to 0.1369). The MLP, already well calibrated, barely moves (0.1389 to 0.1381) and gains nothing from Platt scaling (0.1386). After recalibration, Gradient Boosting (XGBoost) holds the best Brier score (0.1368), narrowly ahead of Random Forest (0.1369), so the best classifier becomes the best probability estimator only once its scores are corrected.

| Model | Brier uncal. | Brier Platt | Brier isotonic | Best |
|---|---|---|---|---|
| Gradient Boosting (XGBoost) | 0.1792 | 0.1368 | 0.1372 | **0.1368** |
| Random Forest | 0.1630 | 0.1369 | 0.1373 | 0.1369 |
| MLP | 0.1389 | 0.1386 | 0.1381 | 0.1381 |
| Logistic Regression | 0.2055 | 0.1458 | 0.1431 | 0.1431 |

**Table 8.** Test-set Brier scores before and after calibration (Platt and isotonic maps fit on validation).

![Calibration curves for all models](../figures/fig08_calibration.png)

**Figure 8.** Reliability (calibration) curves on the test set.

![Gradient Boosting recalibration](../figures/fig08b_calibration_gbm.png)

**Figure 8b.** Gradient Boosting (XGBoost) before and after recalibration.

These results support a single conclusion: classification quality and probability reliability are distinct model properties. A model can rank cases well yet emit miscalibrated probabilities, and a simple, validation-fit recalibration step can close that gap without retraining. For credit-risk use, where probabilities feed thresholds and risk judgments, calibration must be checked and corrected rather than assumed from strong PR-AUC or ROC-AUC.



## 11. Results: Interpretability Analysis

Beyond predictive and decision-relevant performance, a practically useful credit-risk model should rely on signals that align with domain intuition. This study assesses interpretability through three complementary views: Logistic Regression coefficients, tree-based feature importance for the Gradient Boosting (XGBoost) model, and SHAP value summaries. Table 9 aggregates the resulting evidence.

**Table 9. Interpretability summary.**

| model               | top_feature   | top_group        | interpretation      | consistent_with_eda                     |
|:--------------------|:--------------|:-----------------|:--------------------|:----------------------------------------|
| Logistic Regression | PAY_0         | Repayment status | linear weight       | yes - recent repayment status dominates |
| Random Forest       | PAY_0         | Repayment status | impurity importance | yes - PAY_0 / repayment first           |
| Gradient Boosting   | PAY_0         | Repayment status | impurity importance | yes - PAY_0 / repayment first           |


A consistent picture emerges across model families: recent repayment behaviour dominates. Grouping the Gradient Boosting (XGBoost) importances by feature category shows that repayment-status variables account for 63.6% of total importance, far exceeding demographic features (13.1%), payment amounts (12.3%), bill amounts (8.5%), and credit limit (2.5%). Figure 9 visualises this group breakdown. The single most important predictor is the same across all three structured models: PAY_0, the most recent repayment-status indicator, is the top-ranked feature for Logistic Regression, Random Forest, and Gradient Boosting (XGBoost). For Logistic Regression the PAY_0 coefficient is +0.60, the largest positive weight in the model (Figure 9a), meaning that more severe recent delinquency raises the predicted default probability in an interpretable, monotone direction.

![Figure 9: Gradient Boosting (XGBoost) feature importance](../figures/fig09_gbm_importance.png)

![Figure 9a: Logistic Regression coefficients](../figures/fig09a_logreg_coefficients.png)

Two independent checks corroborate this dominance rather than relying on a single importance definition. Permutation importance for the base Gradient Boosting (XGBoost) model again places PAY_0 first, ahead of BILL_AMT1 and LIMIT_BAL. The SHAP TreeExplainer summary (Figure 10) confirms PAY_0 as the strongest driver of individual predictions, with higher repayment-status codes pushing predictions toward default. The convergence of split-based importance, permutation importance, SHAP, and the linear coefficient on the same variable indicates that the ranking is consistent across importance definitions rather than specific to one metric.

![Figure 10: SHAP summary for the Gradient Boosting (XGBoost) model](../figures/fig10_shap_summary.png)

The engineered features are also informative when they do enter the model. Among the engineered set, the most useful in the Gradient Boosting (XGBoost) model are eng_pay_max (importance 0.239), eng_n_delayed (0.182), and eng_repeated_delay (0.114) — all compact summaries of repayment delinquency. This reinforces the earlier finding (Section 8) that the engineered features mainly re-express the repayment signal that the boosted trees already partly infer from the raw PAY_* columns, which helps explain why their performance gain is modest for tree models while larger for the linear model.

Crucially, these interpretability findings agree with the exploratory analysis (Section 4), where default rates rose sharply once PAY_0 indicated a delay of one month or more, and behavioural delay flags separated risk strongly. The models therefore appear to rely on plausible credit-risk signals. Interpretability supports trust in model behaviour, but as the cross-lens results show, it does not by itself identify the best-performing model.



## 12. TabNet Extension

Beyond the core model families, this study tests TabNet, a specialised attentive neural architecture designed for tabular data, to check whether a modern deep-learning model can outperform boosted trees on structured credit-risk data. TabNet is reported as an extension rather than a core analysis model: it is trained only on the base feature set and evaluated under the standard predictive lens, with its results summarised in Table 10 alongside the other models.

Training was inexpensive but unremarkable. TabNet trained in 210 seconds on CPU and early-stopped at epoch 96, with the best validation epoch at 76 and a best validation ROC-AUC of 0.781. On the held-out test set it reaches a PR-AUC of 0.5239 and a ROC-AUC of 0.7634. These numbers place TabNet at the back of the field. Its PR-AUC of 0.5239 sits below Gradient Boosting (XGBoost) at 0.5503 base and 0.5597 engineered, and below Random Forest at 0.5487, while its ROC-AUC of 0.7634 is marginally below MLP at 0.7655 base. TabNet's recall at threshold 0.5 (0.5633) is in fact higher than the MLP (0.3831) and Random Forest (0.5332), and its accuracy is 0.7681, but it improves on none of the decision-relevant ranking or cost metrics (PR-AUC, ROC-AUC).

This study frames the result as an informative negative rather than a failure. A purpose-built attentive neural network does not beat conventional boosted trees, or even Random Forest, on this dataset. The finding is consistent with a wider pattern: tree ensembles remain strong defaults for moderate-sized structured tabular problems where the dominant signal is concentrated in a few repayment-status features. It is also consistent with the engineered-feature evidence elsewhere in this paper, where the boosted trees already capture much of the available structure. We do not claim TabNet is inherently weaker; within the limited tuning budget of a class project it simply offers no practical advantage here, which is the relevant conclusion for this relative-cost evaluation. TabNet is therefore retained as a documented extension, not as a recommended model.

**Table 10. Extension results: TabNet vs. core models (test).**

| model               | feature_set   |   accuracy |   recall |     f1 |   roc_auc |   pr_auc |   brier |
|:--------------------|:--------------|-----------:|---------:|-------:|----------:|---------:|--------:|
| Gradient Boosting   | Base          |     0.7540 |   0.6176 | 0.5263 |    0.7713 |   0.5503 |  0.1792 |
| Random Forest       | Base          |     0.7888 |   0.5332 | 0.5276 |    0.7722 |   0.5487 |  0.1630 |
| MLP                 | Base          |     0.8133 |   0.3831 | 0.4759 |    0.7655 |   0.5325 |  0.1389 |
| TabNet              | Base          |     0.7681 |   0.5633 | 0.5180 |    0.7634 |   0.5239 |  0.1806 |
| Logistic Regression | Base          |     0.6883 |   0.6259 | 0.4705 |    0.7179 |   0.5027 |  0.2055 |




## 13. Discussion

The central finding of this study is that the "best" model for loan default prediction depends on the evaluation lens: the model ranking genuinely changes as the evaluation criterion changes. A naive accuracy ranking crowns the MLP, which attains the highest test accuracy (0.8133) of any model. Yet that same model has the lowest recall of any trained model (0.383): it buys accuracy by under-predicting the minority default class, leaving most defaulters undetected. Because the data are imbalanced (22.13% default) and the Majority baseline alone reaches 0.7787 accuracy with zero recall, accuracy is exactly the wrong lens for a setting where a missed default is the costly error. This directly supports the thesis: single-metric, accuracy-driven selection misleads.

On the decision-relevant lenses, the winner changes. Gradient Boosting (XGBoost) wins on PR-AUC (0.5503 base, 0.5597 with engineered features), on expected cost at the primary 5:1 ratio (test cost 0.5685, the lowest of any model), and on recalibrated Brier (0.1368). At the 5:1 and 10:1 ratios the boosted trees keep the lowest expected cost (Random Forest edges them only at the mildest 2:1 ratio, 0.3117 versus 0.3135), so the preference for Gradient Boosting is robust where missed defaults are penalised most rather than an artefact of one ratio. The specialised neural model does not overturn this: TabNet's PR-AUC (0.5239) sits below both Gradient Boosting and Random Forest (0.5487), an informative negative result that boosted trees remain the strong choice for this structured credit-risk data.

Threshold tuning materially changes decision performance, and disproportionately so for the model that looked best under accuracy. Tuning the MLP threshold down to 0.16 cuts its expected cost by 21.0% (recall 0.383 to 0.724), by far the largest benefit, because at 0.5 it was badly miscalibrated for the asymmetric objective. Gradient Boosting, already near its optimum, improves only 2.7%, and the class-weighted Logistic Regression sits at its optimum already (0.0% change). This confirms that the default 0.5 threshold is inappropriate under asymmetric error costs, and that conclusions drawn at 0.5 can invert once decisions are treated as cost-bearing.

Calibration is a separate quality from classification. The MLP has the best uncalibrated Brier (0.1389) despite a lower PR-AUC, whereas Gradient Boosting has poor uncalibrated probabilities (0.1792) despite the best ranking performance. After recalibration on validation data, Gradient Boosting becomes the best probability estimator (0.1368). The best classifier is therefore not automatically the best probability estimator until recalibrated, so probability reliability must be judged on its own.

Engineered features behave as expected from domain reasoning: they help the linear model most. Logistic Regression gains the largest PR-AUC improvement (+0.0100) and Gradient Boosting a comparable +0.0094, while the MLP is slightly hurt (-0.0027). Explicit features such as eng_pay_max (importance 0.239) make patterns available to the linear model that the trees already infer. Interpretability favours Logistic Regression, whose top coefficient is PAY_0 (+0.60), consistent with the EDA jump in default rate from 12.8% to 75.8% as recent delay grows and with Gradient Boosting attributing 63.6% of importance to repayment status. Models thus rely on plausible signals, but interpretability alone does not crown a winner. Taken together, model choice tracks the decision objective, not any one number.



## 14. Limitations

Several limitations bound the scope and generality of this study. First, all results rest on a single dataset, the UCI *Default of Credit Card Clients* (29,965 rows after dropping 35 exact-duplicate rows, default rate 22.13%). Conclusions about which model family is most useful, and which evaluation lens changes the ranking, may not transfer to other portfolios, lending products, or time periods, and were not validated on external data.

Second, the cost analysis is relative rather than institution-specific. The expected-cost model uses illustrative false-negative to false-positive ratios (primary 5:1, sensitivity 2:1, 5:1, 10:1) rather than monetary loss-given-default or true profit and loss, because the dataset does not provide exact lending outcomes. The cost-minimising thresholds reported here (for example Gradient Boosting at 0.37, MLP at 0.16) depend directly on the assumed ratio: as the ratio rises from 2:1 to 10:1, thresholds fall and recall climbs sharply, so any operational threshold would need recalibration to a real cost structure.

Third, the hyperparameter budget was limited, and deeper models likely suffered most. The MLP and TabNet were not tuned as extensively as boosted trees; TabNet (test PR-AUC 0.5239) trailed Gradient Boosting (XGBoost) and Random Forest, but this study cannot rule out that more tuning would narrow that gap. The conclusion is therefore that deep models did not beat boosted trees *under this budget*, not in principle.

Fourth, the interpretability analysis (group importance, coefficients, and SHAP, all confirming PAY_0 as dominant) checks only whether models rely on plausible credit-risk signals. It is not a fairness, bias, or regulatory compliance audit; demographic variables such as SEX and EDUCATION were used as predictors without disparate-impact testing. As a class-project, relative-cost evaluation on one dataset, the findings should be read as a comparative framework rather than evidence of production or regulatory readiness.



## 15. Conclusion

This study set out to test a single thesis: that loan default prediction must be evaluated beyond accuracy. On the UCI Default of Credit Card Clients data (29,965 rows after dropping 35 duplicates, 22.13% default rate), accuracy alone proves actively misleading. The MLP attains the highest accuracy (0.8133) yet recovers only 38.3% of defaulters (recall 0.3831), earning its lead by under-predicting the very minority class that matters, while the Majority baseline reaches 0.7787 accuracy with zero recall. Practical evaluation lenses therefore change the conclusions: the model ranking genuinely shifts as the criterion changes.

Across the decision-relevant lenses, Gradient Boosting (XGBoost) is the most useful model overall: it wins on PR-AUC (0.5597 with engineered features), on expected cost at the primary 5:1 ratio (0.5685 for the base model, the lowest of any configuration), and on recalibrated Brier score (0.1368). It is lowest-cost at the 5:1 and 10:1 ratios (Random Forest edges it only at the mildest 2:1). Yet the "best" model is genuinely lens-dependent. The MLP wins on accuracy and on uncalibrated Brier (0.1389), and Logistic Regression wins on interpretability. Each practical factor matters independently: threshold tuning cuts expected cost by up to 21.0% (MLP), cost assumptions shift the optimal threshold and recall, recalibration turns the best classifier into the best probability estimator, and interpretability confirms models rely on plausible signals led by PAY_0 and repayment-status features (63.6% of GBM importance).

These results are illustrative of one dataset under a relative-cost model, not a production or regulatory verdict. Their broader lesson holds regardless: model selection for credit-risk prediction depends on the decision context, not on any single predictive metric.




---


## Author Contributions (Görev Dağılımı)

The project was carried out by four contributors with a balanced division of work aligned to the pipeline stages and the presentation sections.

| Contributor | Role in the project | Code / notebooks | Paper sections |
|---|---|---|---|
| **[İsim 1]** | Data acquisition & cleaning, stratified split, exploratory data analysis and visualisation | `src/data.py`, `src/plotting.py`, `notebooks/01` | 1, 3, 4 |
| **[İsim 2]** | Feature engineering (22 interpretable features), leakage-safe preprocessing, shared training/evaluation harness | `src/features.py`, `src/preprocessing.py`, `src/experiment.py` | 5, 6, 7 |
| **[İsim 3]** | Model training (baseline, Logistic Regression, Random Forest, XGBoost, MLP), standard-metric comparison, cost-sensitive threshold analysis | `src/models.py`, `src/metrics.py`, `src/thresholding.py`, `notebooks/02–04` | 8, 9 |
| **[İsim 4]** | Calibration analysis, interpretability & SHAP, TabNet extension, final aggregation and report writing | `notebooks/05–08`, this manuscript | 10, 11, 12, 13, 14, 15 |

All authors reviewed the final results and the manuscript; the evaluation protocol, splits, and seed (42) were shared so that every contributor's results are reproducible from the same pipeline.

---

## References

1. Yeh, I-C., & Lien, C-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480.
2. UCI Machine Learning Repository. *Default of Credit Card Clients Data Set* (ID 350). University of California, Irvine, School of Information and Computer Sciences.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
5. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems*, 30.
6. Arik, S. Ö., & Pfister, T. (2021). TabNet: Attentive Interpretable Tabular Learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 35(8), 6679–6687.
7. Elkan, C. (2001). The Foundations of Cost-Sensitive Learning. *Proceedings of the 17th International Joint Conference on Artificial Intelligence*, 973–978.
8. Platt, J. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. *Advances in Large Margin Classifiers*, 61–74.
9. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.
10. Lundberg, S. M., & Lee, S-I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*, 30.
11. Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1), 1–3.
12. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432.
