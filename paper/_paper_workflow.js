export const meta = {
  name: 'draft-credit-default-paper',
  description: 'Draft the 15 sections of the Beyond-Accuracy loan-default paper in parallel, grounded in verified results',
  phases: [{ title: 'Draft', detail: 'one agent per paper section, grounded in paper/_facts.md' }],
}

const FACTS_PATH = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/paper/_facts.md'
const OUTLINE = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/design/paper_outline_v1.md'
const ARGS_DOC = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/design/paper_argument_plan.md'

const CORE = `
CORE NUMBERS (test set unless noted) — cite EXACTLY, never invent:
- Dataset: UCI Default of Credit Card Clients; 30,000 raw rows; 29,965 after dropping 35 exact duplicates; 0 missing; default rate 22.13% (6,630/29,965). Stratified 60/20/20 = train 17,979 / val 5,993 / test 5,993, each 22.13% default.
- Repayment-status cols: PAY_0 (most recent), PAY_2..PAY_6 (older); no PAY_1 (dataset quirk). Boosting backend = XGBoost.
- Base = 23 predictors; Engineered adds 22 interpretable features (repayment/bill/payment summaries, utilisation & payment-to-bill ratios, behavioural flags).
- EDA: default rate by PAY_0 jumps 12.8% (code 0) -> 34.0% (1 month late) -> 69.1% (2) -> 75.8% (3). any_delay flag 11.7% vs 42.8%; repeated_delay 15.0% vs 52.8%. BILL_AMT1..6 mean pairwise corr 0.886.
- Standard test metrics (acc / recall / ROC-AUC / PR-AUC / Brier):
  Majority base: 0.7787 / 0.000 / 0.5000 / 0.2213 / 0.1723
  Logistic Regression base: 0.6883 / 0.6259 / 0.7179 / 0.5027 / 0.2055 ; eng: 0.7490 / 0.6033 / 0.7554 / 0.5128 / 0.1916
  Random Forest base: 0.7888 / 0.5332 / 0.7722 / 0.5487 / 0.1630 ; eng: 0.7944 / 0.5302 / 0.7742 / 0.5518 / 0.1575
  Gradient Boosting base: 0.7540 / 0.6176 / 0.7713 / 0.5503 / 0.1792 ; eng: 0.7500 / 0.6373 / 0.7770 / 0.5597 / 0.1778
  MLP base: 0.8133 / 0.3831 / 0.7655 / 0.5325 / 0.1389 ; eng: 0.8129 / 0.3484 / 0.7661 / 0.5298 / 0.1394
  TabNet base: 0.7681 / 0.5633 / 0.7634 / 0.5239 / 0.1806
- Engineered PR-AUC gain (eng - base): LogReg +0.0100, GBM +0.0094, RF +0.0031, MLP -0.0027.
- Cost model: FN=missed default (cost C_FN), FP=false alarm (C_FP); Expected Cost=(FN*C_FN+FP*C_FP)/N. Primary 5:1; sensitivity 2:1/5:1/10:1. Thresholds tuned on validation, applied once to test.
- Threshold @5:1 (test cost@0.5 -> opt thr -> test cost@opt, recall@opt, % cut):
  LogReg 0.6427 -> 0.50 -> 0.6427, 0.6259, 0.0% ; RandomForest 0.6244 -> 0.33 -> 0.5737, 0.7594, 8.1% ;
  GradientBoosting 0.5843 -> 0.37 -> 0.5685 (LOWEST), 0.7647, 2.7% ; MLP 0.7327 -> 0.16 -> 0.5790, 0.7240, 21.0% (largest benefit) ;
  GBM(eng) 0.5710 -> 0.38 -> 0.5717.
- Cost sensitivity: as ratio 2->5->10 thresholds fall, recall rises (LogReg @10:1 thr 0.03, recall 0.9985, 4,646 FP). Boosted trees lowest expected cost at every ratio.
- Calibration Brier (uncal / Platt / isotonic / best): GBM 0.1792/0.1368/0.1372/0.1368 ; RF 0.1630/0.1369/0.1373/0.1369 ; MLP 0.1389/0.1386/0.1381/0.1381 ; LogReg 0.2055/0.1458/0.1431/0.1431. MLP best UNCALIBRATED Brier; after recalibration GBM best.
- Interpretability: GBM importance by group = Repayment status 63.6%, Demographic 13.1%, Payment 12.3%, Bill 8.5%, Credit limit 2.5%. Top feature for LogReg/RF/GBM = PAY_0 (LogReg coef +0.60). Best engineered: eng_pay_max 0.239, eng_n_delayed 0.182, eng_repeated_delay 0.114. SHAP confirms PAY_0.
- Lens winners: accuracy -> MLP ; PR-AUC -> Gradient Boosting ; expected cost @5:1 -> Gradient Boosting ; Brier uncalibrated -> MLP ; Brier recalibrated -> Gradient Boosting ; interpretability -> Logistic Regression. ranking_changes_across_lenses = True.
`

const HEADER = `You are drafting ONE section of a class research paper:
"Beyond Accuracy: Practical Evaluation of Machine Learning Models for Loan Default Prediction".

Use the Read tool to read these BEFORE writing (ground truth):
- ${FACTS_PATH}   (every real number — cite ONLY these)
- ${OUTLINE}      (section scope)
- ${ARGS_DOC}     (the argument each section supports)

${CORE}

STYLE & RULES (strict):
- Output RAW GitHub-flavored Markdown for ONLY your section. No surrounding code fences, no abstract, no references list.
- Begin with exactly one heading: "## <N>. <Title>" using the number/title I give you.
- Cite numbers exactly as above/_facts.md. NEVER fabricate a number, citation, or result.
- Model names exactly: Majority baseline, Logistic Regression, Random Forest, Gradient Boosting (XGBoost), MLP, TabNet.
- Academic but readable; present tense for results, past tense for what was done. No first-person "I"; use "we"/"this study".
- Do not restate content that belongs to other sections; stay in scope.
- This is a relative-cost evaluation study on ONE dataset for a class paper — do not overclaim production/regulatory readiness.`

const SECTIONS = [
  { id: 1, title: 'Introduction', words: 350, spec:
    `Motivate loan default prediction as a decision problem with asymmetric error costs and class imbalance. State that accuracy alone misleads. End with the research question (from the outline). Mention the four evaluation lenses (predictive performance, cost-sensitive thresholds, calibration, interpretability) and the model families compared. No figures.` },
  { id: 2, title: 'Background and Motivation', words: 350, spec:
    `Frame binary default classification, positive class = default, why FN (missed default) is costlier than FP. Probabilities vs labels. Note tree-based models tend to excel on tabular data but neural models (MLP/TabNet) are worth testing. Introduce the conceptual cost matrix in prose. No figures.` },
  { id: 3, title: 'Dataset Description', words: 380, spec:
    `Describe the UCI dataset: feature groups (credit limit, demographics, repayment status PAY_0/PAY_2..6, bill amounts, payment amounts), target = default next month. Report 30,000 raw -> 29,965 rows (35 duplicates dropped), 0 missing, EDUCATION/MARRIAGE recoding, 22.13% default, and the 60/20/20 stratified split sizes. Reference Table 1 (split summary) and Table 2 (feature groups). Embed Figure 1: ![Figure 1: Class distribution](../figures/fig01_class_distribution.png)` },
  { id: 4, title: 'Exploratory Data Analysis', words: 450, spec:
    `Report: class imbalance implication; default rate by PAY_0 (12.8% at 0 -> 34.0%/69.1%/75.8% as delay grows); weak demographic signal; engineered risk-flag separation (any_delay 11.7% vs 42.8%, repeated_delay 15.0% vs 52.8%); bill redundancy (mean corr 0.886) motivating summaries; recent vs old delay both elevated. Connect to modelling hypotheses (nonlinear thresholds favor trees). Embed Figure 2 (../figures/fig02_default_rate_by_repayment_status.png) and Figure 3 (../figures/fig03_default_rate_by_eng_flags.png).` },
  { id: 5, title: 'Feature Engineering', words: 380, spec:
    `Explain the 22 interpretable engineered features by group (repayment-history summaries, bill/payment summaries, utilisation ratios, payment-to-bill ratios, behavioural flags), all leakage-free (pre-outcome only), ratios safe-divided & clipped. Note the base-vs-engineered comparison is a planned experimental condition (results later). Reference Table 3 (engineered definitions).` },
  { id: 6, title: 'Methodology', words: 480, spec:
    `Describe: binary target; stratified 60/20/20; leakage-safe preprocessing fit only on train (StandardScaler for Logistic Regression/MLP/TabNet, passthrough numeric + one-hot categoricals for trees); class imbalance via class weights (and scale_pos_weight for XGBoost) plus threshold tuning, not resampling; small validation-selected hyperparameter grids (no test tuning); the six model families and their roles. Mention reproducibility (fixed seed 42). No figures.` },
  { id: 7, title: 'Evaluation Design', words: 430, spec:
    `Define the four lenses. Standard metrics (accuracy/precision/recall/F1/ROC-AUC/PR-AUC) with PR-AUC & recall emphasised due to imbalance. The relative cost model and expected-cost formula; primary 5:1, sensitivity 2:1/5:1/10:1; thresholds chosen on validation and applied once to test. Calibration via Brier + curves + Platt/isotonic. Interpretability via coefficients, tree importance, permutation importance, SHAP. Present the cost matrix. No figures.` },
  { id: 8, title: 'Results: Standard Predictive Performance', words: 520, spec:
    `Report Table 5 (standard comparison) and Table 4 (base vs engineered). Majority baseline ~78% accuracy but 0 recall (accuracy trap). Gradient Boosting (XGBoost)+engineered best PR-AUC 0.5597 & ROC-AUC 0.7770; RF essentially ties on ROC-AUC; MLP highest accuracy 0.8133 but lowest recall 0.3831. Engineered gains (LogReg +0.0100 largest, GBM +0.0094, RF +0.0031, MLP -0.0027): explicit domain features help the linear model most. Embed Figure 4 (../figures/fig04_roc_curves.png), Figure 5 (../figures/fig05_pr_curves.png); reference confusion-matrix figures fig_cm_majority and fig_cm_logreg.` },
  { id: 9, title: 'Results: Cost-Sensitive Threshold Analysis', words: 520, spec:
    `Report Table 6 (threshold selection) and Table 7 (cost sensitivity). Default 0.5 is rarely optimal: optimal thresholds 0.33-0.38 for trees, 0.16 for MLP. MLP gains most (21.0% cost cut, recall 0.383->0.724); class-weighted Logistic Regression already near optimum at 0.50 (0% cut). Lowest expected cost @5:1 = Gradient Boosting base (0.5685). Cost-ratio sweep: thresholds fall and recall rises as FN cost grows (LogReg @10:1 thr 0.03, recall 0.9985, 4,646 FP); boosted trees keep lowest cost at all ratios. Embed Figure 6 (../figures/fig06_threshold_cost.png) and Figure 7 (../figures/fig07_cost_ratio.png).` },
  { id: 10, title: 'Results: Calibration Analysis', words: 430, spec:
    `Report Table 8. Key divergence: MLP has the best UNCALIBRATED Brier (0.1389) despite lower PR-AUC, while Gradient Boosting (best classifier) is poorly calibrated raw (0.1792); Platt/isotonic (fit on validation) sharply improve GBM (->0.1368) and Logistic Regression (0.2055->0.1431). After recalibration GBM is best Brier. Conclusion: classification quality and probability reliability are distinct. Embed Figure 8 (../figures/fig08_calibration.png) and Figure 8b (../figures/fig08b_calibration_gbm.png).` },
  { id: 11, title: 'Results: Interpretability Analysis', words: 430, spec:
    `Report Table 9. GBM importance by group: Repayment status 63.6%, Demographic 13.1%, Payment 12.3%, Bill 8.5%, Credit limit 2.5%. PAY_0 is the top feature for Logistic Regression (coef +0.60), Random Forest, and Gradient Boosting. Most useful engineered features: eng_pay_max (0.239), eng_n_delayed (0.182), eng_repeated_delay (0.114). Permutation importance and SHAP confirm PAY_0 dominance — consistent with EDA. Embed Figure 9 (../figures/fig09_gbm_importance.png) and Figure 10 SHAP (../figures/fig10_shap_summary.png); reference fig09a (LogReg coefficients).` },
  { id: 12, title: 'TabNet Extension', words: 320, spec:
    `Report TabNet as an extension (not core). Trained 210s on CPU, early-stopped epoch 96 (best 76, val AUC 0.781). Test PR-AUC 0.5239, ROC-AUC 0.7634 — below XGBoost (0.5503/0.5597 eng) and Random Forest (0.5487), comparable-to-slightly-below MLP. Frame as an informative negative: specialised attentive neural architecture does not beat boosted trees on this structured dataset. Reference Table 10.` },
  { id: 13, title: 'Discussion', words: 520, spec:
    `Synthesize across lenses using the lens-winners result (ranking_changes_across_lenses = True): a naive accuracy ranking crowns MLP (0.8133 acc / 0.383 recall), but on decision-relevant lenses (PR-AUC, expected cost @5:1, recalibrated Brier) Gradient Boosting (XGBoost) wins; MLP has best uncalibrated probabilities; Logistic Regression is the most interpretable and benefits most from engineered features. Threshold tuning matters (esp. MLP). Calibration is a separate quality. Boosted trees beat the neural models. Tie each back to the thesis that model choice depends on the decision objective. No figures.` },
  { id: 14, title: 'Limitations', words: 300, spec:
    `One dataset; relative (not institution-specific) costs; no real profit/loss; limited hyperparameter budget; 35 duplicate rows dropped; deep models (MLP/TabNet) may need more tuning; interpretability is not a fairness/regulatory audit; thresholds depend on the assumed cost ratio. No figures.` },
  { id: 15, title: 'Conclusion', words: 260, spec:
    `Restate: default prediction must be evaluated beyond accuracy; practical lenses change conclusions; XGBoost is the most useful overall here but the "best" model is lens-dependent; threshold, cost assumptions, calibration, and interpretability all matter. End emphasising model selection depends on the decision context, not a single metric. No figures.` },
]

phase('Draft')
const drafted = await parallel(SECTIONS.map(s => () =>
  agent(
    `${HEADER}\n\nWrite section ${s.id}: "${s.title}". Target ~${s.words} words.\nSection-specific guidance:\n${s.spec}`,
    { label: `sec${s.id}:${s.title}`, phase: 'Draft',
      schema: {
        type: 'object',
        additionalProperties: false,
        required: ['id', 'markdown'],
        properties: {
          id: { type: 'integer' },
          markdown: { type: 'string', description: 'Raw markdown for this section, starting with the ## heading' },
        },
      } }
  ).then(r => ({ id: s.id, title: s.title, markdown: r.markdown }))
))

const ok = drafted.filter(Boolean).sort((a, b) => a.id - b.id)
log(`drafted ${ok.length}/${SECTIONS.length} sections`)
return ok
