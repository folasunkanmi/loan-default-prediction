# Model Card — Loan Default Prediction

**Software version:** 1.2.1  
**Model artefact:** `models/best_pipeline.joblib`  
**Last trained:** 2026-11-23 (see artefact `trained_at` and `reports/model_comparison.json`)

This model card follows the spirit of Mitchell et al. (2019) *Model Cards for Model Reporting*.

## Model details

| Item | Value |
|------|--------|
| Model type | Binary classifier (Probability of Default) |
| Champion algorithm | XGBoost (`XGBClassifier`) |
| Selection criterion | Highest validation PR-AUC |
| Decision threshold | ≈ 0.33 (maximises positive-class F1 on **validation** only) |
| Preprocessing | Median imputation + StandardScaler (numeric); most-frequent + OneHotEncoder (categorical) |
| Pipeline | `imblearn.pipeline.Pipeline` (preprocessor → classifier) |
| Training library stack | scikit-learn ≥ 1.8, XGBoost ≥ 2.0, joblib |
| Intended use | Educational demonstration and research reproducibility on a **balanced curated** Lending Club sample |

Candidates compared on validation: Logistic Regression, Random Forest, XGBoost, LightGBM.  
See `reports/model_comparison.json` for exact validation and test metrics.

## Intended use and out-of-scope uses

**Intended**

- Educational and portfolio demonstration of an end-to-end credit-risk ML pipeline.
- Research into preprocessing, threshold selection, and explainability on a public curated sample.
- Local or Streamlit interactive scoring for learning purposes.

**Out of scope**

- Production credit underwriting or automated lending decisions.
- Estimation of real-world Lending Club (or any lender) default rates or portfolio risk.
- Regulatory compliance artefacts (ECOA, FCRA, GDPR automated decisions, etc.).
- Fairness certification across protected attributes (not audited in this release).

## Training data

- **Source:** Cleaned Lending Club sample distributed with *Practical Statistics for Data Scientists* (Gedeck et al.), originally derived from public Lending Club releases.
- **Size:** 45,342 loans (exactly balanced: 22,671 default / 22,671 paid off).
- **Target:** Mapped from `outcome` ∈ {`default`, `paid off`} → {1, 0}.
- **Excluded feature:** `borrower_score` (unclear point-in-time availability; potential target leakage).
- **Provenance:** SHA-256 of source file recorded in artefact and report.

This is a **balanced curated sample**, not a representative population sample. Metrics do **not** generalise to real lending portfolios.

## Evaluation data

- Stratified train / validation / test (60 % / 20 % / 20 %, seed = 42).
- Model selection and threshold tuning performed **only** on the validation partition.
- Final metrics reported once on the held-out test partition.

### Test-set performance (champion XGBoost, threshold ≈ 0.33)

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.708 |
| PR-AUC | 0.685 |
| Precision | 0.565 |
| Recall | 0.901 |
| F1 | 0.695 |

Confusion matrix (test): TN 1397, FP 3138, FN 450, TP 4084.  
Full numbers and plots: `reports/model_comparison.json`, `reports/roc_pr_curves_test.png`, `reports/confusion_matrix.png`.

## Ethical considerations and limitations

- **Class balance:** The 50 % default rate is an artefact of curation, not real lending. Precision/recall trade-offs observed here will not match production portfolios.
- **Calibration:** Reliability diagrams / Brier score / ECE are **not** part of the automated report. Probabilities should not be treated as well-calibrated without further analysis.
- **Fairness:** No audit across race, gender, age, or other protected attributes. Do not assume equalised odds or demographic parity.
- **Explainability:** SHAP (TreeExplainer) is provided for the champion model; single-row linear models use a labelled coefficient×value approximation.
- **Human oversight:** Any real-world use would require independent validation, legal review, and human decision-makers. This model is not a substitute for institutional credit assessment.

## Caveats

1. Do not cite the reported metrics as estimates of real-world Lending Club performance.
2. Retrain or recalibrate before any non-demonstration use.
3. The Streamlit app and any future API are educational interfaces only.

## Citation

See root `CITATION.cff` and the repository README.
