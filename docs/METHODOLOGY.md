# Methodology

**Version:** 1.2.0

## Research problem

Estimate the probability that a personal loan will default, using a publicly available curated sample of historical Lending Club loans, under a reproducible train / validation / test protocol that prevents leakage and keeps the test set untouched until final evaluation.

## Data preparation

1. Load `data/raw/loan_data_lc.csv` (or synthetic fallback).
2. Validate required columns and target labels.
3. Map `outcome` → binary `default` ∈ {0, 1}.
4. Drop `borrower_score`.
5. Record SHA-256 and provenance metadata on the DataFrame.

## Feature engineering and preprocessing

- **Numeric:** median imputation → StandardScaler.
- **Categorical:** most-frequent imputation → OneHotEncoder (`handle_unknown="ignore"`).
- All transformers are fitted exclusively on the training partition and frozen inside the saved pipeline.
- Schema detection automatically switches between real Lending Club and synthetic feature lists.

## Experimental protocol

```text
Full data
  → stratified train/test split (test_size=0.20, seed=42)
  → stratified train/validation split of the remainder (val ≈ 0.20 overall)
```

- **Training set:** fit preprocessing and models; optional SMOTE only if training class ratio < 0.8 (not triggered on the balanced real sample).
- **Validation set:** compute PR-AUC for model selection; search decision threshold that maximises positive-class F1.
- **Test set:** evaluate the single selected model **once** with the validation-chosen threshold. No further tuning.

## Model candidates

| Model | Key hyperparameters |
|-------|---------------------|
| Logistic Regression | `class_weight="balanced"`, `max_iter=1000` |
| Random Forest | 200 trees, `max_depth=12`, `min_samples_leaf=20`, balanced subsample |
| XGBoost | 300 estimators, `max_depth=5`, `learning_rate=0.05`, subsample/colsample 0.8 |
| LightGBM | 300 estimators, `max_depth=5`, `learning_rate=0.05`, `class_weight="balanced"` |

Selection metric: **validation PR-AUC** (more informative than ROC-AUC under class imbalance; here the sample is balanced but the protocol remains general).

## Threshold selection

Grid search over thresholds ∈ [0.15, 0.75] (61 points). Choose the value maximising F1 on the validation predictions. The chosen threshold is stored in the model artefact and used by Streamlit / any future API.

## Evaluation metrics

ROC-AUC, PR-AUC, precision, recall, F1, confusion matrix. Reported for every candidate on validation and for the champion on test. Plots written to `reports/`.

## Reproducibility controls

- Fixed `RANDOM_SEED = 42`.
- Provenance block (dataset checksum, split sizes, library versions, platform, software version) written into both the joblib artefact and `reports/model_comparison.json`.
- Tests assert that the committed artefact threshold matches the report and that `predict_proba` succeeds on a one-row real-schema frame.

## Limitations of the methodology

- No nested cross-validation or extensive hyperparameter search (intentionally kept simple and transparent).
- No probability calibration step.
- No fairness or subgroup analysis.
- Metrics are conditioned on a balanced curated sample and must not be extrapolated to production portfolios.
