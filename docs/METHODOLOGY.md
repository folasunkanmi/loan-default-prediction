# Methodology

**Version:** 1.2.1

## Research problem

Estimate the probability that a personal loan will default, using a publicly available curated sample of historical Lending Club loans, under a reproducible train / validation / test protocol that prevents leakage and keeps the test set untouched until final evaluation.

## Protocol (summary)

1. Load and validate the curated sample; build the binary target from `outcome` only.
2. Exclude `borrower_score`.
3. Stratified split into train / validation / test (seed fixed).
4. Fit preprocessing **only** on training data within a pipeline.
5. Train candidate models (Logistic Regression, Random Forest, XGBoost, LightGBM).
6. Select the champion on **validation PR-AUC** only.
7. Select the decision threshold on **validation F1** (default class) only.
8. Evaluate the champion **once** on the held-out test set.
9. Persist pipeline, threshold, schema, and provenance in the joblib artefact.

Experiment dates, split sizes, and measured metrics are recorded in `reports/model_comparison.json` and the Phase-1 evaluation report. Those historical evaluation records are not rewritten by software version alignment.

## Leakage controls

- No fitting of preprocessors or models on validation or test data.
- Threshold and model selection never use the test partition.
- Feature exclusion rules applied consistently at train and score time.

## Limitations of the methodology on this sample

The balanced curated sample does not represent real default base rates; external validity to production lending is not claimed.
