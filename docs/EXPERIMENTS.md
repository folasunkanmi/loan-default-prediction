# Experiments

**Version:** 1.2.0

## Primary experiment (Phase 1 — real data)

- **Date:** 2026-11-23 (see artefact `trained_at`)
- **Data:** Lending Club curated sample, n = 45,342, balanced classes
- **Split:** stratified 60/20/20, seed 42
- **Candidates:** Logistic Regression, Random Forest, XGBoost, LightGBM
- **Selection:** max validation PR-AUC → **XGBoost**
- **Threshold:** max validation F1 → ≈ 0.33
- **Test (once):** ROC-AUC 0.708, PR-AUC 0.685, F1 0.695

Full machine-readable record: `reports/model_comparison.json`.  
Narrative: `reports/PHASE1_REAL_DATA_EVALUATION_REPORT.md`.

## Protocol invariants

1. Preprocessing fitted on training data only.
2. Model selection and threshold search never see the test set.
3. `borrower_score` never enters features.
4. Provenance (checksum, versions, split sizes) is written on every training run.

## Future experiment ideas (not yet executed)

- Probability calibration (Platt / isotonic) evaluated on validation, reported on test.
- Cost-sensitive thresholds using asymmetric false-positive / false-negative costs.
- Fairness diagnostics if protected attributes become available.
- Temporal validation if origination dates are restored from a fuller dump.

Do not invent results for experiments that have not been run.
