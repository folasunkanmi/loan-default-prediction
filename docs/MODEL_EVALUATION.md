# Model Evaluation

**Version:** 1.2.0

## Protocol

| Stage | Purpose |
|-------|---------|
| Training | Fit preprocessor + model |
| Validation | Rank models by PR-AUC; choose decision threshold by F1 |
| Test | Single evaluation of the champion with the frozen threshold |

## Metrics reported

ROC-AUC, PR-AUC, precision, recall, F1, confusion matrix (TN/FP/FN/TP).

Validation results for all four candidates and test results for the champion are stored in `reports/model_comparison.json`. Plots: `reports/roc_pr_curves_test.png`, `reports/confusion_matrix.png`.

## Why PR-AUC for selection

PR-AUC focuses on the positive (default) class and remains informative under class imbalance. The real sample happens to be balanced; the protocol still prefers PR-AUC for generality.

## Threshold policy

The operating threshold maximises F1 on validation predictions. Risk display bands (0.30 / 0.55) are separate UI labels and are **not** the optimised cut-off.

## What is not evaluated here

- Calibration (Brier, ECE, reliability diagrams)
- Fairness / subgroup performance
- Business cost matrices beyond F1
- Out-of-time or out-of-distribution generalisation

See Model Card and Model Governance documents for limitations.
