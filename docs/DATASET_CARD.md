# Dataset Card — Lending Club Curated Sample

**Software version:** 1.2.0  
**Primary file in repo:** `data/raw/loan_data_lc.csv` (and `.csv.gz`)

## Dataset summary

| Field | Value |
|-------|--------|
| Name | Lending Club loan data (cleaned sample) |
| Origin | Derived from public Lending Club data releases; distributed with *Practical Statistics for Data Scientists* |
| Upstream URL | https://github.com/gedeck/practical-statistics-for-data-scientists/raw/master/data/loan_data.csv.gz |
| Rows | 45,342 |
| Classes | Exactly balanced: 22,671 `default`, 22,671 `paid off` |
| Task | Binary classification (Probability of Default) |
| Licence / redistribution | Public educational sample accompanying a published book; attribution required. Users must respect any additional terms of the original Lending Club data releases and the Gedeck repository. |

## Motivation

Provide a reproducible, publicly available loan-level sample for teaching and research on credit-risk modelling, preprocessing, and explainability—without requiring proprietary bank data.

## Composition

### Features used by this project (real schema)

**Numeric:** `loan_amnt`, `annual_inc`, `dti`, `payment_inc_ratio`, `revol_bal`, `revol_util`, `open_acc`, `grade`, `emp_length`  
**Categorical:** `term`, `purpose`, `home_ownership`, `delinq_2yrs_zero`, `pub_rec_zero`  
**Target:** `default` (constructed from `outcome`)

**Explicitly excluded:** `borrower_score` (issuer-derived score; point-in-time availability unclear; risk of target leakage).

### Target construction

```text
outcome "default"  → 1
outcome "paid off" → 0
```

Only these two labels are accepted; any other value raises a validation error.

## Collection and preprocessing notes

- The sample is **already cleaned and balanced** upstream.
- This repository validates schema, constructs the binary target, records SHA-256 of the source file, and fits all preprocessing **only** on the training partition.
- No additional sample-weighting or population re-weighting is applied.

## Recommended uses

- Teaching end-to-end supervised learning pipelines.
- Comparing linear vs tree-based classifiers under a proper train/validation/test protocol.
- Demonstrating SHAP explanations on a tabular credit dataset.

## Limitations and biases

- **Selection / curation bias:** The 50 % default rate is artificial. Real consumer-loan portfolios typically exhibit much lower default rates; metrics here are not transferable.
- **Temporal and geographic scope:** Historical US Lending Club loans; not representative of other markets or later economic regimes.
- **Missing protected attributes:** Race, gender, age, etc., are not present for fairness analysis.
- **Feature availability:** Some engineered or issuer scores present in full Lending Club dumps are absent or deliberately dropped.

## Maintenance

- Dataset provenance (source URL, SHA-256, row counts, default rate) is written into every training artefact and into `reports/model_comparison.json`.
- Synthetic data generator (`src.data.generate_data`) is provided solely for offline/CI runs when the real file is unavailable; synthetic metrics are clearly labelled and must not be confused with real-data results.

## Citation for the dataset

Please also cite the original source when using the data:

- Gedeck, P., et al. *Practical Statistics for Data Scientists* (data companion).
- Upstream repository: https://github.com/gedeck/practical-statistics-for-data-scientists

See this project’s `CITATION.cff` for citing the software pipeline itself.
