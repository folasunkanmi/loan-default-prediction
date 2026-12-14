# Dataset Card — Lending Club Curated Sample

**Software version:** 1.2.1  
**Primary file in repo:** `data/raw/loan_data_lc.csv` (and `.csv.gz`)

## Dataset summary

| Item | Value |
|------|--------|
| Name | Curated Lending Club loan sample |
| Origin | Practical Statistics for Data Scientists companion data (Gedeck et al.); derived from public Lending Club releases |
| Rows | 45,342 |
| Defaults / paid off | 22,671 / 22,671 (exactly balanced) |
| Task | Binary default classification |
| Licence / terms | Follow upstream data terms; this repo redistributes a cleaned sample for education/research |

## Target

Constructed from `outcome` ∈ {`default`, `paid off`} → {1, 0}. No other target encoding is used.

## Features (modelling)

Numeric and categorical fields used by the pipeline are listed in `docs/DATA_DICTIONARY.md`. **`borrower_score` is excluded** from training and scoring (unclear point-in-time availability; possible target leakage).

## Provenance

- SHA-256 of the source file is recorded in the model artefact and `reports/model_comparison.json`.
- The sample is **balanced by construction**. It is **not** a random sample of real Lending Club application volumes or default rates.

## Limitations

- Metrics on this sample are **not** estimates of real-world portfolio performance.
- No protected-attribute columns are available for fairness analysis in this sample.
- Synthetic data (`src.data.generate_data`) is for CI/offline only and must not be confused with the real curated sample.

## Citation of the data source

See `CITATION.cff` references and Gedeck et al. companion repository: https://github.com/gedeck/practical-statistics-for-data-scientists
