# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-12-14

### Added
- Research documentation suite: Model Card, Dataset Card, Methodology, Responsible AI, Reproducibility, API documentation, Zenodo/DOI guide.
- Optional FastAPI prediction service (`api/main.py`) with `/health`, `/predict`, OpenAPI docs, input validation, and structured responses.
- Lightweight prediction logging / monitoring helpers (`src/monitoring/`) writing local JSONL records; clear distinction between implemented logging and production drift/performance monitoring that still requires infrastructure.
- API and monitoring unit/smoke tests.
- CONTRIBUTING.md and SECURITY.md.
- Academic citation formats (APA, IEEE, BibTeX) in README; corrected author metadata in CITATION.cff.

### Changed
- Version bumped to **1.2.0** across settings, CITATION.cff, pyproject, README, and changelog.
- Professional README rewrite for recruiters and researchers (architecture overview, metrics table, API examples, documentation index).
- Merged Stage C CI/artefact-smoke improvements from the reconcile branch into the production line of development.

### Notes
- Core ML protocol (train/val/test, validation-only selection and threshold, real-data artefact) is unchanged from the Phase-1 evaluation.
- No fabricated metrics, DOI, or deployment claims.

## [1.1.3] - 2026-11-23

### Fixed
- Repaired invalid `reports/model_comparison.json` conflict markers that caused CI to fail.
- Validate dataset schema and target values; construct the real-data target only from the documented `outcome` labels.
- Exclude `borrower_score` from training and scoring because its point-in-time availability is unclear and it may encode target information.
- Fit preprocessing on the training data and reuse the saved pipeline for predictions.
- Write the comparison report and test-set ROC/PR and confusion-matrix plots from the reproducible real-data training run.

### Changed
- The real evaluation explicitly describes its input as a balanced curated sample and disclaims generalization to real-world Lending Club lending performance.
- Removed unverified performance claims and calibration assertions from documentation.
- Bumped synchronized project metadata to 1.1.3.

## [1.1.2] - 2026-11-23

### Fixed
- GitHub Actions Python 3.10 failures caused by loading a scikit-learn 1.9.1 model artefact under sklearn 1.7.x (latest available on 3.10).

### Changed
- Official minimum Python version is now **3.11** (`requires-python = ">=3.11"`).
- CI matrix: Python 3.11 and 3.12 only.
- `scikit-learn` lower bound raised to `>=1.8.0`.
- Artefact SHAP integration test skips cleanly on incompatible sklearn versions.
- Version strings synchronized; provenance written into artefact and comparison report.
- Added model governance / limitations notes.

## [1.1.1] - 2026-11-23

### Fixed
- SHAP explanations for single-applicant predictions (feature-name alignment, LR approximation labelling, Streamlit path fix).
- Streamlit Cloud `ModuleNotFoundError: No module named 'src'` fixed by adding the repository root to `sys.path`.

### Added
- SHAP and Streamlit import-path regression tests.

## [1.1.0] - 2026-11-22

### Added
- Production Streamlit scoring app for interactive probability-of-default scoring.
- SHAP explainability module and risk-tier thresholds.
- GitHub Actions CI (pytest on push/PR).

### Changed
- Model training pipeline and artefact format for Lending Club + synthetic schemas.
