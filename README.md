# Loan Default Prediction & Credit Risk Intelligence

[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.2.0-green.svg)](CHANGELOG.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25189259.svg)](https://doi.org/10.5281/zenodo.25189259)
[![Citation](https://img.shields.io/badge/cite-CITATION.cff-lightgrey.svg)](CITATION.cff)
[![CI](https://github.com/folasunkanmi/loan-default-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/folasunkanmi/loan-default-prediction/actions/workflows/ci.yml)

**Educational, research-ready machine-learning system for loan-default prediction using a balanced, curated Lending Club sample.**

| Field | Detail |
|-------|--------|
| **Domain** | Banking / FinTech / Credit Risk |
| **Task** | Binary classification (Probability of Default) |
| **Primary data** | Curated Lending Club sample (45,342 loans; balanced classes) |
| **Models** | Logistic Regression · Random Forest · XGBoost · LightGBM |
| **Champion** | XGBoost (selected on validation PR-AUC) |
| **Explainability** | SHAP (TreeExplainer + LinearExplainer / coefficient approximation) |
| **Interfaces** | Streamlit app · optional FastAPI service |
| **Product version** | 1.2.0 (see CHANGELOG) |
| **Citable Zenodo archive** | **v1.2.1** — [doi:10.5281/zenodo.25189259](https://doi.org/10.5281/zenodo.25189259) |

Live Streamlit demo: [loan-default-prediction on Streamlit Community Cloud](https://loan-default-prediction-4xksyzdx2hipxb5x2daza5.streamlit.app/)

---

## Abstract

This repository implements a reproducible demonstration pipeline for **loan default classification**. It loads a cleaned, balanced sample of historical Lending Club loans, fits preprocessing exclusively on training data, compares four classifiers using **validation** data only, selects a decision threshold on validation data, evaluates the champion **once** on a held-out test set, and exposes predictions through Streamlit and an optional FastAPI service. SHAP explanations are available for individual predictions. All claims are grounded in the committed artefact and `reports/model_comparison.json`.

> **Important:** The dataset is a *balanced curated sample* (50 % default). Reported metrics do **not** estimate real-world Lending Club or commercial lending performance. This project is for education, portfolio demonstration, and research reproducibility—not production underwriting.

---

## Key capabilities

- Curated public Lending Club sample with SHA-256 provenance
- End-to-end `sklearn` / `imblearn` pipelines (no train–test leakage)
- Proper Train / Validation / Test protocol (selection & threshold on validation only)
- Comparison of linear and tree-based models using validation PR-AUC
- Threshold tuning for F1 on the default class (validation only)
- SHAP explanations in the Streamlit app
- Schema-aware Streamlit scoring UI with risk tiers
- Optional FastAPI prediction API (`/health`, `/predict`, OpenAPI docs)
- Lightweight prediction logging (local JSONL) for research monitoring
- Synthetic data generator for offline / CI runs
- Automated tests including real artefact smoke tests on Python 3.11 & 3.12
- Research documentation: Model Card, Dataset Card, Methodology, Responsible AI, Reproducibility
- Machine-readable citation (`CITATION.cff`) and Zenodo version DOI

---

## Architecture (high level)

```text
data/raw  →  load + validate  →  train/val/test split
                                      │
                 ┌────────────────────┼────────────────────┐
                 ▼                    ▼                    ▼
            fit preprocess       select model         hold-out test
            + models             + threshold          (once)
                 │                    │                    │
                 └──────────►  joblib artefact  ◄──────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
               Streamlit UI      FastAPI (opt.)    reports + SHAP
```

---

## Technology stack

- Python 3.11–3.12, pandas, NumPy, scikit-learn ≥ 1.8
- XGBoost, LightGBM, imbalanced-learn
- SHAP, Matplotlib, Seaborn, Plotly
- Streamlit (app), FastAPI + Uvicorn + Pydantic (optional API)
- pytest, GitHub Actions CI

---

## Installation

```bash
git clone https://github.com/folasunkanmi/loan-default-prediction.git
cd loan-default-prediction

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
# Optional extras:
# pip install -e ".[app]"          # Streamlit + Plotly (already in requirements)
# pip install -e ".[api]"          # FastAPI stack
# pip install -e ".[dev]"          # pytest, ruff, black, mypy
```

**Supported Python versions: 3.11 and 3.12.**

---

## Quick start

```bash
# Data (committed sample is usually already present)
python scripts/download_data.py

# Train (regenerates artefact + reports with full provenance)
python -m src.models.train

# Streamlit demo
streamlit run app/streamlit_app.py

# Optional API
pip install -e ".[api]"
uvicorn api.main:app --reload --port 8000
# → http://127.0.0.1:8000/docs
```

---

## Dataset

**Primary source:** [cleaned Lending Club sample](https://github.com/gedeck/practical-statistics-for-data-scientists/raw/master/data/loan_data.csv.gz) (45,342 loans; 22,671 defaults / 22,671 paid-off).  
**Synthetic fallback:** `python -m src.data.generate_data` for CI/offline work.

Target is constructed from `outcome` (`default` = 1, `paid off` = 0). `borrower_score` is excluded. Full feature definitions and limitations: [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md).

---

## Model performance (test set, champion XGBoost)

Stratified splits; selection and threshold on **validation only**; final numbers on untouched **test**.

| Metric | Value |
|--------|-------|
| ROC-AUC | 0.708 |
| PR-AUC | 0.685 |
| Precision | 0.565 |
| Recall | 0.901 |
| F1 | 0.695 |
| Decision threshold | ≈ 0.33 |

Source of truth: [`reports/model_comparison.json`](reports/model_comparison.json). Interpretation and caveats: [`reports/PHASE1_REAL_DATA_EVALUATION_REPORT.md`](reports/PHASE1_REAL_DATA_EVALUATION_REPORT.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

---

## API usage (optional)

```bash
curl -s http://127.0.0.1:8000/health | jq

curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amnt": 10000, "annual_inc": 65000, "dti": 18.5,
    "payment_inc_ratio": 0.12, "revol_bal": 4500, "revol_util": 35,
    "open_acc": 8, "grade": 3.0, "emp_length": 5.0,
    "term": "36 months", "purpose": "debt_consolidation",
    "home_ownership": "MORTGAGE", "delinq_2yrs_zero": 1, "pub_rec_zero": 1
  }' | jq
```

Interactive docs: `/docs`. See [`docs/API_DOCUMENTATION.md`](docs/API_DOCUMENTATION.md).

---

## Testing & CI

```bash
pytest tests/ -v
```

GitHub Actions runs pytest on Python 3.11 and 3.12 (including real artefact load + `predict_proba` smoke tests) on pushes to `main` / `reconcile/**` / `production/**` and on pull requests to `main`.

---

## Documentation index

| Document | Purpose |
|----------|---------|
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Model reporting card |
| [docs/DATASET_CARD.md](docs/DATASET_CARD.md) | Dataset card & provenance |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Experimental protocol |
| [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md) | Responsible AI statement |
| [docs/MODEL_GOVERNANCE.md](docs/MODEL_GOVERNANCE.md) | Governance & limitations |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | How to reproduce results |
| [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) | FastAPI reference |
| [docs/ZENODO.md](docs/ZENODO.md) | DOI / archival (version vs concept DOI) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guidelines |
| [SECURITY.md](SECURITY.md) | Security policy |
| [CITATION.cff](CITATION.cff) | Machine-readable citation |

---

## Citation

This software is archived on Zenodo. **Prefer the version-specific DOI** so readers obtain the exact archived snapshot.

| | Identifier |
|---|------------|
| **Version DOI** (tag **v1.2.1**) | [https://doi.org/10.5281/zenodo.25189259](https://doi.org/10.5281/zenodo.25189259) |
| **Concept DOI** (all versions) | [https://doi.org/10.5281/zenodo.25189258](https://doi.org/10.5281/zenodo.25189258) |

**Version note:** GitHub tags `v1.2.0` and `v1.2.1` currently point to the **same commit**. The Zenodo record for DOI `10.5281/zenodo.25189259` is labelled and linked as **v1.2.1**. Do **not** cite that DOI as a v1.2.0-only archive. In-repo product version badges may still show **1.2.0** for the research-ready milestone; the **citable archive version** is **v1.2.1**. See [`docs/ZENODO.md`](docs/ZENODO.md).

**APA**  
Afolayan, F. O. (2026). *Loan Default Prediction & Credit Risk Intelligence* (Version 1.2.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25189259

**IEEE**  
F. O. Afolayan, “Loan Default Prediction & Credit Risk Intelligence,” Version 1.2.1, Zenodo, 2026, doi: 10.5281/zenodo.25189259.

**BibTeX**

```bibtex
@software{afolayan_loan_default_2026,
  author    = {Afolayan, Faruq Olasunkanmi},
  title     = {Loan Default Prediction \& Credit Risk Intelligence},
  version   = {1.2.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25189259},
  url       = {https://doi.org/10.5281/zenodo.25189259},
  license   = {MIT}
}
```

Machine-readable metadata: [`CITATION.cff`](CITATION.cff).

---

## Limitations (summary)

- Balanced curated sample → metrics are not real-world performance estimates.
- No formal calibration or fairness audit in this release.
- Not a substitute for institutional credit assessment or regulatory compliance.
- Monitoring is a local logging scaffold; production drift/performance monitoring requires live infrastructure and outcome labels.
- A Zenodo DOI identifies an archived software snapshot; it does **not** certify model accuracy or lending suitability.

See [`docs/MODEL_GOVERNANCE.md`](docs/MODEL_GOVERNANCE.md) and [`docs/RESPONSIBLE_AI.md`](docs/RESPONSIBLE_AI.md).

---

## License

MIT — see [LICENSE](LICENSE).

---

**Product version 1.2.0 · Citable Zenodo archive v1.2.1 · December 2026**
