# Project Overview

**Loan Default Prediction & Credit Risk Intelligence** is an educational, research-oriented end-to-end machine learning project that predicts the probability of personal-loan default using a public curated Lending Club sample.

## Goals

1. Demonstrate a **leakage-aware** supervised learning pipeline (train / validation / test).
2. Compare linear and gradient-boosted models under a transparent selection rule (validation PR-AUC).
3. Expose predictions with **SHAP** explanations via Streamlit and an optional FastAPI service.
4. Provide **citable**, reproducible artefacts (model card, dataset card, methodology, CITATION.cff).

## Non-goals

- Production credit underwriting or regulatory certification.
- Claiming that reported metrics generalise to real lending portfolios.
- Automated retraining or full production observability (scaffolding only).

## Repository layout

| Path | Role |
|------|------|
| `src/data/` | Load, validate, synthetic generator |
| `src/features/` | Preprocessing pipelines |
| `src/models/` | Training, selection, artefact I/O |
| `src/evaluation/` | Metrics and plots |
| `src/explainability/` | SHAP helpers |
| `src/monitoring/` | Local prediction logging |
| `app/` | Streamlit UI |
| `api/` | Optional FastAPI service |
| `models/` | Committed champion artefact |
| `reports/` | Metrics JSON and plots |
| `docs/` | Research and governance documentation |
| `tests/` | Unit, integration, artefact smoke, API tests |

## Current production line

Version **1.2.1** builds on the Phase-1 real-data evaluation (v1.1.3) and the Stage C CI/artefact hardening work, adding research documentation, FastAPI, and monitoring scaffolding.
