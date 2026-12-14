# Reproducibility Guide

**Version:** 1.2.0

## Environment

- **Python:** 3.11 or 3.12 (required; scikit-learn ≥ 1.8 does not support 3.10).
- **Core dependencies:** see `pyproject.toml` / `requirements.txt`.
- **Optional:** `pip install -e ".[app]"` for Streamlit; `pip install -e ".[api]"` for FastAPI; `pip install -e ".[dev]"` for tests and linting.

## One-command reproduction of the published experiment

```bash
git clone https://github.com/folasunkanmi/loan-default-prediction.git
cd loan-default-prediction
python -m venv .venv && source .venv/bin/activate   # or Windows equivalent
pip install -r requirements.txt
python scripts/download_data.py                     # or use committed data/raw/
python -m src.models.train                          # regenerates artefact + reports
pytest tests/ -v
```

The training script overwrites `models/best_pipeline.joblib` and `reports/model_comparison.json` with fresh provenance (timestamp, library versions, checksum).

## Verifying the committed artefact without retraining

```bash
pytest tests/test_artifact_smoke.py -v
```

These tests load the committed joblib file, assert the authoritative threshold (≈ 0.33), and run `predict_proba` on a one-row real-schema input.

## Streamlit demo

```bash
pip install -e ".[app]"
streamlit run app/streamlit_app.py
```

Live deployment (when available): see the README badge / link.

## Determinism notes

- Random seed is fixed at 42 for splits and model initialisation.
- Tree-based libraries may still exhibit minor non-determinism across platforms or thread counts; the committed artefact is the reference point for CI and demos.
- Dataset SHA-256 is recorded so any substitution of the raw file is detectable.

## What is intentionally not reproduced automatically

- Extensive hyperparameter grids or nested CV (kept deliberately simple).
- Fairness or calibration analyses (documented as future / external work).
- Live monitoring dashboards (require production traffic).
