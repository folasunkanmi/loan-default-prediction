# Deployment Guide

**Version:** 1.2.0

## Streamlit Community Cloud (current demo)

The interactive app is deployable from the repository root:

- Entry point: `app/streamlit_app.py`
- Python 3.11+ recommended to match the trained artefact environment
- Dependencies: `requirements.txt` (includes Streamlit)

The live demo URL (when available) is linked from the README. Deployment is managed outside this repository’s CI; treat the public app as a demonstration only.

## Local API

```bash
pip install -e ".[api]"
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

For any shared deployment add authentication, TLS, rate limiting, and structured logging. The repository does **not** currently provide a managed cloud API deployment.

## Model artefact

`models/best_pipeline.joblib` must be present and compatible with scikit-learn ≥ 1.8. Retrain with `python -m src.models.train` if the environment’s library versions change substantially.

## Monitoring

Local prediction logs are written under `logs/predictions/` when the API is used. Production drift detection and delayed performance monitoring require additional infrastructure and outcome labels; see `src/monitoring/prediction_log.py` and `docs/RESPONSIBLE_AI.md`.
