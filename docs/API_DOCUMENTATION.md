# API Documentation

**Version:** 1.2.0  
**Status:** Optional local / research service. **Not deployed** as a managed production endpoint by this repository.

## Installation

```bash
pip install -e ".[api]"
uvicorn api.main:app --reload --port 8000
```

Interactive OpenAPI UI: http://127.0.0.1:8000/docs  
ReDoc: http://127.0.0.1:8000/redoc

## Endpoints

### `GET /health`

Returns service status and whether the model artefact loaded successfully.

### `POST /predict`

Scores a single application using the **real Lending Club** feature schema.

**Request body (JSON)** — see `LoanApplication` in `api/main.py`:

| Field | Type | Notes |
|-------|------|-------|
| loan_amnt | float | > 0 |
| annual_inc | float | > 0 |
| dti | float | ≥ 0 |
| payment_inc_ratio | float | ≥ 0 |
| revol_bal | float | ≥ 0 |
| revol_util | float | 0–150 |
| open_acc | float | ≥ 0 |
| grade | float | 1–7 |
| emp_length | float | years |
| term | string | e.g. `"36 months"` |
| purpose | string | e.g. `debt_consolidation` |
| home_ownership | string | e.g. `MORTGAGE` |
| delinq_2yrs_zero | int | 0 or 1 |
| pub_rec_zero | int | 0 or 1 |

**Response fields:** `default_probability`, `decision` (`likely_default` | `likely_pay`), `risk_tier` (`LOW` | `MEDIUM` | `HIGH`), `threshold`, `model_name`, `schema`, `software_version`, `disclaimer`.

### Error handling

- `422` — validation errors (Pydantic) or prediction failure on malformed features.
- `503` — model artefact missing or unloadable.
- `400` — artefact schema is not `real`.

## Tests

```bash
pip install -e ".[api,dev]"
pytest tests/test_api.py -v
```

## Disclaimer

This API is an educational interface to the same model used by the Streamlit app. It is not authenticated, not rate-limited for production traffic, and must not be used for real credit decisions.
