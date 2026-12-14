"""API smoke tests. Require optional [api] dependencies."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)

SAMPLE_PAYLOAD = {
    "loan_amnt": 10000.0,
    "annual_inc": 65000.0,
    "dti": 18.5,
    "payment_inc_ratio": 0.12,
    "revol_bal": 4500.0,
    "revol_util": 35.0,
    "open_acc": 8,
    "grade": 3.0,
    "emp_length": 5.0,
    "term": "36 months",
    "purpose": "debt_consolidation",
    "home_ownership": "MORTGAGE",
    "delinq_2yrs_zero": 1,
    "pub_rec_zero": 1,
}


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "loan-default-prediction"
    assert "version" in body


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"ok", "degraded"}
    assert "software_version" in body


def test_predict_real_schema():
    r = client.post("/predict", json=SAMPLE_PAYLOAD)
    # May be 503 if artefact missing in some environments; otherwise 200
    if r.status_code == 503:
        pytest.skip("Model artefact not available in this environment")
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["decision"] in {"likely_default", "likely_pay"}
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
    assert "disclaimer" in body


def test_predict_invalid_payload():
    bad = dict(SAMPLE_PAYLOAD)
    bad["loan_amnt"] = -1
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
