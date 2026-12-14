"""API tests — FastAPI/httpx must be installed (CI installs them explicitly).

These tests exercise the committed model artefact. They must not silently skip
when dependencies are missing: import failure fails the job.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Hard requirement — do not importorskip
import fastapi  # noqa: E402
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from src.config.settings import RISK_LOW, RISK_MEDIUM, VERSION  # noqa: E402

client = TestClient(app)

ARTIFACT_PATH = REPO / "models" / "best_pipeline.joblib"
REPORT_PATH = REPO / "reports" / "model_comparison.json"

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

EXPECTED_THRESHOLD = 0.32999999999999996


def test_fastapi_and_httpx_importable():
    assert fastapi.__version__
    assert httpx.__version__


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["service"] == "loan-default-prediction"
    assert body["version"] == VERSION
    assert "livez" in body and "readyz" in body


def test_livez_always_alive():
    r = client.get("/livez")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "alive"
    assert body["software_version"] == VERSION


def test_readyz_with_committed_artefact():
    assert ARTIFACT_PATH.is_file(), f"Committed artefact missing at {ARTIFACT_PATH}"
    r = client.get("/readyz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True
    assert body["model_name"] == "xgboost"
    assert body.get("schema") == "real" or body.get("schema_name") == "real"


def test_health_compatibility():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["status"] in {"ready", "ok"}


def test_predict_real_artefact_threshold_and_schema():
    """POST /predict against the committed joblib; threshold must match artefact + report."""
    assert ARTIFACT_PATH.is_file()
    import joblib

    art = joblib.load(ARTIFACT_PATH)
    thr = float(art["threshold"])
    assert thr == pytest.approx(EXPECTED_THRESHOLD)
    assert art["model_name"] == "xgboost"
    assert art["schema"] == "real"
    assert "borrower_score" not in art.get("raw_feature_names", [])

    if REPORT_PATH.is_file():
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        assert float(report["decision_threshold"]) == pytest.approx(thr)

    r = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["decision"] in {"likely_default", "likely_pay"}
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
    assert float(body["threshold"]) == pytest.approx(thr)
    assert body["model_name"] == "xgboost"
    assert body.get("schema") == "real" or body.get("schema_name") == "real"
    assert body["software_version"] == VERSION
    assert "Educational" in body["disclaimer"] or "educational" in body["disclaimer"].lower()

    # Risk band consistency with central settings
    p = body["default_probability"]
    if p < RISK_LOW:
        assert body["risk_tier"] == "LOW"
    elif p < RISK_MEDIUM:
        assert body["risk_tier"] == "MEDIUM"
    else:
        assert body["risk_tier"] == "HIGH"

    # Decision consistency with artefact threshold
    expected_decision = "likely_default" if p >= thr else "likely_pay"
    assert body["decision"] == expected_decision


def test_predict_invalid_payload_negative_amount():
    bad = dict(SAMPLE_PAYLOAD)
    bad["loan_amnt"] = -1
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_invalid_payload_bad_grade():
    bad = dict(SAMPLE_PAYLOAD)
    bad["grade"] = 99
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_invalid_payload_missing_field():
    bad = dict(SAMPLE_PAYLOAD)
    del bad["term"]
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_error_detail_has_no_filesystem_path():
    """When prediction fails, client must not receive raw exception / path strings.

    We only assert the success path's error contract for invalid input (422 body
    is validation, not internal). Model-unavailable path is covered when artefact
    is present by ensuring 503 detail is structured if forced — here we assert
    successful predict does not leak paths in the happy path response.
    """
    r = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert r.status_code == 200
    text = r.text.lower()
    assert "/home/" not in text
    assert "traceback" not in text
    assert ".joblib" not in text or "models/best_pipeline" not in text
