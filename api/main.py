"""
FastAPI prediction service for the loan-default model.

Educational / research interface. Not a production credit underwriting system.
Install optional dependencies: pip install -e ".[api]"
Run locally: uvicorn api.main:app --reload --port 8000

Environment:
  CORS_ALLOW_ORIGINS  Comma-separated explicit origins (default: http://localhost:8501,http://127.0.0.1:8501,http://localhost:3000).
                      Never use credentials with a wildcard origin.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repo root is importable when launched from arbitrary CWD
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.config.settings import RISK_LOW, RISK_MEDIUM, VERSION
from src.models.train import load_best_model
from src.monitoring.prediction_log import log_prediction

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Explicit origins only — never combine allow_origins=["*"] with allow_credentials=True
_DEFAULT_ORIGINS = (
    "http://localhost:8501,"
    "http://127.0.0.1:8501,"
    "http://localhost:3000,"
    "http://127.0.0.1:3000"
)
_CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ALLOW_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if o.strip() and o.strip() != "*"
]
if not _CORS_ORIGINS:
    _CORS_ORIGINS = ["http://localhost:8501"]

app = FastAPI(
    title="Loan Default Prediction API",
    description=(
        "Educational Probability-of-Default scoring API. "
        "Trained on a balanced curated Lending Club sample. "
        "Metrics do not estimate real-world lending performance. "
        "Not for production credit decisions."
    ),
    version=VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

# Lazy-loaded artefact
_ARTIFACT: Optional[Dict[str, Any]] = None
_ARTIFACT_ERROR: Optional[str] = None


def _try_load_artifact() -> Optional[Dict[str, Any]]:
    """Load artefact once; store a safe reason on failure (no path leakage)."""
    global _ARTIFACT, _ARTIFACT_ERROR
    if _ARTIFACT is not None:
        return _ARTIFACT
    if _ARTIFACT_ERROR is not None:
        return None
    try:
        _ARTIFACT = load_best_model()
        _ARTIFACT_ERROR = None
        return _ARTIFACT
    except FileNotFoundError:
        _ARTIFACT_ERROR = "model_artefact_missing"
        logger.exception("Model artefact file not found")
        return None
    except Exception:
        _ARTIFACT_ERROR = "model_artefact_invalid"
        logger.exception("Model artefact failed to load")
        return None


def get_artifact() -> Dict[str, Any]:
    art = _try_load_artifact()
    if art is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "model_unavailable",
                "reason": _ARTIFACT_ERROR or "unknown",
                "message": "Model artefact is not available. Retrain or restore models/best_pipeline.joblib.",
            },
        )
    return art


class LoanApplication(BaseModel):
    """Input schema for the real Lending Club feature set (matches artefact raw_feature_names)."""

    loan_amnt: float = Field(..., gt=0, le=1_000_000, description="Loan amount in USD")
    annual_inc: float = Field(..., gt=0, le=10_000_000, description="Annual income in USD")
    dti: float = Field(..., ge=0, le=100, description="Debt-to-income ratio")
    payment_inc_ratio: float = Field(..., ge=0, le=5, description="Payment to income ratio")
    revol_bal: float = Field(..., ge=0, le=5_000_000, description="Revolving balance")
    revol_util: float = Field(..., ge=0, le=200, description="Revolving utilisation %")
    open_acc: float = Field(..., ge=0, le=100, description="Number of open accounts")
    grade: float = Field(..., ge=1, le=7, description="Numeric grade (1–7)")
    emp_length: float = Field(..., ge=0, le=50, description="Employment length in years")
    term: str = Field(..., min_length=1, max_length=32, description="Loan term, e.g. '36 months'")
    purpose: str = Field(..., min_length=1, max_length=64, description="Loan purpose")
    home_ownership: str = Field(..., min_length=1, max_length=32, description="Home ownership status")
    delinq_2yrs_zero: int = Field(..., ge=0, le=1, description="1 if no delinquencies in 2 yrs")
    pub_rec_zero: int = Field(..., ge=0, le=1, description="1 if no public records")

    @field_validator("term", "purpose", "home_ownership")
    @classmethod
    def strip_nonempty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must be a non-empty string")
        return v


class PredictionResponse(BaseModel):
    default_probability: float
    decision: str
    risk_tier: str
    threshold: float
    model_name: str
    schema_name: str = Field(alias="schema")
    software_version: str
    disclaimer: str

    model_config = {"populate_by_name": True}


class LiveResponse(BaseModel):
    status: str
    software_version: str


class ReadyResponse(BaseModel):
    status: str
    software_version: str
    model_loaded: bool
    model_name: Optional[str] = None
    schema_name: Optional[str] = Field(default=None, alias="schema")
    reason: Optional[str] = None

    model_config = {"populate_by_name": True}


def _risk_tier(proba: float) -> str:
    if proba < RISK_LOW:
        return "LOW"
    if proba < RISK_MEDIUM:
        return "MEDIUM"
    return "HIGH"


@app.get("/livez", response_model=LiveResponse, tags=["ops"])
def livez() -> LiveResponse:
    """Liveness: process is up (does not require model)."""
    return LiveResponse(status="alive", software_version=VERSION)


@app.get("/readyz", response_model=ReadyResponse, tags=["ops"])
def readyz() -> ReadyResponse:
    """Readiness: model artefact loaded and usable."""
    art = _try_load_artifact()
    if art is None:
        return ReadyResponse(
            status="not_ready",
            software_version=VERSION,
            model_loaded=False,
            reason=_ARTIFACT_ERROR or "unknown",
        )
    return ReadyResponse(
        status="ready",
        software_version=VERSION,
        model_loaded=True,
        model_name=art.get("model_name"),
        schema_name=art.get("schema"),
    )


@app.get("/health", response_model=ReadyResponse, tags=["ops"])
def health() -> ReadyResponse:
    """Compatibility endpoint: same payload as /readyz. Prefer /livez and /readyz."""
    return readyz()


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(application: LoanApplication) -> PredictionResponse:
    """Score a single loan application (real Lending Club schema)."""
    art = get_artifact()
    pipeline = art["pipeline"]
    threshold = float(art["threshold"])
    model_name = str(art.get("model_name", "unknown"))
    schema = str(art.get("schema", "real"))

    if schema != "real":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "schema_mismatch",
                "message": "Loaded artefact is not the real Lending Club schema.",
            },
        )

    import pandas as pd

    row = pd.DataFrame([application.model_dump()])
    raw_names: List[str] = list(art.get("raw_feature_names") or row.columns)
    for col in raw_names:
        if col not in row.columns:
            row[col] = float("nan")
    row = row[raw_names]

    try:
        proba = float(pipeline.predict_proba(row)[0, 1])
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "error": "prediction_failed",
                "message": "Unable to score this application with the loaded model.",
            },
        ) from None

    decision = "likely_default" if proba >= threshold else "likely_pay"
    tier = _risk_tier(proba)

    # Log scores/metadata only — never raw applicant feature values
    try:
        log_prediction(
            {
                "default_probability": proba,
                "decision": decision,
                "risk_tier": tier,
                "threshold": threshold,
                "model_name": model_name,
                "schema": schema,
                "software_version": VERSION,
            }
        )
    except Exception:
        logger.debug("Prediction log write failed", exc_info=True)

    return PredictionResponse(
        default_probability=round(proba, 6),
        decision=decision,
        risk_tier=tier,
        threshold=threshold,
        model_name=model_name,
        schema=schema,
        software_version=VERSION,
        disclaimer=(
            "Educational model trained on a balanced curated Lending Club sample. "
            "Not for production credit decisions. Metrics do not estimate real-world "
            "lending performance."
        ),
    )


@app.get("/", tags=["ops"])
def root() -> Dict[str, str]:
    return {
        "service": "loan-default-prediction",
        "version": VERSION,
        "docs": "/docs",
        "livez": "/livez",
        "readyz": "/readyz",
        "health": "/health",
    }
