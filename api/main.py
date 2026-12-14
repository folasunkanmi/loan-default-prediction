"""
FastAPI prediction service for the loan-default model.

Educational / research interface. Not a production credit underwriting system.
Install optional dependencies: pip install -e ".[api]"
Run locally: uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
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
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded artefact
_ARTIFACT: Optional[Dict[str, Any]] = None


def get_artifact() -> Dict[str, Any]:
    global _ARTIFACT
    if _ARTIFACT is None:
        try:
            _ARTIFACT = load_best_model()
        except Exception as exc:
            logger.exception("Failed to load model artefact")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model artefact unavailable: {exc}",
            ) from exc
    return _ARTIFACT


class LoanApplication(BaseModel):
    """Input schema for the real Lending Club feature set."""

    loan_amnt: float = Field(..., gt=0, description="Loan amount in USD")
    annual_inc: float = Field(..., gt=0, description="Annual income in USD")
    dti: float = Field(..., ge=0, description="Debt-to-income ratio")
    payment_inc_ratio: float = Field(..., ge=0, description="Payment to income ratio")
    revol_bal: float = Field(..., ge=0, description="Revolving balance")
    revol_util: float = Field(..., ge=0, le=150, description="Revolving utilisation %")
    open_acc: float = Field(..., ge=0, description="Number of open accounts")
    grade: float = Field(..., ge=1, le=7, description="Numeric grade (1–7)")
    emp_length: float = Field(..., ge=0, le=20, description="Employment length in years")
    term: str = Field(..., description="Loan term, e.g. '36 months'")
    purpose: str = Field(..., description="Loan purpose")
    home_ownership: str = Field(..., description="Home ownership status")
    delinq_2yrs_zero: int = Field(..., ge=0, le=1, description="1 if no delinquencies in 2 yrs")
    pub_rec_zero: int = Field(..., ge=0, le=1, description="1 if no public records")

    @field_validator("term")
    @classmethod
    def term_must_look_valid(cls, v: str) -> str:
        if not v or not isinstance(v, str):
            raise ValueError("term must be a non-empty string")
        return v.strip()


class PredictionResponse(BaseModel):
    default_probability: float
    decision: str
    risk_tier: str
    threshold: float
    model_name: str
    schema: str
    software_version: str
    disclaimer: str


class HealthResponse(BaseModel):
    status: str
    software_version: str
    model_loaded: bool
    model_name: Optional[str] = None
    schema: Optional[str] = None


def _risk_tier(proba: float) -> str:
    if proba < RISK_LOW:
        return "LOW"
    if proba < RISK_MEDIUM:
        return "MEDIUM"
    return "HIGH"


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    """Liveness / readiness style check."""
    try:
        art = get_artifact()
        return HealthResponse(
            status="ok",
            software_version=VERSION,
            model_loaded=True,
            model_name=art.get("model_name"),
            schema=art.get("schema"),
        )
    except HTTPException:
        return HealthResponse(
            status="degraded",
            software_version=VERSION,
            model_loaded=False,
        )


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
            detail=(
                f"Loaded artefact schema is '{schema}'. "
                "This endpoint expects the real Lending Club feature set."
            ),
        )

    import pandas as pd

    row = pd.DataFrame([application.model_dump()])
    # Align column order to what the pipeline was trained on when available
    raw_names: List[str] = list(art.get("raw_feature_names") or row.columns)
    for col in raw_names:
        if col not in row.columns:
            row[col] = float("nan")
    row = row[raw_names]

    try:
        proba = float(pipeline.predict_proba(row)[0, 1])
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction failed: {exc}",
        ) from exc

    decision = "likely_default" if proba >= threshold else "likely_pay"
    tier = _risk_tier(proba)

    # Best-effort local monitoring log (never fails the request)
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
        "health": "/health",
    }
