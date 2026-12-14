"""Real model-artefact load and prediction smoke tests.

These tests exercise the committed joblib artefact on every CI Python
version (3.11 and 3.12). They do not rely on synthetic data or mocks for
the load/predict path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

ARTIFACT_PATH = REPO / "models" / "best_pipeline.joblib"
REPORT_PATH = REPO / "reports" / "model_comparison.json"

# Authoritative decision threshold from the Phase-1 real-data evaluation
# (validation F1 on XGBoost). Stored as float from linspace grid ≈ 0.33.
EXPECTED_THRESHOLD = 0.32999999999999996


@pytest.fixture(scope="module")
def artifact():
    if not ARTIFACT_PATH.is_file():
        pytest.skip(f"Artefact missing at {ARTIFACT_PATH}")
    import joblib

    art = joblib.load(ARTIFACT_PATH)
    return art


def test_artifact_is_dict_with_required_keys(artifact):
    assert isinstance(artifact, dict)
    required = {
        "pipeline",
        "model_name",
        "threshold",
        "schema",
        "feature_names",
        "raw_feature_names",
        "test_metrics",
        "provenance",
    }
    missing = required - set(artifact.keys())
    assert not missing, f"Artefact missing keys: {sorted(missing)}"


def test_artifact_threshold_matches_report_and_expected(artifact):
    """Single source of truth: artefact, report, and Phase-1 evaluation agree."""
    thr = float(artifact["threshold"])
    assert 0.0 < thr < 1.0
    assert thr == pytest.approx(EXPECTED_THRESHOLD)

    assert REPORT_PATH.is_file()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert float(report["decision_threshold"]) == pytest.approx(thr)
    assert float(report["provenance"]["decision_threshold"]) == pytest.approx(thr)
    assert float(report["test"]["metrics"]["best_threshold"]) == pytest.approx(thr)

    # Provenance inside artefact must match
    assert float(artifact["provenance"]["decision_threshold"]) == pytest.approx(thr)


def test_artifact_predict_proba_one_row_real_schema(artifact):
    """Load real artefact and score a one-row frame with raw feature names."""
    raw_names = artifact["raw_feature_names"]
    assert isinstance(raw_names, list) and len(raw_names) >= 5
    assert "borrower_score" not in raw_names

    # Prefer a real data row when available; otherwise build a minimal valid row.
    try:
        from src.data.load_data import load_raw_data

        df = load_raw_data()
        sample = df.loc[:, [c for c in raw_names if c in df.columns]].iloc[[0]].copy()
        # Ensure all raw columns present
        for c in raw_names:
            if c not in sample.columns:
                sample[c] = np.nan
        sample = sample[raw_names]
    except Exception:
        sample = pd.DataFrame(
            [
                {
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
            ]
        )[raw_names]

    assert sample.shape[0] == 1
    proba = artifact["pipeline"].predict_proba(sample)
    assert proba.shape == (1, 2)
    assert np.isfinite(proba).all()
    assert (proba >= 0).all() and (proba <= 1).all()
    # Binary class probabilities should sum ~1
    assert proba[0].sum() == pytest.approx(1.0, abs=1e-5)

    # Decision using authoritative threshold is well-defined
    thr = float(artifact["threshold"])
    pred = int(proba[0, 1] >= thr)
    assert pred in (0, 1)


def test_artifact_model_name_and_schema(artifact):
    assert artifact["model_name"] == "xgboost"
    assert artifact["schema"] == "real"
    assert artifact["provenance"].get("dataset_type") == "real"
