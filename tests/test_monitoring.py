"""Unit tests for the lightweight prediction logging helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.monitoring.prediction_log import (  # noqa: E402
    log_prediction,
    monitoring_status,
    read_recent_predictions,
)


def test_log_and_read(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.monitoring.prediction_log.PREDICTION_LOG_DIR", tmp_path / "predictions"
    )
    path = log_prediction(
        {
            "default_probability": 0.42,
            "decision": "likely_pay",
            "risk_tier": "MEDIUM",
            "threshold": 0.33,
            "model_name": "xgboost",
            "schema": "real",
        }
    )
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["default_probability"] == 0.42
    assert "ts" in record

    recent = read_recent_predictions(max_lines=10)
    assert len(recent) >= 1
    assert recent[0]["decision"] == "likely_pay"


def test_monitoring_status_keys():
    status = monitoring_status()
    assert "prediction_logging" in status
    assert "data_drift_detection" in status
    assert "note" in status
