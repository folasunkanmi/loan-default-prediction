"""
Practical prediction logging for local / research deployments.

Writes JSON Lines records under logs/predictions/. This is intentionally
simple and does not claim production-grade observability infrastructure.
When live labels become available, the same log can support delayed
performance monitoring.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config.settings import LOGS_DIR, VERSION

PREDICTION_LOG_DIR = LOGS_DIR / "predictions"


def _ensure_dir() -> Path:
    PREDICTION_LOG_DIR.mkdir(parents=True, exist_ok=True)
    return PREDICTION_LOG_DIR


def log_prediction(record: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> Path:
    """Append one prediction record as a JSON line. Returns the log file path."""
    payload = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "software_version": VERSION,
        **record,
    }
    if extra:
        payload["extra"] = extra

    day = datetime.now(UTC).strftime("%Y-%m-%d")
    path = _ensure_dir() / f"predictions_{day}.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, default=str) + "\n")
    return path


def read_recent_predictions(max_lines: int = 100) -> List[Dict[str, Any]]:
    """Read the most recent prediction records (best-effort, newest file first)."""
    directory = PREDICTION_LOG_DIR
    if not directory.exists():
        return []
    files = sorted(directory.glob("predictions_*.jsonl"), reverse=True)
    rows: List[Dict[str, Any]] = []
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            for line in reversed(lines):
                if not line.strip():
                    continue
                rows.append(json.loads(line))
                if len(rows) >= max_lines:
                    return rows
        except Exception:
            continue
    return rows


def monitoring_status() -> Dict[str, Any]:
    """Return a small status dict describing what monitoring is implemented."""
    return {
        "prediction_logging": "implemented (local JSONL)",
        "data_drift_detection": "not implemented (requires baseline + live traffic)",
        "performance_monitoring": "not implemented (requires outcome labels)",
        "error_tracking": "application logging only",
        "model_version_tracking": "via artefact provenance + software VERSION",
        "note": (
            "This scaffold supports research and local demos. "
            "Production monitoring needs deployed infrastructure and real traffic."
        ),
    }
