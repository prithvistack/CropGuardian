"""Abiotic Stress Index and sensor-history endpoints.

Every endpoint answers 200 even when the history is missing or the database
is broken -- the "status" field says why (insufficient_history, error, ...).
Only an invalid request body (e.g. an unknown mode) gets a 422.
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from pipeline.sensor_history import DAILY_RETENTION_DAYS, get_store, infer_rain
from pipeline.stress_index import compute_asi

logger = logging.getLogger(__name__)

router = APIRouter(tags=["stress"])

DEFAULT_HISTORY_DAYS = 7


class ModeRequest(BaseModel):
    mode: Literal["field", "warehouse"]


@router.get("/current")
def get_current() -> dict:
    """compute_asi() for the default lookback window."""
    return compute_asi()


@router.get("/history")
def get_history(days: int = DEFAULT_HISTORY_DAYS, mode: Literal["field", "warehouse"] = "field") -> dict:
    """Daily records for the last `days` days (clamped to 1..60), oldest first;
    today's record is computed on demand and marked partial."""
    days = min(max(days, 1), DAILY_RETENTION_DAYS)
    try:
        store = get_store()
        records = store.daily_rows(days, mode=mode)
        return {"status": "error" if store.last_error else "ok", "days": days, "mode": mode,
                "rain_inference": infer_rain([])["status"], "records": records, "error": store.last_error}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sensor history read failed: %s", exc)
        return {"status": "error", "days": days, "mode": mode, "rain_inference": None, "records": [],
                "error": f"{type(exc).__name__}: {exc}"}


@router.get("/mode")
def get_mode() -> dict:
    store = get_store()
    return {"mode": store.mode, "demo": store.demo}


@router.post("/mode")
def set_mode(request: ModeRequest) -> dict:
    """Field readings count toward ASI; warehouse readings are logged but ignored by it."""
    store = get_store()
    store.set_mode(request.mode)
    return {"mode": store.mode, "demo": store.demo}
