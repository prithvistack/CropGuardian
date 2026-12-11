"""Abiotic Stress Index (ASI): how much recent heat, cold, drought or
waterlogging could by itself explain leaf discoloration.

From the last ASI_LOOKBACK_DAYS of field-mode hourly sensor rows
(pipeline/sensor_history.py) it counts stress hours, normalises each count,
and takes a capped weighted sum:

    component_i = min(hours_i / SATURATE_HOURS_i, 1)
    ASI         = min(ASI_CAP, sum_i W_i * component_i)

ASI is used by pipeline/cadri_engine.py to discount weak visual evidence on
the spray path. It is capped below 1 so stress alone can never zero a
disease score, and compute_asi() never raises: problems come back as a status.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from pipeline.sensor_history import (
    RAIN_WINDOW_H,
    SensorHistoryStore,
    from_iso,
    get_store,
    infer_rain,
)

# ============================================================================
# Every value below is an ENGINEERING ESTIMATE for a decision-support
# prototype, not a calibrated agronomic constant. Soil values are in the
# sketch's soil-moisture PERCENT (raw ADC 850 = 0 %, 350 = 100 %) and NEED
# CALIBRATION against the actual probe and soil.
# ============================================================================
ASI_LOOKBACK_DAYS = 5          # estimate: long enough for stress symptoms to show
HEAT_C = 35.0                  # estimate: tomato heat stress above ~35 C (hourly max)
COLD_C = 10.0                  # estimate: chilling injury below ~10 C (hourly min)
SOIL_DRY = 25.0                # % hourly mean below this = dry (needs calibration)
SOIL_WET = 85.0                # % hourly mean above this = waterlogged (needs calibration)
SOIL_WET_AFTER_RAIN = 70.0     # % above this within WET_AFTER_RAIN_H of rain = wet (needs calibration)
WET_AFTER_RAIN_H = 24          # estimate: hours after inferred rain that count as wet
SATURATE_HOURS_HEAT = 12       # estimate: hours for the heat component to reach 1
SATURATE_HOURS_COLD = 12       # estimate
SATURATE_HOURS_DRY = 24        # estimate
SATURATE_HOURS_WET = 24        # estimate
W_HEAT = 0.35                  # estimate: weights sum to 1.0
W_DRY = 0.30                   # estimate
W_WET = 0.25                   # estimate
W_COLD = 0.10                  # estimate
ASI_CAP = 0.6                  # estimate: stress never explains away more than 60 % of a score
MIN_HISTORY_HOURS = 24         # fewer logged field hours in the window -> ASI 0, "insufficient_history"
# ============================================================================

COMPONENTS = ("heat", "dry", "wet", "cold")
SATURATE_HOURS = {"heat": SATURATE_HOURS_HEAT, "cold": SATURATE_HOURS_COLD,
                  "dry": SATURATE_HOURS_DRY, "wet": SATURATE_HOURS_WET}
WEIGHTS = {"heat": W_HEAT, "dry": W_DRY, "wet": W_WET, "cold": W_COLD}
STRESS_NOTES = {
    "heat": "Recent heat stress may also explain this discoloration.",
    "dry": "Recent drought stress (dry soil) may also explain this discoloration.",
    "wet": "Recent waterlogging may also explain this discoloration.",
    "cold": "Recent cold stress may also explain this discoloration.",
}


def hour_flags(row: dict, after_rain: bool) -> dict[str, bool]:
    """Which stresses one hourly row counts toward."""
    soil = row.get("soil_mean")
    t_max, t_min = row.get("temp_max"), row.get("temp_min")
    return {
        "heat": t_max is not None and t_max > HEAT_C,
        "cold": t_min is not None and t_min < COLD_C,
        "dry": soil is not None and soil < SOIL_DRY,
        "wet": soil is not None and (soil > SOIL_WET or (after_rain and soil > SOIL_WET_AFTER_RAIN)),
    }


def count_stress_hours(rows: list[dict], rain_events: list[dict]) -> dict[str, int]:
    """Stress-hour counts over `rows`; `rain_events` may start before them."""
    rain_starts = [from_iso(e["hour_start"]) for e in rain_events]
    counts = dict.fromkeys(COMPONENTS, 0)
    for row in rows:
        t = from_iso(row["hour_start"])
        after_rain = any(start <= t < start + timedelta(hours=WET_AFTER_RAIN_H) for start in rain_starts)
        for name, hit in hour_flags(row, after_rain).items():
            counts[name] += hit
    return counts


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _explanation(components: dict, days: int) -> str:
    phrases = {
        "heat": lambda h: f"{h} h above {HEAT_C:g} °C",
        "cold": lambda h: f"{h} h below {COLD_C:g} °C",
        "dry": lambda h: f"soil dry for {h} h",
        "wet": lambda h: f"soil waterlogged for {h} h",
    }
    ranked = sorted((c for c in COMPONENTS if components[c]["hours"] > 0),
                    key=lambda c: -components[c]["contribution"])
    if not ranked:
        return f"No heat, cold, drought or waterlogging stress in the last {days} days."
    text = f"{_join([phrases[c](components[c]['hours']) for c in ranked])} in the last {days} days."
    return text[0].upper() + text[1:]


def compute_asi(now: datetime | None = None, lookback_days: int | None = None,
                store: SensorHistoryStore | None = None) -> dict:
    """ASI for the lookback window ending at `now` (default: now, or the end of
    the demo data in demo mode). Never raises. status is one of
    "ok", "insufficient_history" (asi 0) or "error" (asi null)."""
    days = ASI_LOOKBACK_DAYS if lookback_days is None else lookback_days
    try:
        store = store or get_store()
        if now is None:
            now = store.reference_now()
        start = now - timedelta(days=days)
        context_start = start - timedelta(hours=WET_AFTER_RAIN_H + RAIN_WINDOW_H + 1)
        rows = store.hourly_rows(context_start, now, mode="field")
        window = [r for r in rows if from_iso(r["hour_start"]) >= start and (r.get("n_samples") or 0) > 0]
        rain = infer_rain(rows)
        counts = count_stress_hours(window, rain["events"])
        components = {}
        for c in COMPONENTS:
            value = min(counts[c] / SATURATE_HOURS[c], 1.0)
            components[c] = {"hours": counts[c], "value": round(value, 4), "weight": WEIGHTS[c],
                             "contribution": round(WEIGHTS[c] * value, 4)}
        hours_logged = len(window)
        asi = min(ASI_CAP, sum(components[c]["contribution"] for c in COMPONENTS))
        dominant = max(COMPONENTS, key=lambda c: components[c]["contribution"]) if asi > 0 else None
        result = {
            "asi": round(asi, 4),
            "status": "ok",
            "components": components,
            "dominant": dominant,
            "rain_events": [e["hour_start"] for e in rain["events"] if from_iso(e["hour_start"]) >= start],
            "rain_inference": rain["status"],
            "hours_logged": hours_logged,
            "lookback_days": days,
            "window_start": start.isoformat(),
            "window_end": now.isoformat(),
            "explanation": _explanation(components, days),
            "stress_note": STRESS_NOTES[dominant] if dominant else None,
            "error": None,
        }
        if hours_logged < MIN_HISTORY_HOURS:
            result |= {"asi": 0.0, "status": "insufficient_history", "dominant": None, "stress_note": None,
                       "explanation": (f"Only {hours_logged} h of field sensor history in the last {days} days "
                                       f"(need {MIN_HISTORY_HOURS} h).")}
        if store.last_error:
            result |= {"asi": None, "status": "error", "stress_note": None, "error": store.last_error,
                       "explanation": f"Sensor history is not being saved: {store.last_error}"}
        return result
    except Exception as exc:  # noqa: BLE001 -- endpoints and CADRI must never fail because of ASI
        return {"asi": None, "status": "error", "components": None, "dominant": None, "rain_events": [],
                "rain_inference": None, "hours_logged": 0, "lookback_days": days,
                "explanation": f"Sensor history unavailable: {type(exc).__name__}: {exc}",
                "stress_note": None, "error": f"{type(exc).__name__}: {exc}"}
