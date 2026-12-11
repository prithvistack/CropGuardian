#!/usr/bin/env python3
"""Seeds a DEMO sensor-history database with a synthetic week of hourly rows,
so ASI can be shown without a week of real logging.

Scenarios (field mode, hourly rows ending at the current UTC hour):
    normal       mild days (19-31 C), soil slowly drying, two irrigation runs  -> ASI ~ 0
    heatwave     afternoons above 35 C, dry air, irrigated soil                -> heat
    drought      warm, no rain, soil drying below 25 %                         -> dry
    rain         two rain events (soil jump, humid, cooler), wet soil after    -> wet
    waterlogged  soil stuck near saturation, humid                             -> wet

Every scenario has a diurnal temperature cycle (minimum ~02:00, maximum
~14:00 local), humidity moving inversely to temperature, a soil drying curve
and two pump events. The pump events are deliberately rain-shaped (soil jump,
humid, cooler) so they show that our own spraying/irrigation is NOT counted
as rain.

Usage (from the project root):
    .venv/bin/python scripts/seed_sensor_history.py --scenario heatwave
    .venv/bin/python scripts/seed_sensor_history.py --scenario rain --days 7 --db data/sensor_history_demo.db
Then start the backend with CROPGUARDIAN_SENSOR_DEMO=1 (see pipeline/sensor_history.py).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.sensor_history import (  # noqa: E402
    DEFAULT_DB_PATH,
    DEMO_DB_PATH,
    LOCAL_UTC_OFFSET_HOURS,
    SensorHistoryStore,
    to_iso,
)
from pipeline.stress_index import compute_asi  # noqa: E402

SAMPLES_PER_HOUR = 1800  # one line every 2 s
PUMP_SECONDS = 300.0     # an irrigation run
# Event times are hours before the end of the data, so they land inside the
# default 5-day ASI window whatever --days is (events before the start are dropped).
PUMP_HOURS_BEFORE_END = (130, 60)

SCENARIOS = {
    # t_mid/t_amp: daily mean and half-range (C); h_mid/h_amp: humidity mean and half-range (%RH);
    # soil0: starting soil %; dry: soil % lost per hour (faster in daytime); pump_bump: soil % per pump run
    "normal": dict(t_mid=25, t_amp=6, h_mid=68, h_amp=15, soil0=60, dry=0.15, pump_bump=12, rains=(), floor=None),
    "heatwave": dict(t_mid=32, t_amp=7, h_mid=33, h_amp=12, soil0=62, dry=0.14, pump_bump=12, rains=(), floor=None),
    "drought": dict(t_mid=27, t_amp=5, h_mid=38, h_amp=12, soil0=38, dry=0.22, pump_bump=4, rains=(), floor=None),
    "rain": dict(t_mid=24, t_amp=5, h_mid=74, h_amp=12, soil0=50, dry=0.25, pump_bump=10, rains=(100, 40),
                 floor=None),
    "waterlogged": dict(t_mid=26, t_amp=4, h_mid=86, h_amp=7, soil0=92, dry=0.03, pump_bump=3, rains=(110,),
                        floor=88),
}
RAIN_RISE = 30.0                     # soil % added by one rain event, over two hours
RAIN_TEMP_EFFECT = (-3.5, -4.5, -2)  # C, for the event hour and the two after it


def generate(scenario: str, days: int = 7, end: datetime | None = None, seed: int = 42) -> list[dict]:
    """Hourly field-mode rows for `days` days ending at `end` (exclusive, UTC hour)."""
    p = SCENARIOS[scenario]
    rng = random.Random(seed)
    if end is None:
        end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    n = days * 24
    start = end - timedelta(hours=n)
    soil = float(p["soil0"])
    rows = []
    for i in range(n):
        t = start + timedelta(hours=i)
        before_end = n - i
        local_hour = (t.hour + t.minute / 60 + LOCAL_UTC_OFFSET_HOURS) % 24
        diurnal = math.cos(2 * math.pi * (local_hour - 14) / 24)  # +1 at 14:00, -1 at 02:00

        temp = p["t_mid"] + p["t_amp"] * diurnal + rng.gauss(0, 0.6)
        hum = p["h_mid"] - p["h_amp"] * diurnal + rng.gauss(0, 2)
        prev_soil = soil
        soil -= p["dry"] * (1 + 0.6 * max(diurnal, 0))
        pump = 0.0

        for r in p["rains"]:
            k = r - before_end  # 0 = event hour
            if 0 <= k < len(RAIN_TEMP_EFFECT):
                temp += RAIN_TEMP_EFFECT[k]
                hum = 96 + rng.uniform(-1.5, 1.5)
                soil += RAIN_RISE * (0.6, 0.4, 0.0)[k]
        if before_end in PUMP_HOURS_BEFORE_END:
            pump = PUMP_SECONDS
            soil += p["pump_bump"]
            hum = max(hum, 90.0)   # rain-shaped on purpose: humid ...
            temp -= 3.0            # ... and cooler, so only the pump check stops it counting as rain
        if p["floor"] is not None:
            soil = max(soil, p["floor"] + rng.uniform(0, 3))
        soil = min(max(soil, 2.0), 99.0)
        hum = min(max(hum, 10.0), 99.5)

        spread_t, spread_h = rng.uniform(0.3, 0.9), rng.uniform(1.0, 3.0)
        gas = 280 + rng.gauss(0, 20)
        rows.append({
            "hour_start": to_iso(t), "mode": "field", "n_samples": SAMPLES_PER_HOUR,
            "temp_mean": round(temp, 2), "temp_min": round(temp - spread_t, 2), "temp_max": round(temp + spread_t, 2),
            "hum_mean": round(hum, 2), "hum_min": round(max(hum - spread_h, 0), 2),
            "hum_max": round(min(hum + spread_h, 100), 2),
            "soil_mean": round((prev_soil + soil) / 2, 2), "soil_min": round(min(prev_soil, soil), 2),
            "soil_max": round(max(prev_soil, soil), 2),
            "gas_mean": round(gas, 1), "gas_max": round(gas + rng.uniform(5, 25), 1),
            "pump_on_seconds": pump,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), required=True)
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH.relative_to(PROJECT_ROOT))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="allow overwriting the live database")
    args = parser.parse_args()

    db = args.db if args.db.is_absolute() else PROJECT_ROOT / args.db
    if db.resolve() == DEFAULT_DB_PATH.resolve() and not args.force:
        raise SystemExit(f"{db} is the live sensor-history database; pick another --db or pass --force")

    rows = generate(args.scenario, args.days, seed=args.seed)
    SensorHistoryStore(db, demo=False).bulk_load(rows, replace=True)
    demo = SensorHistoryStore(db, demo=True)
    asi = compute_asi(store=demo)
    daily = demo.daily_rows(args.days)
    print(f"Wrote {len(rows)} hourly rows ({args.scenario}, {args.days} days) to {db}")
    print(f"Days: {', '.join(d['date'] + (' rain' if d['rain_inferred'] else '') for d in daily)}")
    print(json.dumps({k: asi[k] for k in ("asi", "status", "dominant", "rain_events", "hours_logged", "explanation")},
                     indent=2))
    print({c: v["hours"] for c, v in asi["components"].items()})


if __name__ == "__main__":
    main()
