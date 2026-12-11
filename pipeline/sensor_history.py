"""Sensor history: hourly/daily aggregates of the Arduino's readings in SQLite,
plus software-only rain inference. Feeds pipeline/stress_index.py (ASI).

Data flow
    arduino_bridge reader thread (one JSON line every 2 s)
        -> SensorHistoryStore.add_sample()      in-memory, per (UTC hour, mode)
        -> at each hour boundary the finished hour goes on a queue
        -> one background writer thread upserts it into SQLite, computes the
           daily row at (local) day rollover, and prunes old rows.
    Spray commands sent to the relay -> add_pump_event() -> pump_on_seconds.

The reader thread never touches SQLite, so a slow or failing database can
neither block nor crash it: a failed write is logged and remembered in
`last_error` (which compute_asi() reports), and the thread carries on.
Reads (API requests) open their own read-only connection and also include
the in-progress hour from memory. A restart mid-hour simply writes a second
partial row for that hour, which is merged with the first (n_samples adds up).

Units are what car_4wd_serial.ino reports: temperature deg C and humidity
%RH (DHT22; omitted from a line when the DHT read fails), soil_moisture in
PERCENT (the sketch maps raw ADC 850 -> 0 % .. 350 -> 100 %), gas_level the
raw MQ-135 ADC value (0-1023).

Environment
    CROPGUARDIAN_SENSOR_DB=<path>    database file (default data/sensor_history.db)
    CROPGUARDIAN_SENSOR_DEMO=1       demo mode: use data/sensor_history_demo.db
                                     (unless CROPGUARDIAN_SENSOR_DB is set), never
                                     write live samples into it, and evaluate ASI
                                     at the end of the seeded data rather than now
    CROPGUARDIAN_SENSOR_MODE=field|warehouse   initial mode if none is saved
"""

from __future__ import annotations

import logging
import os
import queue
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc

# ============================================================================
# Storage / sampling
# ============================================================================
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sensor_history.db"
DEMO_DB_PATH = PROJECT_ROOT / "data" / "sensor_history_demo.db"
ENV_DB_PATH = "CROPGUARDIAN_SENSOR_DB"
ENV_DEMO = "CROPGUARDIAN_SENSOR_DEMO"
ENV_MODE = "CROPGUARDIAN_SENSOR_MODE"

MODES = ("field", "warehouse")
DEFAULT_MODE = "field"

HOURLY_RETENTION_DAYS = 14
DAILY_RETENTION_DAYS = 60
# Daily rows are local calendar days (IST); hourly rows are keyed by UTC hour.
LOCAL_UTC_OFFSET_HOURS = 5.5

MAX_SAMPLE_GAP_S = 10.0    # pump-on time credited for one sample is capped at this (sketch reports every 2 s)
PUMP_BURST_SECONDS = 5.0   # = SPRAY_DURATION_MS in car_4wd_serial.ino: every SPRAY_* command runs the pump 5 s
# Readings outside these ranges are treated as sensor glitches and dropped.
VALID_RANGES = {
    "temperature": (-20.0, 60.0),
    "humidity": (0.0, 100.0),
    "soil_moisture": (0.0, 100.0),
    "gas_level": (0.0, 1023.0),
}

# ============================================================================
# Rain inference -- engineering estimates, not calibrated against a rain gauge.
# ============================================================================
# Rain is inferred from the soil probe, so it assumes the sensor unit stays in
# one place in field mode. If it moves (e.g. carried on the rover between
# plots), a soil jump could just be wetter ground, so set this False: rain
# inference is then disabled and reported as "unavailable".
SENSOR_STATIONARY = True
RAIN_WINDOW_H = 2          # hours in which the rise/humidity/cooling must all happen
RAIN_SOIL_RISE = 10.0      # soil-moisture rise, percentage points (NEEDS CALIBRATION in the field)
RAIN_HUM_MIN = 85.0        # %RH: humidity max in the window must reach this
RAIN_TEMP_DROP = 2.0       # deg C: hour-before mean minus window min
# ============================================================================

SENSORS = {"temp": "temperature", "hum": "humidity", "soil": "soil_moisture", "gas": "gas_level"}
HOURLY_COLUMNS = (
    "hour_start", "mode", "n_samples",
    "temp_mean", "temp_min", "temp_max",
    "hum_mean", "hum_min", "hum_max",
    "soil_mean", "soil_min", "soil_max",
    "gas_mean", "gas_max",
    "pump_on_seconds",
)
DAILY_COLUMNS = (
    "date", "mode",
    "temp_min", "temp_mean", "temp_max",
    "hum_mean", "hum_max",
    "soil_min", "soil_mean", "soil_max",
    "rain_inferred", "rain_events",
    "heat_hours", "cold_hours", "dry_hours", "wet_hours", "hours_logged",
)
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS hourly (
    hour_start TEXT NOT NULL, mode TEXT NOT NULL, n_samples INTEGER NOT NULL,
    {", ".join(f"{c} REAL" for c in HOURLY_COLUMNS[3:])},
    PRIMARY KEY (hour_start, mode));
CREATE TABLE IF NOT EXISTS daily (
    date TEXT NOT NULL, mode TEXT NOT NULL,
    {", ".join(f"{c} REAL" for c in DAILY_COLUMNS[2:])},
    PRIMARY KEY (date, mode));
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


# ---------------------------------------------------------------- time helpers

def hour_floor(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC).replace(minute=0, second=0, microsecond=0)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:00:00Z")


def from_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def local_date(hour_iso: str) -> date:
    return (from_iso(hour_iso) + timedelta(hours=LOCAL_UTC_OFFSET_HOURS)).date()


def local_day_bounds(d: date) -> tuple[datetime, datetime]:
    """UTC [start, end) of local calendar day d."""
    start = datetime(d.year, d.month, d.day, tzinfo=UTC) - timedelta(hours=LOCAL_UTC_OFFSET_HOURS)
    return start, start + timedelta(days=1)


# ---------------------------------------------------------------- aggregation

class _Stat:
    __slots__ = ("n", "total", "lo", "hi")

    def __init__(self) -> None:
        self.n, self.total, self.lo, self.hi = 0, 0.0, None, None

    def add(self, v: float) -> None:
        self.n += 1
        self.total += v
        self.lo = v if self.lo is None else min(self.lo, v)
        self.hi = v if self.hi is None else max(self.hi, v)

    @property
    def mean(self) -> float | None:
        return self.total / self.n if self.n else None


class _Accumulator:
    def __init__(self, hour_start: str, mode: str) -> None:
        self.hour_start, self.mode = hour_start, mode
        self.n = 0
        self.stats = {k: _Stat() for k in SENSORS}
        self.pump_sampled = 0.0
        self.pump_commanded = 0.0

    def add(self, readings: dict) -> None:
        self.n += 1
        for key, field in SENSORS.items():
            if readings.get(field) is not None:
                self.stats[key].add(readings[field])

    def to_row(self) -> dict:
        s = self.stats
        return {
            "hour_start": self.hour_start, "mode": self.mode, "n_samples": self.n,
            "temp_mean": s["temp"].mean, "temp_min": s["temp"].lo, "temp_max": s["temp"].hi,
            "hum_mean": s["hum"].mean, "hum_min": s["hum"].lo, "hum_max": s["hum"].hi,
            "soil_mean": s["soil"].mean, "soil_min": s["soil"].lo, "soil_max": s["soil"].hi,
            "gas_mean": s["gas"].mean, "gas_max": s["gas"].hi,
            # The relay log (commands) and the sketch's pump_state samples see the
            # same pump; take whichever saw more so a missed sample can't hide a burst.
            "pump_on_seconds": max(self.pump_sampled, self.pump_commanded),
        }


def _clean_readings(payload: dict) -> dict:
    out = {}
    for field, (lo, hi) in VALID_RANGES.items():
        v = payload.get(field)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi:
            out[field] = float(v)
    return out


def merge_hourly(a: dict, b: dict) -> dict:
    """Combines two partial rows for the same (hour_start, mode), e.g. before and after a restart."""
    na, nb = a.get("n_samples") or 0, b.get("n_samples") or 0
    out = {"hour_start": a["hour_start"], "mode": a["mode"], "n_samples": na + nb}
    for key in SENSORS:
        ma, mb = a.get(f"{key}_mean"), b.get(f"{key}_mean")
        if ma is None or mb is None or na + nb == 0:
            out[f"{key}_mean"] = ma if mb is None else mb
        else:
            out[f"{key}_mean"] = (ma * na + mb * nb) / (na + nb)
        for suffix, pick in (("min", min), ("max", max)):
            col = f"{key}_{suffix}"
            if col in HOURLY_COLUMNS:
                vals = [v for v in (a.get(col), b.get(col)) if v is not None]
                out[col] = pick(vals) if vals else None
    out["pump_on_seconds"] = (a.get("pump_on_seconds") or 0.0) + (b.get("pump_on_seconds") or 0.0)
    return out


# ---------------------------------------------------------------- rain inference

def infer_rain(hourly_rows: list[dict], stationary: bool | None = None) -> dict:
    """Rain events from hourly rows. An event starts at hour h when, over the
    RAIN_WINDOW_H hours h .. h+W-1 compared with the hour before (h-1):
      soil_max rises by >= RAIN_SOIL_RISE over that hour's soil_mean,
      hum_max reaches RAIN_HUM_MIN,
      temp_min falls >= RAIN_TEMP_DROP below that hour's temp_mean,
      and pump_on_seconds is 0 in the window AND the hour before (our own spraying).
    The event is timestamped at the first window hour whose soil_max has risen
    by the threshold. All hours must be present (gaps break a window). Only
    field-mode rows count.
    Returns {"status": "ok"|"unavailable", "events": [...], "reason": str|None}."""
    if stationary is None:
        stationary = SENSOR_STATIONARY
    if not stationary:
        return {"status": "unavailable", "events": [],
                "reason": "rain inference disabled: SENSOR_STATIONARY is False (the sensor unit moves)"}

    by_hour = {r["hour_start"]: r for r in hourly_rows if r.get("mode", "field") == "field"}
    events = []
    for hour in sorted(by_hour):
        start = from_iso(hour)
        if events and start <= from_iso(events[-1]["hour_start"]):
            continue  # this window starts inside an event already found
        base = by_hour.get(to_iso(start - timedelta(hours=1)))
        window = [by_hour.get(to_iso(start + timedelta(hours=k))) for k in range(RAIN_WINDOW_H)]
        if base is None or any(r is None for r in window):
            continue
        if base.get("soil_mean") is None or base.get("temp_mean") is None:
            continue
        soil_peak = max((r["soil_max"] for r in window if r.get("soil_max") is not None), default=None)
        hum_peak = max((r["hum_max"] for r in window if r.get("hum_max") is not None), default=None)
        temp_low = min((r["temp_min"] for r in window if r.get("temp_min") is not None), default=None)
        if soil_peak is None or hum_peak is None or temp_low is None:
            continue
        rise, drop = soil_peak - base["soil_mean"], base["temp_mean"] - temp_low
        pump = sum(r.get("pump_on_seconds") or 0.0 for r in [base, *window])
        if rise >= RAIN_SOIL_RISE and hum_peak >= RAIN_HUM_MIN and drop >= RAIN_TEMP_DROP and pump == 0:
            # The event is the first hour in which the soil had actually risen by the threshold.
            event_hour = next(r["hour_start"] for r in window
                              if r.get("soil_max") is not None and r["soil_max"] - base["soil_mean"] >= RAIN_SOIL_RISE)
            if events and from_iso(event_hour) < from_iso(events[-1]["hour_start"]) + timedelta(hours=RAIN_WINDOW_H):
                continue
            events.append({"hour_start": event_hour, "soil_rise": round(rise, 2), "hum_max": round(hum_peak, 1),
                           "temp_drop": round(drop, 2)})
    return {"status": "ok", "events": events, "reason": None}


def daily_record(d: date, mode: str, rows: list[dict]) -> dict | None:
    """Daily row for local day d. `rows` may extend before the day (needed to
    see rain events up to 24 h earlier); only the day's own hours are summarised."""
    from pipeline import stress_index  # lazy: stress_index imports this module

    start, end = local_day_bounds(d)
    rows = [r for r in rows if r.get("mode", mode) == mode]
    day = [r for r in rows if start <= from_iso(r["hour_start"]) < end and (r.get("n_samples") or 0) > 0]
    if not day:
        return None
    rain = infer_rain(rows) if mode == "field" else {"status": "ok", "events": []}
    day_events = [e for e in rain["events"] if start <= from_iso(e["hour_start"]) < end]
    counts = stress_index.count_stress_hours(day, rain["events"])

    def vals(col):
        return [r[col] for r in day if r.get(col) is not None]

    def agg(col, fn):
        v = vals(col)
        return round(fn(v), 2) if v else None

    def mean(v):
        return sum(v) / len(v)

    return {
        "date": d.isoformat(), "mode": mode,
        "temp_min": agg("temp_min", min), "temp_mean": agg("temp_mean", mean), "temp_max": agg("temp_max", max),
        "hum_mean": agg("hum_mean", mean), "hum_max": agg("hum_max", max),
        "soil_min": agg("soil_min", min), "soil_mean": agg("soil_mean", mean), "soil_max": agg("soil_max", max),
        "rain_inferred": bool(day_events), "rain_events": len(day_events),
        "heat_hours": counts["heat"], "cold_hours": counts["cold"],
        "dry_hours": counts["dry"], "wet_hours": counts["wet"], "hours_logged": len(day),
    }


# ---------------------------------------------------------------- the store

class SensorHistoryStore:
    def __init__(self, path: str | Path | None = None, demo: bool | None = None, mode: str | None = None):
        if demo is None:
            demo = os.environ.get(ENV_DEMO, "").lower() in ("1", "true", "yes")
        self.demo = demo
        env_path = os.environ.get(ENV_DB_PATH)
        path = Path(path or env_path or (DEMO_DB_PATH if demo else DEFAULT_DB_PATH))
        self.path = path if path.is_absolute() else PROJECT_ROOT / path
        self._mode = mode or os.environ.get(ENV_MODE) or DEFAULT_MODE
        if self._mode not in MODES:
            self._mode = DEFAULT_MODE
        self._lock = threading.Lock()
        self._accs: dict[tuple[str, str], _Accumulator] = {}
        self._last_sample_ts: float | None = None
        self._queue: queue.Queue = queue.Queue()
        self._writer: threading.Thread | None = None
        self._writer_lock = threading.Lock()
        self.last_error: str | None = None
        self.rows_written = 0

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Loads the saved mode (if any). The writer thread starts lazily on first use."""
        try:
            conn = self._read_conn()
            if conn is not None:
                with conn:
                    row = conn.execute("SELECT value FROM meta WHERE key='mode'").fetchone()
                if row and row[0] in MODES:
                    self._mode = row[0]
                conn.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Sensor history: could not read saved mode: {exc}")

    def stop(self, timeout: float = 5.0) -> None:
        """Writes the in-progress hour(s) and stops the writer."""
        with self._lock:
            rows = [acc.to_row() for acc in self._accs.values()]
            self._accs.clear()
        for row in rows:
            self._enqueue(("hourly", row))
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join(timeout)
            self._writer = None

    def flush(self, timeout: float = 5.0) -> bool:
        """Waits until queued writes are done (tests, the seeder). True if drained."""
        deadline = time.time() + timeout
        while self._queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.01)
        return not self._queue.unfinished_tasks

    @property
    def writer_alive(self) -> bool:
        return self._writer is not None and self._writer.is_alive()

    # ------------------------------------------------------------ mode
    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self._mode = mode
        if not self.demo:
            self._enqueue(("meta", "mode", mode))

    # ------------------------------------------------------------ ingest (reader thread)
    def add_sample(self, payload: dict, ts: float | None = None) -> None:
        """One sensor line from the sketch. In-memory only; never blocks on the DB."""
        if self.demo:
            return
        ts = time.time() if ts is None else ts
        readings = _clean_readings(payload)
        hour = to_iso(hour_floor(ts))
        finished = []
        with self._lock:
            for key in [k for k in self._accs if k[0] != hour]:
                finished.append(self._accs.pop(key).to_row())
            acc = self._accs.setdefault((hour, self._mode), _Accumulator(hour, self._mode))
            acc.add(readings)
            if payload.get("pump_state") is True and self._last_sample_ts is not None:
                acc.pump_sampled += min(max(ts - self._last_sample_ts, 0.0), MAX_SAMPLE_GAP_S)
            self._last_sample_ts = ts
        for row in finished:
            self._enqueue(("hourly", row))

    def add_pump_event(self, seconds: float = PUMP_BURST_SECONDS, ts: float | None = None) -> None:
        """A spray command reached the relay: the pump runs `seconds`."""
        if self.demo:
            return
        hour = to_iso(hour_floor(time.time() if ts is None else ts))
        with self._lock:
            acc = self._accs.setdefault((hour, self._mode), _Accumulator(hour, self._mode))
            acc.pump_commanded += seconds

    # ------------------------------------------------------------ writer thread
    def _enqueue(self, item) -> None:
        with self._writer_lock:
            if self._writer is None or not self._writer.is_alive():
                self._writer = threading.Thread(target=self._writer_loop, name="sensor-history-writer", daemon=True)
                self._writer.start()
        self._queue.put(item)

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                self._handle(item)
                self.last_error = None
            except Exception as exc:  # noqa: BLE001 -- a DB problem must never kill this thread
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(f"Sensor history write failed ({self.path}): {self.last_error}")
            finally:
                self._queue.task_done()

    def _write_conn(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=5)
        conn.executescript(SCHEMA)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _handle(self, item) -> None:
        conn = self._write_conn()
        try:
            with conn:
                if item[0] == "hourly":
                    self._upsert_hourly(conn, item[1])
                    self._maybe_rollover(conn, item[1]["hour_start"])
                elif item[0] == "meta":
                    conn.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (item[1], item[2]))
        finally:
            conn.close()

    def _upsert_hourly(self, conn: sqlite3.Connection, row: dict) -> None:
        cur = conn.execute(f"SELECT {', '.join(HOURLY_COLUMNS)} FROM hourly WHERE hour_start=? AND mode=?",
                           (row["hour_start"], row["mode"]))
        existing = cur.fetchone()
        if existing:
            row = merge_hourly(dict(zip(HOURLY_COLUMNS, existing)), row)
        conn.execute(f"INSERT OR REPLACE INTO hourly VALUES ({', '.join('?' * len(HOURLY_COLUMNS))})",
                     [row.get(c) for c in HOURLY_COLUMNS])
        self.rows_written += 1

    def _maybe_rollover(self, conn: sqlite3.Connection, hour_iso: str) -> None:
        """At the first row of a new local day, writes daily rows for the days
        since the last rollover, then prunes old rows."""
        today = local_date(hour_iso)
        row = conn.execute("SELECT value FROM meta WHERE key='last_daily_date'").fetchone()
        last = date.fromisoformat(row[0]) if row else None
        if last is not None and today > last:
            d = last
            while d < today:
                for mode in MODES:
                    self._write_daily(conn, d, mode)
                d += timedelta(days=1)
        if last is None or today > last:
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('last_daily_date', ?)", (today.isoformat(),))
            self._prune(conn, from_iso(hour_iso), today)

    def _write_daily(self, conn: sqlite3.Connection, d: date, mode: str) -> None:
        rec = daily_record(d, mode, self._rows_for_day(conn, d, mode))
        if rec is not None:
            conn.execute(f"INSERT OR REPLACE INTO daily VALUES ({', '.join('?' * len(DAILY_COLUMNS))})",
                         [rec[c] for c in DAILY_COLUMNS])

    @staticmethod
    def _rows_for_day(conn: sqlite3.Connection, d: date, mode: str) -> list[dict]:
        start, end = local_day_bounds(d)
        ctx = start - timedelta(hours=24 + RAIN_WINDOW_H + 1)
        cur = conn.execute(f"SELECT {', '.join(HOURLY_COLUMNS)} FROM hourly WHERE mode=? AND hour_start>=? "
                           "AND hour_start<? ORDER BY hour_start", (mode, to_iso(ctx), to_iso(end)))
        return [dict(zip(HOURLY_COLUMNS, r)) for r in cur.fetchall()]

    @staticmethod
    def _prune(conn: sqlite3.Connection, now: datetime, today: date) -> None:
        conn.execute("DELETE FROM hourly WHERE hour_start < ?",
                     (to_iso(now - timedelta(days=HOURLY_RETENTION_DAYS)),))
        conn.execute("DELETE FROM daily WHERE date < ?",
                     ((today - timedelta(days=DAILY_RETENTION_DAYS)).isoformat(),))

    # ------------------------------------------------------------ bulk load (seeder)
    def bulk_load(self, rows: list[dict], replace: bool = True) -> None:
        """Synchronous write of many hourly rows plus all their daily rows. For
        scripts/seed_sensor_history.py and tests, not for the live backend."""
        conn = self._write_conn()
        try:
            with conn:
                if replace:
                    conn.execute("DELETE FROM hourly")
                    conn.execute("DELETE FROM daily")
                    conn.execute("DELETE FROM meta")
                for row in rows:
                    self._upsert_hourly(conn, row)
                dates = sorted({(local_date(r["hour_start"]), r["mode"]) for r in rows})
                for d, mode in dates:
                    self._write_daily(conn, d, mode)
                if dates:
                    conn.execute("INSERT OR REPLACE INTO meta VALUES ('last_daily_date', ?)",
                                 (dates[-1][0].isoformat(),))
                conn.execute("INSERT OR REPLACE INTO meta VALUES ('mode', ?)", (self._mode,))
        finally:
            conn.close()

    # ------------------------------------------------------------ reads (API threads)
    def _read_conn(self) -> sqlite3.Connection | None:
        """Read-only connection, or None when there is no database yet (never creates one)."""
        if not self.path.is_file():
            return None
        # as_uri() percent-encodes the path, so unusual characters can't break the URI.
        return sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)

    def hourly_rows(self, start: datetime, end: datetime, mode: str = "field",
                    include_current: bool = True) -> list[dict]:
        """Hourly rows with start <= hour_start < end, oldest first, including the
        in-progress hour from memory. Raises if the database exists but can't be read."""
        rows: dict[str, dict] = {}
        conn = self._read_conn()
        if conn is not None:
            try:
                cur = conn.execute(f"SELECT {', '.join(HOURLY_COLUMNS)} FROM hourly WHERE mode=? AND hour_start>=? "
                                   "AND hour_start<? ORDER BY hour_start", (mode, to_iso(start), to_iso(end)))
                rows = {r[0]: dict(zip(HOURLY_COLUMNS, r)) for r in cur.fetchall()}
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc):
                    raise
            finally:
                conn.close()
        if include_current:
            with self._lock:
                current = [acc.to_row() for (hour, m), acc in self._accs.items()
                           if m == mode and start <= from_iso(hour) < end]
            for row in current:
                rows[row["hour_start"]] = merge_hourly(rows[row["hour_start"]], row) \
                    if row["hour_start"] in rows else row
        return [rows[k] for k in sorted(rows)]

    def daily_rows(self, days: int, mode: str = "field", today: date | None = None) -> list[dict]:
        """The last `days` local days, oldest first. Past days come from the daily
        table (or are computed from hourly rows if missing); today is always
        computed on demand. Days with no data are omitted."""
        if today is None:
            today = local_date(to_iso(self.reference_now() - timedelta(minutes=1)))
        first = today - timedelta(days=days - 1)
        stored: dict[str, dict] = {}
        conn = self._read_conn()
        if conn is not None:
            try:
                cur = conn.execute(f"SELECT {', '.join(DAILY_COLUMNS)} FROM daily WHERE mode=? AND date>=? AND date<?",
                                   (mode, first.isoformat(), today.isoformat()))
                stored = {r[0]: dict(zip(DAILY_COLUMNS, r)) for r in cur.fetchall()}
            except sqlite3.OperationalError as exc:
                if "no such table" not in str(exc):
                    raise
            finally:
                conn.close()
        ctx_start = local_day_bounds(first)[0] - timedelta(hours=24 + RAIN_WINDOW_H + 1)
        hourly = self.hourly_rows(ctx_start, local_day_bounds(today)[1], mode)
        out = []
        d = first
        while d <= today:
            rec = stored.get(d.isoformat()) if d < today else None
            if rec is None:
                rec = daily_record(d, mode, hourly)
            if rec is not None:
                rec = dict(rec, rain_inferred=bool(rec["rain_inferred"]), partial=(d == today))
                out.append(rec)
            d += timedelta(days=1)
        return out

    def reference_now(self) -> datetime:
        """'Now' for ASI: the wall clock, or in demo mode the end of the seeded data
        (so a demo DB seeded days ago still shows its scenario)."""
        now = datetime.now(UTC)
        if not self.demo:
            return now
        conn = self._read_conn()
        if conn is None:
            return now
        try:
            row = conn.execute("SELECT MAX(hour_start) FROM hourly WHERE mode='field'").fetchone()
        finally:
            conn.close()
        return from_iso(row[0]) + timedelta(hours=1) if row and row[0] else now


# ---------------------------------------------------------------- process-wide store

_store: SensorHistoryStore | None = None
_store_lock = threading.Lock()


def get_store() -> SensorHistoryStore:
    """The backend's store (created on first use from the environment; touches no files)."""
    global _store
    with _store_lock:
        if _store is None:
            _store = SensorHistoryStore()
        return _store


def set_store(store: SensorHistoryStore | None) -> None:
    """Replaces the process-wide store (tests)."""
    global _store
    with _store_lock:
        _store = store
