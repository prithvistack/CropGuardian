"""Sensor history, rain inference, the Abiotic Stress Index and its CADRI
integration. No model, Arduino or network needed: scenario data comes from
scripts/seed_sensor_history.py's generator, the bridge talks to a local
fake TCP "router", and the detection pipeline module is stubbed."""

from __future__ import annotations

import importlib
import importlib.util
import json
import socket
import sys
import threading
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pipeline import cadri_engine, sensor_history
from pipeline.cadri_engine import compute_decision
from pipeline.sensor_history import SensorHistoryStore, infer_rain, to_iso
from pipeline.stress_index import ASI_CAP, compute_asi

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("seed_sensor_history", ROOT / "scripts" / "seed_sensor_history.py")
seed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed)

END = datetime(2026, 12, 5, 12, tzinfo=timezone.utc)
HOT_DRY = {"temperature": 36, "humidity": 40, "soil_moisture": 55, "air_quality": 400}
NO_SENSORS = {"temperature": None, "humidity": None, "soil_moisture": None, "air_quality": None}


def scenario_asi(tmp_path, name, days=7):
    store = SensorHistoryStore(tmp_path / f"{name}.db", demo=False)
    store.bulk_load(seed.generate(name, days, end=END))
    return compute_asi(now=END, store=store)


@pytest.fixture
def heatwave(tmp_path):
    return scenario_asi(tmp_path, "heatwave")


# ---------------------------------------------------------------- rain inference

def hours(n, overrides_by_index=None):
    """n quiet hourly rows ending at END; overrides_by_index = {i: {col: value}}."""
    overrides_by_index = overrides_by_index or {}
    rows = []
    for i in range(n):
        row = {"hour_start": to_iso(END - timedelta(hours=n - i)), "mode": "field", "n_samples": 1800,
               "temp_mean": 26.0, "temp_min": 25.5, "temp_max": 26.5, "hum_mean": 70.0, "hum_min": 68.0,
               "hum_max": 72.0, "soil_mean": 50.0, "soil_min": 49.8, "soil_max": 50.2, "gas_mean": 280.0,
               "gas_max": 300.0, "pump_on_seconds": 0.0}
        row.update(overrides_by_index.get(i, {}))
        rows.append(row)
    return rows


RAIN_HOUR = {"soil_max": 68.0, "soil_mean": 62.0, "hum_max": 95.0, "temp_min": 22.0}


def test_soil_spike_humid_and_cooler_is_rain() -> None:
    result = infer_rain(hours(8, {4: RAIN_HOUR}))
    assert result["status"] == "ok"
    assert [e["hour_start"] for e in result["events"]] == [to_iso(END - timedelta(hours=4))]


def test_same_spike_with_the_pump_on_is_not_rain() -> None:
    assert infer_rain(hours(8, {4: dict(RAIN_HOUR, pump_on_seconds=300.0)}))["events"] == []


def test_pump_in_the_hour_before_also_blocks_rain() -> None:
    assert infer_rain(hours(8, {3: {"pump_on_seconds": 5.0}, 4: RAIN_HOUR}))["events"] == []


def test_spike_without_humidity_is_not_rain() -> None:
    assert infer_rain(hours(8, {4: dict(RAIN_HOUR, hum_max=70.0)}))["events"] == []


def test_spike_without_cooling_is_not_rain() -> None:
    assert infer_rain(hours(8, {4: dict(RAIN_HOUR, temp_min=25.5)}))["events"] == []


def test_missing_hours_break_the_window() -> None:
    rows = hours(8, {4: RAIN_HOUR})
    del rows[3]  # the hour before the spike
    assert infer_rain(rows)["events"] == []


def test_moving_sensor_disables_rain_inference(monkeypatch) -> None:
    monkeypatch.setattr(sensor_history, "SENSOR_STATIONARY", False)
    result = infer_rain(hours(8, {4: RAIN_HOUR}))
    assert result["status"] == "unavailable" and result["events"] == [] and result["reason"]


def test_seeded_rain_scenario_finds_its_two_rains_but_not_the_pump_runs(tmp_path) -> None:
    rows = seed.generate("rain", 7, end=END)
    events = infer_rain(rows)["events"]
    assert len(events) == 2
    pump_hours = {r["hour_start"] for r in rows if r["pump_on_seconds"] > 0}
    assert pump_hours and not pump_hours & {e["hour_start"] for e in events}


@pytest.mark.parametrize("name", sorted(seed.SCENARIOS))
def test_pump_runs_never_count_as_rain_in_any_scenario(name) -> None:
    rows = seed.generate(name, 7, end=END)
    pump_starts = {datetime.strptime(r["hour_start"], "%Y-%m-%dT%H:%M:%SZ") for r in rows if r["pump_on_seconds"]}
    for e in infer_rain(rows)["events"]:
        start = datetime.strptime(e["hour_start"], "%Y-%m-%dT%H:%M:%SZ")
        assert all(abs((start - p).total_seconds()) > 3 * 3600 for p in pump_starts)


# ---------------------------------------------------------------- ASI

def test_normal_week_has_asi_near_zero(tmp_path) -> None:
    asi = scenario_asi(tmp_path, "normal")
    assert asi["status"] == "ok" and asi["asi"] < 0.05
    assert asi["rain_events"] == []


def test_heatwave_is_dominated_by_heat_and_capped(heatwave) -> None:
    assert heatwave["status"] == "ok" and heatwave["dominant"] == "heat"
    c = heatwave["components"]
    assert c["heat"]["contribution"] == max(v["contribution"] for v in c.values())
    assert 0 < heatwave["asi"] <= ASI_CAP
    assert "above 35 °C" in heatwave["explanation"]


@pytest.mark.parametrize("name, dominant", [("drought", "dry"), ("rain", "wet"), ("waterlogged", "wet")])
def test_other_scenarios_hit_the_right_component(tmp_path, name, dominant) -> None:
    asi = scenario_asi(tmp_path, name)
    assert asi["dominant"] == dominant and 0 < asi["asi"] <= ASI_CAP


def test_asi_is_capped_even_when_every_stress_saturates(tmp_path, monkeypatch) -> None:
    rows = hours(120, {i: {"temp_max": 40.0, "temp_min": 5.0, "soil_mean": 10.0} for i in range(120)})
    store = SensorHistoryStore(tmp_path / "all.db", demo=False)
    store.bulk_load(rows)
    asi = compute_asi(now=END, store=store)
    assert asi["asi"] == ASI_CAP


def test_less_than_24h_of_history_gives_zero(tmp_path) -> None:
    store = SensorHistoryStore(tmp_path / "short.db", demo=False)
    store.bulk_load(seed.generate("heatwave", 7, end=END)[-20:])
    asi = compute_asi(now=END, store=store)
    assert asi["asi"] == 0.0 and asi["status"] == "insufficient_history" and asi["hours_logged"] == 20


def test_no_database_at_all_is_insufficient_history_not_an_error(tmp_path) -> None:
    asi = compute_asi(now=END, store=SensorHistoryStore(tmp_path / "missing.db", demo=False))
    assert asi["status"] == "insufficient_history" and asi["asi"] == 0.0
    assert not (tmp_path / "missing.db").exists()  # reads never create the file


def test_warehouse_rows_are_ignored(tmp_path) -> None:
    rows = [dict(r, mode="warehouse") for r in seed.generate("heatwave", 7, end=END)]
    store = SensorHistoryStore(tmp_path / "wh.db", demo=False)
    store.bulk_load(rows)
    assert compute_asi(now=END, store=store)["status"] == "insufficient_history"


def test_demo_store_evaluates_at_the_end_of_the_seeded_data(tmp_path) -> None:
    db = tmp_path / "demo.db"
    SensorHistoryStore(db, demo=False).bulk_load(seed.generate("heatwave", 7, end=END - timedelta(days=20)))
    demo = SensorHistoryStore(db, demo=True)
    assert compute_asi(store=demo)["dominant"] == "heat"
    demo.add_sample({"temperature": 50.0})  # demo mode never records live samples
    assert demo.hourly_rows(END - timedelta(days=60), END + timedelta(days=1))[-1]["n_samples"] == 1800


# ---------------------------------------------------------------- live accumulation

def test_samples_become_hourly_rows_and_pump_seconds(tmp_path) -> None:
    store = SensorHistoryStore(tmp_path / "live.db", demo=False)
    t0 = END.timestamp()
    for k in range(30):  # one minute of 2 s samples, pump on for the last 10 of them
        store.add_sample({"temperature": 30 + k % 3, "humidity": 60, "soil_moisture": 40, "gas_level": 300,
                          "pump_state": k >= 20}, ts=t0 + 2 * k)
    store.add_sample({"humidity": 61}, ts=t0 + 3600)  # next hour -> the first is written
    assert store.flush()
    [row] = store.hourly_rows(END, END + timedelta(hours=1), include_current=False)
    assert row["n_samples"] == 30 and row["temp_min"] == 30 and row["temp_max"] == 32
    assert row["pump_on_seconds"] == 20.0  # 10 samples reporting the pump on, 2 s each
    # the in-progress hour is visible before it is written; a DHT failure leaves temperature empty
    current = store.hourly_rows(END + timedelta(hours=1), END + timedelta(hours=2))
    assert current[0]["n_samples"] == 1 and current[0]["temp_mean"] is None


def test_relay_pump_event_and_restart_merge(tmp_path) -> None:
    db = tmp_path / "restart.db"
    t0 = END.timestamp()
    first = SensorHistoryStore(db, demo=False)
    first.add_sample({"temperature": 20, "soil_moisture": 40}, ts=t0 + 10)
    first.add_pump_event(ts=t0 + 11)
    first.stop()  # board shuts down mid-hour
    second = SensorHistoryStore(db, demo=False)
    second.add_sample({"temperature": 30, "soil_moisture": 40}, ts=t0 + 1200)
    second.stop()
    [row] = second.hourly_rows(END, END + timedelta(hours=1))
    assert row["n_samples"] == 2 and row["temp_mean"] == 25 and row["pump_on_seconds"] == 5.0


def test_daily_rollover_writes_a_day_and_history_has_it(tmp_path) -> None:
    store = SensorHistoryStore(tmp_path / "days.db", demo=False)
    t = datetime(2026, 12, 3, 0, tzinfo=timezone.utc)
    for h in range(40):
        store.add_sample({"temperature": 36, "humidity": 40, "soil_moisture": 50},
                         ts=(t + timedelta(hours=h)).timestamp())
    store.stop()
    days = store.daily_rows(3, today=datetime(2026, 12, 4).date())
    assert [d["date"] for d in days] == ["2026-12-03", "2026-12-04"]
    assert days[0]["heat_hours"] == days[0]["hours_logged"] and days[0]["partial"] is False


# ---------------------------------------------------------------- CADRI

def decide(disease, confidence, Sv, asi, sensors=HOT_DRY, severity=None):
    return compute_decision(disease_class=disease, confidence=confidence, top2_confidence=0.02,
                            top2_class="Tomato_healthy", Sv=Sv, asi=asi, severity=severity, **sensors)


def test_weak_evidence_in_a_heatwave_lowers_cadri(heatwave) -> None:
    r = decide("Tomato_Septoria_leaf_spot", 0.75, 0.3, heatwave)
    assert r["asi_relevance"] == 1.0
    assert r["cadri_adjusted"] < r["cadri_raw"] and r["cadri"] == r["cadri_adjusted"]
    assert abs(r["cadri_adjusted"] - r["cadri_raw"] * (1 - heatwave["asi"])) < 1e-3
    assert r["asi"] == heatwave["asi"] and r["asi_status"] == "ok" and r["asi_components"]
    assert "lowered by 35%" in r["reasoning"]


def test_clear_late_blight_is_never_discounted(heatwave) -> None:
    r = decide("Tomato_Late_blight", 0.9, 0.3, heatwave)
    assert r["asi_relevance"] == 0.0 and r["cadri_adjusted"] == r["cadri_raw"]
    assert "Field stress" not in r["reasoning"]


def test_strong_evidence_for_a_non_high_harm_class_gets_half_relevance(heatwave) -> None:
    severity = {"sv_hybrid": 0.3, "low_agreement": False, "agreement": 0.6, "leaf_mask_source": "mask"}
    r = decide("Tomato_Septoria_leaf_spot", 0.9, 0.3, heatwave, severity=severity)
    assert r["asi_relevance"] == 0.5
    assert abs(r["cadri_adjusted"] - r["cadri_raw"] * (1 - 0.5 * heatwave["asi"])) < 1e-3


@pytest.mark.parametrize("why, kwargs", [
    ("minor severity", dict(Sv=0.05)),
    ("low agreement", dict(severity={"sv_hybrid": 0.3, "low_agreement": True, "agreement": 0.05})),
])
def test_other_weak_evidence_gets_full_relevance(heatwave, why, kwargs) -> None:
    args = dict(Sv=0.3) | kwargs
    assert decide("Tomato_Septoria_leaf_spot", 0.9, asi=heatwave, **args)["asi_relevance"] == 1.0


def test_high_harm_fallback_list_when_config_lacks_the_flag(monkeypatch) -> None:
    params = dict(cadri_engine.PATHOGEN_PARAMS)
    params["Tomato_Late_blight"] = {k: v for k, v in params["Tomato_Late_blight"].items() if k != "high_harm"}
    monkeypatch.setattr(cadri_engine, "PATHOGEN_PARAMS", params)
    assert cadri_engine.asi_relevance("Tomato_Late_blight", 0.9, 0.3) == 0.0


def test_sensors_unavailable_skips_asi_and_keeps_old_output(heatwave) -> None:
    with_asi = decide("Tomato_Septoria_leaf_spot", 0.75, 0.3, heatwave, sensors=NO_SENSORS)
    without = decide("Tomato_Septoria_leaf_spot", 0.75, 0.3, None, sensors=NO_SENSORS)
    assert with_asi["asi"] is None and with_asi["asi_status"] == "sensors_unavailable"
    assert with_asi["decision"] == without["decision"] == "sensors_unavailable"
    assert with_asi["cadri"] == without["cadri"] and with_asi["reasoning"] == without["reasoning"]


def test_asi_flips_a_light_spray_to_no_spray_and_says_so(heatwave) -> None:
    raw = decide("Tomato_Septoria_leaf_spot", 0.75, 0.073, None)
    flipped = decide("Tomato_Septoria_leaf_spot", 0.75, 0.073, heatwave)
    assert raw["decision"] == "light_spray"
    assert flipped["decision"] == "no_spray"
    assert flipped["cadri_raw"] == raw["cadri"] and flipped["cadri"] < flipped["eil"] < raw["cadri"]
    assert "would have been light spray" in flipped["reasoning"] and "no spray" in flipped["reasoning"]


def test_insufficient_history_changes_nothing(tmp_path) -> None:
    store = SensorHistoryStore(tmp_path / "short.db", demo=False)
    asi = compute_asi(now=END, store=store)
    base = decide("Tomato_Septoria_leaf_spot", 0.75, 0.073, None)
    r = decide("Tomato_Septoria_leaf_spot", 0.75, 0.073, asi)
    assert r["asi_status"] == "insufficient_history" and r["decision"] == base["decision"] == "light_spray"
    assert r["cadri"] == base["cadri"] and r["reasoning"] == base["reasoning"]


def test_advisory_in_a_heatwave_gets_a_stress_note_but_same_decision(heatwave) -> None:
    calm = decide("Tomato_Nutrient_Deficiency", 0.9, 0.3, None)
    hot = decide("Tomato_Nutrient_Deficiency", 0.9, 0.3, heatwave)
    assert hot["decision"] == calm["decision"] == "advisory"
    assert "Recent heat stress may also explain this discoloration" in hot["reasoning"]
    assert hot["advisory"]["stress_note"].startswith("Recent heat stress")
    assert "stress_note" not in cadri_engine.PATHOGEN_PARAMS["Tomato_Nutrient_Deficiency"]["advisory"]
    assert hot["cadri"] is None and hot["asi"] == heatwave["asi"]


def test_healthy_in_a_heatwave_gets_the_note_too(heatwave) -> None:
    r = decide("Tomato_healthy", 0.95, 0.1, heatwave)
    assert r["decision"] == "no_spray" and "heat stress" in r["reasoning"] and r["asi_relevance"] is None


def test_json_fields_present_everywhere(heatwave) -> None:
    fields = ("cadri_raw", "cadri_adjusted", "asi", "asi_relevance", "asi_status", "asi_components",
              "stress_explanation")
    for disease in ("Tomato_Septoria_leaf_spot", "Tomato_Leaf_Miner", "Tomato_healthy", "Tomato_Unknown"):
        r = decide(disease, 0.9, 0.3, heatwave)
        assert all(f in r for f in fields), disease
        json.dumps(r)


# ---------------------------------------------------------------- API / DB failure


@pytest.fixture
def bridge_module(monkeypatch):
    stub = types.ModuleType("src.cropguardian.inference.pipeline")
    stub.DiseasePipeline = object
    monkeypatch.setitem(sys.modules, "src.cropguardian.inference.pipeline", stub)
    return importlib.reload(importlib.import_module("api.arduino_bridge")) \
        if "api.arduino_bridge" in sys.modules else importlib.import_module("api.arduino_bridge")


def fake_router(lines_sent: threading.Event):
    """A one-connection TCP server standing in for the Arduino router: streams sensor JSON every 50 ms."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    stop = threading.Event()

    def serve():
        conn, _ = server.accept()
        k = 0
        while not stop.is_set():
            line = {"temperature": 25.0 + k % 5, "humidity": 60, "soil_moisture": 40, "gas_level": 300,
                    "fan_state": False, "pump_state": False}
            try:
                conn.sendall((json.dumps(line) + "\n").encode())
            except OSError:
                break
            k += 1
            if k > 5:
                lines_sent.set()
            time.sleep(0.05)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    return server.getsockname()[1], stop


def test_db_failure_keeps_the_sensor_thread_running_and_api_answers_200(tmp_path, bridge_module) -> None:
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    broken = SensorHistoryStore(blocker / "history.db", demo=False)  # parent is a file: every write fails
    sensor_history.set_store(broken)
    broken.add_sample({"temperature": 20}, ts=time.time() - 3600)  # an old hour, flushed by the next live line

    sent = threading.Event()
    port, stop_router = fake_router(sent)
    bridge = bridge_module.ArduinoBridge(port=port)
    bridge.start()
    try:
        assert sent.wait(5)
        assert broken.flush(5)
        deadline = time.time() + 5
        while broken.last_error is None and time.time() < deadline:
            time.sleep(0.02)
        assert broken.last_error is not None  # the write failed ...
        before = bridge.latest()["last_updated"]
        time.sleep(1.2)
        assert bridge._reader_thread.is_alive()  # ... but the reader thread carries on
        assert bridge.latest()["temperature"] is not None
        assert bridge.latest()["last_updated"] != before

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from api.stress_router import router

        app = FastAPI()
        app.include_router(router, prefix="/stress")
        client = TestClient(app)
        current = client.get("/stress/current")
        assert current.status_code == 200 and current.json()["status"] == "error"
        assert current.json()["asi"] is None and current.json()["error"]
        history = client.get("/stress/history", params={"days": 500})
        assert history.status_code == 200 and history.json()["days"] == 60
    finally:
        stop_router.set()
        bridge.stop()


def test_stress_endpoints_with_seeded_data(tmp_path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api.stress_router import router

    db = tmp_path / "demo.db"
    SensorHistoryStore(db, demo=False).bulk_load(seed.generate("rain", 7, end=END))
    sensor_history.set_store(SensorHistoryStore(db, demo=True))
    app = FastAPI()
    app.include_router(router, prefix="/stress")
    client = TestClient(app)
    current = client.get("/stress/current").json()
    assert current["status"] == "ok" and current["dominant"] == "wet" and len(current["rain_events"]) == 2
    records = client.get("/stress/history").json()["records"]
    assert len(records) >= 7 and sum(r["rain_events"] for r in records) == 2
    assert client.post("/stress/mode", json={"mode": "warehouse"}).json()["mode"] == "warehouse"
    assert client.post("/stress/mode", json={"mode": "garage"}).status_code == 422


def test_analyze_passes_asi_through(bridge_module, tmp_path, monkeypatch) -> None:
    db = tmp_path / "hw.db"
    SensorHistoryStore(db, demo=False).bulk_load(seed.generate("heatwave", 7, end=END))
    sensor_history.set_store(SensorHistoryStore(db, demo=True))
    leaf = types.SimpleNamespace(
        class_name="Tomato_Septoria_leaf_spot", class_confidence=0.75,
        probabilities={"Tomato_Septoria_leaf_spot": 0.75, "Tomato_healthy": 0.25},
        severity_score=0.073, detection_confidence=0.9, box_xyxy=(0, 0, 10, 10), heatmap=None, crop=None)
    bridge = bridge_module.bridge
    state = dict.fromkeys(bridge_module.SENSOR_FIELDS) | {"pump_state": False, "temperature": 36, "humidity": 40,
                                                          "soil_moisture": 55, "gas_level": 400}
    sent = []
    monkeypatch.setattr(bridge, "latest", lambda: dict(state))
    monkeypatch.setattr(bridge, "has_sensor_data", lambda: True)
    monkeypatch.setattr(bridge, "is_in_cooldown", lambda: False)
    monkeypatch.setattr(bridge, "send_command", sent.append)
    monkeypatch.setattr(bridge, "record_spray", lambda c: None)
    monkeypatch.setattr(bridge_module, "_get_pipeline", lambda: types.SimpleNamespace(run=lambda image: [leaf]))
    from PIL import Image

    out = bridge_module.analyze_image(Image.new("RGB", (8, 8)))["leaves"][0]
    assert out["asi_status"] == "ok" and out["asi"] == 0.35
    assert out["decision"] == "no_spray" and sent == ["SPRAY_OFF"]
