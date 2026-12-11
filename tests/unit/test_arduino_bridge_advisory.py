"""Tests for api/arduino_bridge.py's analyze_image(): advisory decisions send
no relay command and are logged as their own event type; a precautionary
light_spray goes through the same command/cooldown path as any light spray.

The detection pipeline (YOLO + TFLite) is replaced with a stub module before
import, and the bridge's hardware methods are patched, so these run without
models, an Arduino, or a network socket.
"""

import importlib
import json
import logging
import sys
import types
from dataclasses import dataclass

import pytest
from PIL import Image


@dataclass
class FakeLeaf:
    class_name: str
    class_confidence: float
    probabilities: dict
    severity_score: float = 0.3
    detection_confidence: float = 0.9
    box_xyxy: tuple = (0, 0, 10, 10)


LATE_BLIGHT_SENSORS = {"temperature": 18, "humidity": 92, "soil_moisture": 70, "gas_level": 580}


@pytest.fixture
def bridge_module(monkeypatch):
    stub = types.ModuleType("src.cropguardian.inference.pipeline")
    stub.DiseasePipeline = object
    monkeypatch.setitem(sys.modules, "src.cropguardian.inference.pipeline", stub)
    module = importlib.reload(importlib.import_module("api.arduino_bridge")) \
        if "api.arduino_bridge" in sys.modules else importlib.import_module("api.arduino_bridge")
    return module


@pytest.fixture
def run(bridge_module, monkeypatch):
    """run(leaves, sensors=..., cooldown=False) -> (result, commands_sent, spray_records)."""

    def _run(leaves, sensors=LATE_BLIGHT_SENSORS, cooldown=False):
        sent, recorded = [], []
        bridge = bridge_module.bridge
        state = dict.fromkeys(bridge_module.SENSOR_FIELDS) | {"pump_state": False} | (sensors or {})
        monkeypatch.setattr(bridge, "latest", lambda: dict(state))
        monkeypatch.setattr(bridge, "has_sensor_data", lambda: sensors is not None)
        monkeypatch.setattr(bridge, "is_in_cooldown", lambda: cooldown)
        monkeypatch.setattr(bridge, "cooldown_remaining_seconds", lambda: 5.0 if cooldown else 0.0)
        monkeypatch.setattr(bridge, "send_command", sent.append)
        monkeypatch.setattr(bridge, "record_spray", recorded.append)
        monkeypatch.setattr(bridge_module, "_get_pipeline",
                            lambda: types.SimpleNamespace(run=lambda image: leaves))
        result = bridge_module.analyze_image(Image.new("RGB", (8, 8)))
        return result, sent, recorded

    return _run


def leaf(top1, p1, top2, p2):
    return FakeLeaf(top1, p1, {top1: p1, top2: p2, "Tomato_healthy": max(0.0, 1 - p1 - p2)})


def events(caplog):
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == "cropguardian.events"]


def test_advisory_sends_no_relay_command_and_logs_advisory_event(run, caplog) -> None:
    caplog.set_level(logging.INFO, logger="cropguardian.events")
    result, sent, recorded = run([leaf("Tomato_Leaf_Miner", 0.85, "Tomato_Nutrient_Deficiency", 0.10)])
    assert result["primary_decision"]["decision"] == "advisory"
    assert result["command_sent"] is None and sent == [] and recorded == []
    assert result["event_type"] == "advisory"
    assert [e["event"] for e in events(caplog)] == ["advisory"]


def test_precautionary_light_spray_uses_the_normal_light_spray_command_and_cooldown(run, caplog) -> None:
    caplog.set_level(logging.INFO, logger="cropguardian.events")
    result, sent, recorded = run([leaf("Tomato_Insect_Damage", 0.62, "Tomato_Late_blight", 0.30)])
    primary = result["primary_decision"]
    assert primary["decision"] == "light_spray" and primary["precautionary"] is True
    assert primary["top2_class"] == "Tomato_Late_blight"
    assert sent == ["SPRAY_LIGHT"] and recorded == ["SPRAY_LIGHT"]  # recorded -> same cooldown as any light spray
    assert result["event_type"] == "spray"
    assert events(caplog)[0]["precautionary"] is True


def test_precautionary_spray_is_skipped_during_cooldown_like_any_spray(run) -> None:
    result, sent, _ = run([leaf("Tomato_Insect_Damage", 0.62, "Tomato_Late_blight", 0.30)], cooldown=True)
    assert result["skipped"] is True and result["reason"] == "cooldown_active"
    assert sent == []


def test_advisory_without_sensors_still_sends_nothing(run) -> None:
    result, sent, _ = run([leaf("Tomato_Insect_Damage", 0.62, "Tomato_Late_blight", 0.30)], sensors=None)
    assert result["primary_decision"]["decision"] == "advisory"
    assert result["primary_decision"]["manual_inspection_recommended"] is True
    assert sent == []


def test_real_spray_on_another_leaf_outranks_an_advisory(run) -> None:
    result, sent, _ = run([
        leaf("Tomato_Leaf_Miner", 0.90, "Tomato_healthy", 0.05),
        leaf("Tomato_Late_blight", 0.97, "Tomato_Early_blight", 0.02),
    ])
    assert result["primary_decision"]["disease"] == "Late Blight"
    assert sent and sent[0].startswith("SPRAY_") and sent[0] != "SPRAY_OFF"
    assert result["event_type"] == "spray"


def test_unknown_class_from_model_is_manual_inspection_not_a_crash(run) -> None:
    result, sent, _ = run([leaf("Tomato_Some_New_Class", 0.90, "Tomato_healthy", 0.05)])
    assert "error" not in result
    assert result["primary_decision"]["decision"] == "manual_inspection"
    assert sent == ["SPRAY_OFF"]
    assert result["event_type"] is None
