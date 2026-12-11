"""How the hybrid severity reaches CADRI and /analyze: which Sv is used,
which classes get severity at all, the low-agreement caution, and the new
/analyze fields. No model needed (the detection pipeline is stubbed)."""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from pipeline import cadri_engine
from pipeline.cadri_engine import compute_decision, needs_severity

from test_severity import SIX_LESIONS, heat_over, make_leaf  # same folder; pytest puts it on sys.path

WEATHER = {"temperature": 18, "humidity": 92, "soil_moisture": 70, "air_quality": 580}
FIELDS = ("sv_hybrid", "sv_colour", "sv_gradcam", "sv_gradcam_legacy", "severity_agreement",
          "leaf_mask_source", "low_agreement", "severity_reason")
SEVERITY = {"sv_hybrid": 0.6, "sv_colour": 0.65, "sv_gradcam": 0.7, "sv_gradcam_legacy": 0.2,
            "agreement": 0.5, "leaf_mask_source": "mask", "low_agreement": False,
            "leaf_fraction": 0.4, "reason": None}


def decide(disease="Tomato_Late_blight", Sv=0.2, severity=None, confidence=0.95):
    return compute_decision(disease_class=disease, confidence=confidence, top2_confidence=0.02,
                            top2_class="Tomato_healthy", Sv=Sv, severity=severity, **WEATHER)


def test_needs_severity_only_for_spray_classes() -> None:
    assert needs_severity("Tomato_Late_blight") and needs_severity("Tomato_Cercospora_Leaf_Mold")
    assert not needs_severity("Tomato_Leaf_Miner")      # advisory
    assert not needs_severity("Tomato_healthy")         # none
    assert not needs_severity("Tomato_Not_A_Class")     # unknown


def test_colour_is_the_default_and_feeds_sv_colour_into_cadri() -> None:
    assert cadri_engine.SEVERITY_METHOD == "colour"
    result = decide(Sv=0.2, severity=SEVERITY)
    assert result["severity_score"] == 0.65 and result["cadri"] == decide(Sv=0.65)["cadri"]


def test_hybrid_method_feeds_sv_hybrid_into_cadri(monkeypatch) -> None:
    monkeypatch.setattr(cadri_engine, "SEVERITY_METHOD", "hybrid")
    hybrid = decide(Sv=0.2, severity=SEVERITY)
    same_sv = decide(Sv=0.6)
    assert hybrid["severity_score"] == 0.6
    assert hybrid["cadri"] == same_sv["cadri"] and hybrid["decision"] == same_sv["decision"]
    assert hybrid["sv_hybrid"] == 0.6 and hybrid["sv_gradcam_legacy"] == 0.2
    assert hybrid["severity_agreement"] == 0.5 and hybrid["leaf_mask_source"] == "mask"


def test_legacy_method_keeps_the_old_sv(monkeypatch) -> None:
    monkeypatch.setattr(cadri_engine, "SEVERITY_METHOD", "gradcam_legacy")
    result = decide(Sv=0.2, severity=SEVERITY)
    assert result["severity_score"] == 0.2
    assert result["cadri"] == decide(Sv=0.2)["cadri"]
    assert result["sv_hybrid"] == 0.6  # still reported


def test_error_severity_falls_back_to_legacy_value() -> None:
    error = dict(SEVERITY, sv_hybrid=0.2, sv_colour=None, agreement=None, leaf_mask_source="error",
                 reason="ValueError: no crop given")
    result = decide(Sv=0.2, severity=error)
    assert result["severity_score"] == 0.2 and result["leaf_mask_source"] == "error"
    assert result["severity_reason"] == "ValueError: no crop given"


@pytest.mark.parametrize("disease", ["Tomato_Leaf_Miner", "Tomato_healthy", "Tomato_Not_A_Class"])
def test_non_spray_classes_get_null_severity_fields_even_if_passed(disease) -> None:
    result = decide(disease=disease, severity=SEVERITY)
    assert all(result[f] is None for f in FIELDS)


def test_no_severity_gives_null_fields_and_the_old_output() -> None:
    result = decide(Sv=0.2)
    assert all(result[f] is None for f in FIELDS)
    assert result["severity_score"] == 0.2


def test_low_agreement_adds_a_caution_but_keeps_the_decision() -> None:
    ok = decide(severity=SEVERITY)
    low = decide(severity=dict(SEVERITY, agreement=0.05, low_agreement=True))
    assert low["decision"] == ok["decision"] and low["cadri"] == ok["cadri"]
    assert "inconsistent" in low["reasoning"] and "inconsistent" not in ok["reasoning"]
    assert low["reasoning"].startswith(ok["reasoning"])


def test_low_agreement_caution_also_on_the_no_sensor_path() -> None:
    result = compute_decision(disease_class="Tomato_Late_blight", confidence=0.95, top2_confidence=0.02,
                              Sv=0.2, severity=dict(SEVERITY, agreement=0.05, low_agreement=True))
    assert result["decision"] == "sensors_unavailable" and "inconsistent" in result["reasoning"]


# ---------------------------------------------------------------- /analyze


@dataclass
class Leaf:
    class_name: str
    class_confidence: float
    probabilities: dict
    severity_score: float = 0.1
    detection_confidence: float = 0.9
    box_xyxy: tuple = (0, 0, 10, 10)
    heatmap: object = None
    crop: object = None


@pytest.fixture
def analyze(monkeypatch):
    stub = types.ModuleType("src.cropguardian.inference.pipeline")
    stub.DiseasePipeline = object
    monkeypatch.setitem(sys.modules, "src.cropguardian.inference.pipeline", stub)
    module = importlib.reload(importlib.import_module("api.arduino_bridge")) \
        if "api.arduino_bridge" in sys.modules else importlib.import_module("api.arduino_bridge")
    bridge = module.bridge
    state = dict.fromkeys(module.SENSOR_FIELDS) | {"pump_state": False, "temperature": 18, "humidity": 92,
                                                    "soil_moisture": 70, "gas_level": 580}
    monkeypatch.setattr(bridge, "latest", lambda: dict(state))
    monkeypatch.setattr(bridge, "has_sensor_data", lambda: True)
    monkeypatch.setattr(bridge, "is_in_cooldown", lambda: False)
    monkeypatch.setattr(bridge, "cooldown_remaining_seconds", lambda: 0.0)
    monkeypatch.setattr(bridge, "send_command", lambda command: None)
    monkeypatch.setattr(bridge, "record_spray", lambda command: None)

    def _run(leaves):
        monkeypatch.setattr(module, "_get_pipeline", lambda: types.SimpleNamespace(run=lambda image: leaves))
        return module.analyze_image(Image.new("RGB", (8, 8)))

    return _run


def test_analyze_returns_hybrid_severity_for_a_spray_class(analyze) -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    leaf = Leaf("Tomato_Late_blight", 0.95, {"Tomato_Late_blight": 0.95, "Tomato_healthy": 0.05},
                heatmap=heat_over(SIX_LESIONS, 22), crop=Image.fromarray(img))
    result = analyze([leaf])
    out = result["leaves"][0]
    assert all(f in out for f in FIELDS)
    assert out["leaf_mask_source"] == "mask"
    assert abs(out["sv_hybrid"] - 0.19) < 0.03
    assert out["severity_score"] == out["sv_hybrid"]   # hybrid is what CADRI used
    assert out["sv_gradcam_legacy"] == 0.1


def test_analyze_gives_null_severity_for_advisory_classes(analyze) -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    leaf = Leaf("Tomato_Leaf_Miner", 0.95, {"Tomato_Leaf_Miner": 0.95, "Tomato_healthy": 0.05},
                heatmap=heat_over(SIX_LESIONS, 22), crop=Image.fromarray(img))
    out = analyze([leaf])["leaves"][0]
    assert out["decision"] == "advisory"
    assert all(out[f] is None for f in FIELDS)


def test_analyze_survives_a_leaf_without_crop(analyze) -> None:
    leaf = Leaf("Tomato_Late_blight", 0.95, {"Tomato_Late_blight": 0.95, "Tomato_healthy": 0.05},
                heatmap=np.ones((12, 12)))
    result = analyze([leaf])
    assert "error" not in result
    out = result["leaves"][0]
    assert out["leaf_mask_source"] == "error" and out["severity_score"] == 0.1
