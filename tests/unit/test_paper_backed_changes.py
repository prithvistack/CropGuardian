"""Changes backed by published sources; see IMPROVEMENTS.md."""

import pytest

from pipeline.cadri_engine import DISEASE_METADATA, compute_decision, discount_asi
from pipeline.warehouse_engine import compute_warehouse_decision


def asi(**contrib):
    total = sum(contrib.values())
    return {"asi": total, "status": "ok", "explanation": "Test stress.", "stress_note": "n",
            "components": {k: {"contribution": v} for k, v in contrib.items()}}


def decide(disease, stress):
    return compute_decision(disease, 0.9, 0.05, 0.05, 24, 85, 60, 540, asi=stress)


@pytest.mark.parametrize("disease", ["Tomato_Septoria_leaf_spot", "Tomato_Early_blight"])
def test_waterlogging_does_not_lower_wet_weather_diseases(disease):
    wet = decide(disease, asi(heat=0.0, wet=0.25))
    assert wet["cadri_adjusted"] == wet["cadri_raw"]


def test_heat_still_counts_and_the_text_says_what_was_left_out():
    both, heat = (decide("Tomato_Septoria_leaf_spot", asi(**c)) for c in ({"heat": 0.3, "wet": 0.25}, {"heat": 0.3}))
    assert both["cadri_adjusted"] == heat["cadri_adjusted"] < both["cadri_raw"]
    assert "Waterlogging was not counted" in both["reasoning"]
    assert "Waterlogging" not in heat["reasoning"]


def test_other_classes_are_unchanged():
    assert discount_asi("Tomato_Leaf_Mold", asi(heat=0.1, wet=0.25)) == 0.35


def test_recommended_storage_humidity_is_not_an_alarm():
    assert compute_warehouse_decision(20, 92, 30)["fan_action"] == "FAN_OFF"
    assert compute_warehouse_decision(20, 97, 30)["reasons"] == ["humidity_high"]


def test_late_blight_advice_does_not_recommend_metalaxyl():
    text = DISEASE_METADATA["Tomato_Late_blight"]["treatment"]
    assert "dimethomorph" in text and "Avoid relying on metalaxyl" in text
