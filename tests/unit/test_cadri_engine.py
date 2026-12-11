"""Tests for pipeline/cadri_engine.py: advisory classes, the precaution rule,
unknown classes, and that the spray-class CADRI/EIL path is unchanged.

fixtures/cadri_spray_baseline.json was generated from cadri_engine.py
*before* the advisory/precaution changes (spray classes + healthy, with and
without sensors, ambiguous and confident predictions), so the comparison
below is against the real previous output, not a re-derivation of it.
"""

import json
from pathlib import Path

import pytest

from pipeline import cadri_engine
from pipeline.cadri_engine import DISEASE_METADATA, PRECAUTION_MIN_ER, PRECAUTION_MIN_PROB, compute_decision

BASELINE = json.loads((Path(__file__).parent / "fixtures" / "cadri_spray_baseline.json").read_text())

# Conditions that strongly favour late blight (cool, saturated): Er(Late_blight) ~ 1.0.
LATE_BLIGHT_WEATHER = {"temperature": 18, "humidity": 92, "soil_moisture": 70, "air_quality": 580}
# Hot and dry: Er(Late_blight) well below 0.5.
DRY_WEATHER = {"temperature": 35, "humidity": 30, "soil_moisture": 20, "air_quality": 400}
NO_SENSORS = {"temperature": None, "humidity": None, "soil_moisture": None, "air_quality": None}
NEW_FIELDS = ("category", "action", "precautionary", "manual_inspection_recommended", "advisory",
              "top2_class", "top2_confidence")


def decide(disease, confidence, top2_class, top2_confidence, sensors, Sv=0.3):
    return compute_decision(disease_class=disease, confidence=confidence, top2_confidence=top2_confidence,
                            top2_class=top2_class, Sv=Sv, **sensors)


def test_weather_fixtures_sit_on_the_intended_side_of_the_er_threshold() -> None:
    assert cadri_engine.environmental_risk_score("Tomato_Late_blight", **LATE_BLIGHT_WEATHER) >= PRECAUTION_MIN_ER
    assert cadri_engine.environmental_risk_score("Tomato_Late_blight", **DRY_WEATHER) < PRECAUTION_MIN_ER


def test_advisory_top1_without_high_harm_runner_up_is_plain_advisory() -> None:
    result = decide("Tomato_Leaf_Miner", 0.85, "Tomato_Nutrient_Deficiency", 0.10, LATE_BLIGHT_WEATHER)
    assert result["decision"] == "advisory"
    assert result["action"] == "advisory" and result["category"] == "pest"
    assert result["precautionary"] is False
    assert result["manual_inspection_recommended"] is False
    advisory = result["advisory"]
    assert advisory["finding"] and advisory["why_no_spray"]
    assert 1 <= len(advisory["recommended_action"]) <= 3


def test_insect_damage_with_late_blight_runner_up_in_blight_weather_is_precautionary_light_spray() -> None:
    result = decide("Tomato_Insect_Damage", 0.62, "Tomato_Late_blight", 0.30, LATE_BLIGHT_WEATHER)
    assert result["decision"] == "light_spray"
    assert result["precautionary"] is True
    assert result["manual_inspection_recommended"] is True
    assert "Late Blight" in result["reasoning"] and "30%" in result["reasoning"]
    assert result["precaution"]["trigger_class"] == "Tomato_Late_blight"
    assert result["cadri"] is None and result["eil"] is None


def test_same_but_er_below_threshold_stays_advisory_with_manual_flag() -> None:
    result = decide("Tomato_Insect_Damage", 0.62, "Tomato_Late_blight", 0.30, DRY_WEATHER)
    assert result["decision"] == "advisory"
    assert result["precautionary"] is False
    assert result["manual_inspection_recommended"] is True
    assert "don't favour" in result["reasoning"]


def test_same_but_sensors_unavailable_stays_advisory_with_manual_flag() -> None:
    result = decide("Tomato_Insect_Damage", 0.62, "Tomato_Late_blight", 0.30, NO_SENSORS)
    assert result["decision"] == "advisory"
    assert result["precautionary"] is False
    assert result["manual_inspection_recommended"] is True
    assert "sensor data is unavailable" in result["reasoning"]


def test_late_blight_runner_up_below_min_prob_is_plain_advisory() -> None:
    below = PRECAUTION_MIN_PROB - 0.01
    result = decide("Tomato_Insect_Damage", 0.80, "Tomato_Late_blight", below, LATE_BLIGHT_WEATHER)
    assert result["decision"] == "advisory"
    assert result["precautionary"] is False
    assert result["manual_inspection_recommended"] is False


def test_early_blight_is_also_high_harm() -> None:
    weather = {"temperature": 26, "humidity": 85, "soil_moisture": 55, "air_quality": 520}
    result = decide("Tomato_Spotted_Wilt_Virus", 0.60, "Tomato_Early_blight", 0.32, weather)
    assert result["decision"] == "light_spray" and result["precautionary"] is True


def test_ambiguous_advisory_prediction_still_hits_the_confidence_gap_gate_first() -> None:
    result = decide("Tomato_Insect_Damage", 0.45, "Tomato_Late_blight", 0.40, LATE_BLIGHT_WEATHER)
    assert result["decision"] == "manual_inspection"
    assert result["precautionary"] is False
    assert result["cadri"] is None and result["eil"] is None


@pytest.mark.parametrize("case", BASELINE, ids=lambda c: f"{c['kwargs']['disease_class']}-{c['expected']['decision']}")
def test_spray_and_healthy_classes_match_the_pre_change_engine(case) -> None:
    result = compute_decision(**case["kwargs"])
    # One deliberate wording change since: weather far from the optimum no longer "partially matches" it.
    result["reasoning"] = result["reasoning"].replace("are far from optimal", "partially match optimal")
    # The Late Blight advice no longer recommends metalaxyl (see IMPROVEMENTS.md).
    result["reasoning"] = result["reasoning"].replace(
        DISEASE_METADATA["Tomato_Late_blight"]["treatment"],
        "Apply a systemic fungicide (e.g. metalaxyl + mancozeb) immediately and remove infected foliage.")
    assert {key: result[key] for key in case["expected"]} == case["expected"]
    assert all(field in result for field in NEW_FIELDS)
    assert result["precautionary"] is False
    assert result["advisory"] is None


def test_healthy_is_no_spray() -> None:
    result = decide("Tomato_healthy", 0.95, "Tomato_Leaf_Mold", 0.02, LATE_BLIGHT_WEATHER)
    assert result["decision"] == "no_spray"
    assert result["action"] == "none" and result["category"] == "healthy"


def test_unknown_class_is_manual_inspection_and_does_not_raise() -> None:
    result = decide("Tomato_Unknown_Thing", 0.90, "Tomato_Late_blight", 0.05, LATE_BLIGHT_WEATHER)
    assert result["decision"] == "manual_inspection"
    assert result["manual_inspection_recommended"] is True
    assert result["cadri"] is None and result["eil"] is None


@pytest.mark.parametrize("sensors", [LATE_BLIGHT_WEATHER, DRY_WEATHER, NO_SENSORS], ids=["humid", "dry", "no-sensors"])
def test_advisory_json_has_null_cadri_and_eil(sensors) -> None:
    for disease in ("Tomato_Leaf_Miner", "Tomato__Tomato_mosaic_virus", "Tomato_Nutrient_Deficiency"):
        result = decide(disease, 0.9, "Tomato_healthy", 0.05, sensors)
        assert result["decision"] == "advisory"
        assert result["cadri"] is None and result["eil"] is None
        serialised = json.loads(json.dumps(result))
        assert serialised["cadri"] is None and serialised["eil"] is None


def test_config_covers_all_15_classes_with_the_requested_actions() -> None:
    params = cadri_engine.PATHOGEN_PARAMS
    spray = {"Tomato_Early_blight", "Tomato_Late_blight", "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
             "Tomato__Target_Spot", "Tomato_Cercospora_Leaf_Mold", "Tomato_Bacterial_spot"}
    advisory = {"Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato_Leaf_Miner", "Tomato_Insect_Damage",
                "Tomato__Tomato_mosaic_virus", "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato_Spotted_Wilt_Virus",
                "Tomato_Nutrient_Deficiency"}
    assert len(params) == 15
    assert {k for k, p in params.items() if p["action"] == "spray"} == spray
    assert {k for k, p in params.items() if p["action"] == "advisory"} == advisory
    assert {k for k, p in params.items() if p["action"] == "none"} == {"Tomato_healthy"}
    assert cadri_engine.HIGH_HARM_CLASSES == {"Tomato_Late_blight", "Tomato_Early_blight"}


def _list_constant(path: str, name: str) -> list[str]:
    """Reads a module-level list literal without importing the module (predictor.py
    pulls in TFLite, training/v3/common.py pulls in Keras)."""
    import ast

    tree = ast.parse(Path(path).read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == name for t in n.targets))


def test_predictor_has_the_15_v3_classes_in_training_order() -> None:
    deployed = _list_constant("src/cropguardian/inference/predictor.py", "CLASS_NAMES")
    fifteen = (_list_constant("training/v3/common.py", "OLD_CLASS_NAMES")
               + _list_constant("training/v3/common.py", "NEW_CLASS_NAMES"))
    assert deployed == fifteen
    assert set(fifteen) == set(cadri_engine.PATHOGEN_PARAMS)
