"""CADRI (Context-Aware Disease Risk Index) and EIL (Economic Injury Level)
decision engine.

Sits after the YOLOv8 -> EfficientNetV2 -> Grad-CAM pipeline
(src/cropguardian/inference/pipeline.py) and turns its per-leaf outputs,
plus live sensor readings, into a spray / monitor / manual-inspection
decision.

    Er(d)  = sum_k w_k * exp(-(x_k - mu_k_d)^2 / (2 * sigma_k_d^2))
             -- how closely current sensor readings match pathogen d's
             optimal conditions, per sensor k in {temp, humidity, soil, air}.

    CADRI  = Cd * [alpha * Sv + (1 - alpha) * Er(d)]
             -- classifier confidence scaling a severity/environment blend.

    EIL    = C_treatment / (V_per_plant * D * K)
             -- the infection level at which treatment cost equals the
             yield loss it prevents; standard IPM economic-injury-level form.

All disease-specific numbers (mu/sigma/weights/D/K) live in
configs/pathogen_params.json, keyed by the exact class names EfficientNetV2
emits (src/cropguardian/inference/predictor.py:CLASS_NAMES) so this module can be fed the real
pipeline output with no translation step. Classes are looked up by name, so
the same engine serves the 10-class and the 15-class model.

Each class also has an "action" in that config:
    spray     -> the CADRI/EIL flow below (unchanged).
    none      -> healthy; same flow, which always ends in no_spray.
    advisory  -> pests, viruses, nutrient deficiency: no CADRI/EIL and no
                 relay command, just the class's advisory text -- except the
                 precaution rule (see PRECAUTION_* below) may still order a
                 light spray when a high-harm disease is the runner-up.
An unknown class name never raises; it comes back as manual_inspection.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATHOGEN_PARAMS_PATH = PROJECT_ROOT / "configs" / "pathogen_params.json"

DEFAULT_ALPHA = 0.5
DEFAULT_TREATMENT_COST_PER_PLANT = 5.0  # Rs
DEFAULT_MSP_PER_QUINTAL = 8500.0  # Rs per quintal (100kg), tomato MSP-equivalent
AVERAGE_YIELD_KG_PER_PLANT = 2.0

CONFIDENCE_GAP_THRESHOLD = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.60

# CADRI/EIL ratio cutoffs for spray intensity. Not specified beyond "based on
# how far CADRI exceeds EIL" -- a reasonable, tunable default banding.
FULL_SPRAY_RATIO = 2.5
MODERATE_SPRAY_RATIO = 1.5

# --- Precaution rule: tune here ---------------------------------------------
# When the top-1 class is an advisory class (pest/virus/nutrient) but the
# runner-up is a high-harm disease, a missed blight costs far more than one
# unnecessary light spray. So: if the top-2 class is high_harm, its
# probability >= PRECAUTION_MIN_PROB, and sensors show conditions that favour
# it (Er(top-2) >= PRECAUTION_MIN_ER), order a precautionary light_spray and
# ask for manual inspection. Otherwise stay advisory, still asking for
# inspection.
# Which classes count as high-harm is the "high_harm" flag per class in
# configs/pathogen_params.json (edit it there); HIGH_HARM_CLASSES below is
# derived from it at import time.
# 0.20 was chosen over 0.10 from artifacts/v3_ext_analysis/report.txt (v3_ext,
# YOLO crops, Tomato-Village test): 10 of 37 missed blights rescued for 10 false
# triggers, against 17 for 20 at 0.10. These are upper bounds, since the Er
# check also has to pass. Re-read it when the classifier changes.
PRECAUTION_MIN_PROB = 0.20
PRECAUTION_MIN_ER = 0.5
# ----------------------------------------------------------------------------

# --- Severity (Sv) source: tune here ----------------------------------------
# "colour"         -> Sv = sv_colour from pipeline/severity.py: discoloured share
#                     of the leaf. Grad-CAM is the explanation and a cross-check.
# "hybrid"         -> Sv = sv_hybrid: only the discoloured area inside the Grad-CAM
#                     gate. Reads far too low on badly diseased leaves (a leaf that
#                     was almost all dead scored 0.1-0.3), because the model looks
#                     at part of a lesion, not all of it.
# "gradcam_legacy" -> Sv = the original Grad-CAM fraction of the whole crop.
# Either way the CADRI/EIL formulas are the same; only the Sv fed in changes.
# The hybrid severity is only computed for classes whose action is in
# SEVERITY_ACTIONS; advisory and healthy classes get null severity fields.
SEVERITY_METHOD = "colour"
SEVERITY_ACTIONS = frozenset({"spray"})
# ----------------------------------------------------------------------------
SEVERITY_METHODS = ("colour", "hybrid", "gradcam_legacy")
if SEVERITY_METHOD not in SEVERITY_METHODS:
    raise ValueError(f"SEVERITY_METHOD {SEVERITY_METHOD!r} not in {SEVERITY_METHODS}")
# pipeline/severity.py result key -> /analyze JSON key
SEVERITY_FIELDS = {
    "sv_hybrid": "sv_hybrid",
    "sv_colour": "sv_colour",
    "sv_gradcam": "sv_gradcam",
    "sv_gradcam_legacy": "sv_gradcam_legacy",
    "agreement": "severity_agreement",
    "leaf_mask_source": "leaf_mask_source",
    "low_agreement": "low_agreement",
    "reason": "severity_reason",
}

# --- Abiotic Stress Index (ASI) integration: tune here ----------------------
# ASI (pipeline/stress_index.py, 0..0.6) discounts CADRI on the spray path:
#     cadri_adjusted = cadri_raw * (1 - asi * relevance)
# relevance = ASI_RELEVANCE_WEAK when the visual evidence is weak (severity
# below SV_MINOR, confidence below CONF_STRONG, or low Grad-CAM/colour
# agreement), else ASI_RELEVANCE_STRONG -- and 0 for a high-harm class seen
# with confidence >= CONF_STRONG (stress never explains away a clear blight).
# Engineering estimates, not calibrated.
SV_MINOR = 0.10
CONF_STRONG = 0.80
ASI_RELEVANCE_WEAK = 1.0
ASI_RELEVANCE_STRONG = 0.5
# Wet weather favours these diseases (UConn Extension IPM, "Forecasting Models to Time
# Tomato Fungicides"), so waterlogging hours must not lower their risk score.
WET_FAVOURED = frozenset({"Tomato_Early_blight", "Tomato_Septoria_leaf_spot"})
ASI_NOTE_MIN = 0.2   # advisory/healthy results mention stress when ASI >= this
# Used only if a config entry lacks "high_harm".
FALLBACK_HIGH_HARM = frozenset({"Tomato_Late_blight", "Tomato_Early_blight"})
# ----------------------------------------------------------------------------

CATEGORIES = {"fungal", "bacterial", "viral", "pest", "abiotic", "healthy"}
ACTIONS = {"spray", "advisory", "none"}
NUMERIC_PARAMS = (
    "mu_temp", "sigma_temp", "mu_humidity", "sigma_humidity", "mu_soil", "sigma_soil",
    "mu_air", "sigma_air", "w_temp", "w_humidity", "w_soil", "w_air", "D", "K",
)

# Display name / scientific name / treatment text for the human-readable
# "reasoning" string -- kept separate from pathogen_params.json since that
# file's schema is numeric-only per the design spec.
DISEASE_METADATA = {
    "Tomato_Bacterial_spot": {
        "display_name": "Bacterial Spot",
        "scientific_name": "Xanthomonas spp.",
        "treatment": "Apply a copper-based bactericide. Avoid overhead irrigation and working with wet foliage.",
    },
    "Tomato_Early_blight": {
        "display_name": "Early Blight",
        "scientific_name": "Alternaria solani",
        "treatment": "Apply Mancozeb 2.5g/L on leaf undersides. Avoid overhead irrigation.",
    },
    "Tomato_Late_blight": {
        "display_name": "Late Blight",
        "scientific_name": "Phytophthora infestans",
        "treatment": "Apply a late-blight fungicide (e.g. dimethomorph + mancozeb, following the label) immediately and remove infected foliage. Avoid relying on metalaxyl: most Indian strains tested resist it.",
    },
    "Tomato_Leaf_Mold": {
        "display_name": "Leaf Mold",
        "scientific_name": "Passalora fulva",
        "treatment": "Increase ventilation, keep humidity below 85%, and apply a preventive fungicide.",
    },
    "Tomato_Septoria_leaf_spot": {
        "display_name": "Septoria Leaf Spot",
        "scientific_name": "Septoria lycopersici",
        "treatment": "Prune lower foliage, apply a chlorothalonil or copper fungicide, and switch to drip irrigation.",
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "display_name": "Spider Mites",
        "scientific_name": "Tetranychus urticae",
        "treatment": "Apply a miticide (e.g. abamectin) or insecticidal soap; raising humidity slows their spread.",
    },
    "Tomato__Target_Spot": {
        "display_name": "Target Spot",
        "scientific_name": "Corynespora cassiicola",
        "treatment": "Apply a strobilurin or chlorothalonil fungicide and improve canopy airflow.",
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "display_name": "Yellow Leaf Curl Virus",
        "scientific_name": "Tomato yellow leaf curl virus (TYLCV)",
        "treatment": "No chemical cure. Remove and destroy infected plants; control the whitefly vector.",
    },
    "Tomato__Tomato_mosaic_virus": {
        "display_name": "Mosaic Virus",
        "scientific_name": "Tomato mosaic virus (ToMV)",
        "treatment": "No chemical cure. Remove infected plants and disinfect tools/hands between plants.",
    },
    "Tomato_healthy": {
        "display_name": "Healthy",
        "scientific_name": None,
        "treatment": "No treatment needed.",
    },
    "Tomato_Leaf_Miner": {
        "display_name": "Leaf Miner",
        "scientific_name": "Liriomyza / Tuta absoluta larvae",
        "treatment": "Remove mined leaves and use yellow sticky traps.",
    },
    "Tomato_Nutrient_Deficiency": {
        "display_name": "Nutrient Deficiency",
        "scientific_name": None,
        "treatment": "Check the fertiliser schedule; consider a soil test.",
    },
    "Tomato_Spotted_Wilt_Virus": {
        "display_name": "Spotted Wilt Virus",
        "scientific_name": "Tomato spotted wilt virus (TSWV)",
        "treatment": "No chemical cure. Remove infected plants; control the thrips vector.",
    },
    "Tomato_Insect_Damage": {
        "display_name": "Insect Damage",
        "scientific_name": None,
        "treatment": "Inspect for the insects responsible; remove heavily damaged leaves.",
    },
    "Tomato_Cercospora_Leaf_Mold": {
        "display_name": "Cercospora Leaf Mold",
        "scientific_name": "Pseudocercospora fuligena",
        "treatment": "Remove affected lower leaves, improve airflow, and apply a protectant fungicide as per the label.",
    },
}


def _load_pathogen_params(path: Path = PATHOGEN_PARAMS_PATH) -> dict:
    diseases = json.loads(path.read_text())["diseases"]
    for disease, p in diseases.items():
        if p.get("category") not in CATEGORIES:
            raise ValueError(f"{disease}: category {p.get('category')!r} not in {sorted(CATEGORIES)}")
        if p.get("action") not in ACTIONS:
            raise ValueError(f"{disease}: action {p.get('action')!r} not in {sorted(ACTIONS)}")
        if not isinstance(p.get("high_harm"), bool):
            raise ValueError(f"{disease}: high_harm must be true/false")
        # spray/none classes run CADRI/EIL, and a high-harm class needs Er for
        # the precaution rule, so those must carry the full numeric set.
        if p["action"] != "advisory" or p["high_harm"]:
            missing = [k for k in NUMERIC_PARAMS if k not in p]
            if missing:
                raise ValueError(f"{disease}: missing {missing}")
            weight_sum = p["w_temp"] + p["w_humidity"] + p["w_soil"] + p["w_air"]
            if abs(weight_sum - 1.0) > 1e-6:
                raise ValueError(f"{disease}: sensor weights sum to {weight_sum}, expected 1.0")
        if p["action"] == "advisory":
            advisory = p.get("advisory") or {}
            steps = advisory.get("recommended_action")
            if not (advisory.get("finding") and advisory.get("why_no_spray")
                    and isinstance(steps, list) and 1 <= len(steps) <= 3):
                raise ValueError(f"{disease}: advisory classes need finding, why_no_spray and 1-3 recommended_action steps")
    if diseases.keys() != DISEASE_METADATA.keys():
        raise ValueError("pathogen_params.json diseases don't match DISEASE_METADATA keys")
    return diseases


PATHOGEN_PARAMS = _load_pathogen_params()
HIGH_HARM_CLASSES = frozenset(name for name, p in PATHOGEN_PARAMS.items() if p["high_harm"])


def needs_severity(disease_class: str) -> bool:
    """Whether the hybrid severity should be computed for this predicted class
    (its action is in SEVERITY_ACTIONS). False for unknown classes."""
    params = PATHOGEN_PARAMS.get(disease_class)
    return params is not None and params["action"] in SEVERITY_ACTIONS


def select_sv(legacy_sv: float, severity: dict | None) -> float:
    """The Sv CADRI uses: sv_colour or sv_hybrid, as SEVERITY_METHOD says, when
    available, otherwise the legacy Grad-CAM value the pipeline passed in."""
    key = {"colour": "sv_colour", "hybrid": "sv_hybrid"}.get(SEVERITY_METHOD)
    if key and severity and severity.get(key) is not None:
        return float(severity[key])
    return legacy_sv


def is_high_harm(disease_class: str) -> bool:
    params = PATHOGEN_PARAMS.get(disease_class) or {}
    return bool(params.get("high_harm", disease_class in FALLBACK_HIGH_HARM))


def asi_relevance(disease_class: str, confidence: float, sv: float, low_agreement: bool = False) -> float:
    """How much of the ASI applies to this spray-path leaf (see the ASI block above)."""
    if is_high_harm(disease_class) and confidence >= CONF_STRONG:
        return 0.0
    weak = sv < SV_MINOR or confidence < CONF_STRONG or low_agreement
    return ASI_RELEVANCE_WEAK if weak else ASI_RELEVANCE_STRONG


def discount_asi(disease_class: str, asi: dict) -> float | None:
    """The stress index used for the CADRI discount: for WET_FAVOURED classes
    the waterlogging share is left out."""
    value, components = asi.get("asi"), asi.get("components")
    if not value or disease_class not in WET_FAVOURED or not components:
        return value
    return min(value, sum(c["contribution"] for name, c in components.items() if name != "wet"))


def _asi_fields(asi: dict | None, sensors_available: bool) -> dict:
    """The /analyze ASI fields before any adjustment (cadri_raw/adjusted and
    relevance are filled in by the spray path)."""
    base = {"cadri_raw": None, "cadri_adjusted": None, "asi_relevance": None}
    if not sensors_available:
        return base | {"asi": None, "asi_status": "sensors_unavailable", "asi_components": None,
                       "stress_explanation": None}
    if asi is None:
        return base | {"asi": None, "asi_status": "not_computed", "asi_components": None,
                       "stress_explanation": None}
    return base | {"asi": asi.get("asi"), "asi_status": asi.get("status"),
                   "asi_components": asi.get("components"), "stress_explanation": asi.get("explanation")}


def _stress_note(asi: dict | None, sensors_available: bool) -> str | None:
    """'Recent heat stress may also explain ...' for advisory/healthy results, or None."""
    if not sensors_available or not asi or asi.get("status") != "ok":
        return None
    if (asi.get("asi") or 0) < ASI_NOTE_MIN or not asi.get("stress_note"):
        return None
    return f"{asi['stress_note']} ({asi['explanation']})"


def _severity_fields(severity: dict | None) -> dict:
    """The /analyze severity fields; all null when no severity was computed."""
    severity = severity or {}
    out = {}
    for src, dst in SEVERITY_FIELDS.items():
        value = severity.get(src)
        out[dst] = round(value, 4) if isinstance(value, float) else value
    return out


def _gaussian_match(x: float, mu: float, sigma: float) -> float:
    return math.exp(-((x - mu) ** 2) / (2 * sigma**2))


def environmental_risk_score(
    disease_class: str, temperature: float, humidity: float, soil_moisture: float, air_quality: float
) -> float:
    """Er(d): weighted sum of how closely each sensor reading matches
    pathogen d's optimal condition for that sensor."""
    p = PATHOGEN_PARAMS[disease_class]
    return (
        p["w_temp"] * _gaussian_match(temperature, p["mu_temp"], p["sigma_temp"])
        + p["w_humidity"] * _gaussian_match(humidity, p["mu_humidity"], p["sigma_humidity"])
        + p["w_soil"] * _gaussian_match(soil_moisture, p["mu_soil"], p["sigma_soil"])
        + p["w_air"] * _gaussian_match(air_quality, p["mu_air"], p["sigma_air"])
    )


def compute_cadri(confidence: float, Sv: float, Er: float, alpha: float = DEFAULT_ALPHA) -> float:
    return confidence * (alpha * Sv + (1 - alpha) * Er)


def compute_eil(
    disease_class: str,
    treatment_cost: float = DEFAULT_TREATMENT_COST_PER_PLANT,
    msp_per_quintal: float = DEFAULT_MSP_PER_QUINTAL,
    yield_kg_per_plant: float = AVERAGE_YIELD_KG_PER_PLANT,
) -> float:
    p = PATHOGEN_PARAMS[disease_class]
    value_per_plant = (msp_per_quintal / 100.0) * yield_kg_per_plant  # Rs/quintal -> Rs/kg -> Rs/plant
    damage_efficacy = p["D"] * p["K"]
    if damage_efficacy <= 0:
        # No yield-damaging pathogen (Healthy: D=K=0) or a misconfigured
        # entry -- there is no infection level at which treatment spend is
        # repaid, so no finite threshold exists. CADRI (bounded <= confidence
        # <= 1) can never exceed +inf, so the decision below naturally comes
        # out "no_spray" without a hardcoded disease-name special case.
        return math.inf
    return treatment_cost / (value_per_plant * damage_efficacy)


def _spray_intensity(cadri: float, eil: float) -> str:
    ratio = cadri / eil
    if ratio >= FULL_SPRAY_RATIO:
        return "full_spray"
    if ratio >= MODERATE_SPRAY_RATIO:
        return "moderate_spray"
    return "light_spray"


def compute_decision(
    disease_class: str,
    confidence: float,
    top2_confidence: float,
    Sv: float,
    temperature: float | None = None,
    humidity: float | None = None,
    soil_moisture: float | None = None,
    air_quality: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    treatment_cost: float = DEFAULT_TREATMENT_COST_PER_PLANT,
    msp_per_quintal: float = DEFAULT_MSP_PER_QUINTAL,
    top2_class: str | None = None,
    severity: dict | None = None,
    asi: dict | None = None,
) -> dict:
    """Decision for one leaf, dispatched on the top-1 class's configured action:

    1. unknown class name          -> manual_inspection (never raises)
    2. spray / none (healthy)      -> _cadri_decision: the original
       confidence-gap gate + Er/CADRI/EIL flow, output unchanged
    3. advisory                    -> confidence-gap gate, then the
       precaution rule (needs top2_class), else a plain advisory

    `Sv` is the legacy Grad-CAM severity; `severity` the optional result of
    pipeline/severity.compute_severity(). For classes where needs_severity()
    is true, select_sv() decides which one CADRI uses (SEVERITY_METHOD); for
    every other class `severity` is ignored and the severity fields are null.
    low_agreement adds a caution to the reasoning but never changes the decision.

    `asi` is pipeline/stress_index.compute_asi()'s output (or None). With
    sensors, a "spray" class gets cadri = cadri_raw * (1 - asi * relevance)
    before the EIL comparison (see the ASI block); advisory and healthy
    results only gain a stress note in the reasoning when asi >= ASI_NOTE_MIN.
    Without sensors ASI is skipped (asi null, asi_status "sensors_unavailable").
    Every result carries cadri_raw, cadri_adjusted, asi, asi_relevance,
    asi_status, asi_components and stress_explanation; "cadri" is always the
    value the decision used.

    Every result also carries category, action, precautionary,
    manual_inspection_recommended, advisory, top2_class, top2_confidence and
    the severity fields (sv_hybrid, sv_colour, sv_gradcam, sv_gradcam_legacy,
    severity_agreement, leaf_mask_source, low_agreement, severity_reason).
    """
    params = PATHOGEN_PARAMS.get(disease_class)
    common = {"top2_class": top2_class, "top2_confidence": round(top2_confidence, 4)}
    if not needs_severity(disease_class):
        severity = None
    common |= _severity_fields(severity)
    sensors_available = _sensors_available(temperature, humidity, soil_moisture, air_quality)
    common |= _asi_fields(asi, sensors_available)
    stress_note = _stress_note(asi, sensors_available)
    if params is None:
        return _unknown_class_decision(disease_class, confidence, top2_confidence, Sv,
                                       temperature, humidity, soil_moisture, air_quality) | common

    if params["action"] == "advisory":
        result = _advisory_decision(disease_class, confidence, top2_confidence, Sv, top2_class,
                                    temperature, humidity, soil_moisture, air_quality) | common
        if stress_note:  # information only: the decision is untouched
            result["reasoning"] += f" {stress_note}"
            if result["advisory"] is not None:
                result["advisory"] = dict(result["advisory"], stress_note=stress_note)
        return result

    # spray / none. ASI discounts only "spray" classes, and only with sensors
    # (the vision-only path is unchanged).
    sv_used = select_sv(Sv, severity)
    asi_value = discount_asi(disease_class, asi) if (asi and sensors_available) else None
    relevance = None
    if params["action"] == "spray" and asi_value is not None:
        low_agreement = bool(severity.get("low_agreement")) if severity else False
        relevance = asi_relevance(disease_class, confidence, sv_used, low_agreement)
    scale = 1.0 - asi_value * relevance if relevance else 1.0
    cadri_args = (disease_class, confidence, top2_confidence, sv_used, temperature, humidity, soil_moisture,
                  air_quality, alpha, treatment_cost, msp_per_quintal)
    result = _cadri_decision(*cadri_args, cadri_scale=scale)
    common |= {"cadri_raw": result["cadri_raw"], "cadri_adjusted": result["cadri"], "asi_relevance": relevance}

    if scale < 1.0:
        raw = _cadri_decision(*cadri_args)
        result["reasoning"] += (
            f" Field stress: {asi['explanation'].rstrip('.')} (stress index {asi_value:.2f}). Stress can cause "
            f"symptoms that look like disease, so the risk score was lowered by {1 - scale:.0%} "
            f"(CADRI {result['cadri_raw']:.1%} -> {result['cadri']:.1%})."
        )
        if asi_value < asi["asi"]:
            result["reasoning"] += " Waterlogging was not counted, because wet weather favours this disease."
        if raw["decision"] != result["decision"]:
            before, after = raw["decision"].replace("_", " "), result["decision"].replace("_", " ")
            result["reasoning"] += (
                f" Without this adjustment the decision would have been {before}; because of the field-stress "
                f"adjustment it is {after}" + (" -- no spray." if result["decision"] == "no_spray" else ".")
            )
    elif params["action"] == "none" and stress_note:
        result["reasoning"] += f" {stress_note}"

    if severity and severity.get("low_agreement"):
        result["reasoning"] += (
            f" Note: the visual evidence is inconsistent -- the discoloured area and the model's attention "
            f"(Grad-CAM) overlap poorly (agreement {severity['agreement']:.2f}), so the affected-area estimate "
            "is uncertain; inspect the leaf to confirm."
        )
    return result | common | {
        "category": params["category"],
        "action": params["action"],
        "precautionary": False,
        "manual_inspection_recommended": result["decision"] == "manual_inspection" or result["flagged_for_inspection"],
        "advisory": None,
    }


def _sensors_available(*readings: float | None) -> bool:
    return not all(v is None for v in readings)


def _unknown_class_decision(disease_class, confidence, top2_confidence, Sv,
                            temperature, humidity, soil_moisture, air_quality) -> dict:
    return {
        "disease": disease_class,
        "confidence": round(confidence, 4),
        "severity_score": round(Sv, 4),
        "environmental_risk": None,
        "cadri": None,
        "eil": None,
        "decision": "manual_inspection",
        "reasoning": (
            f"The classifier returned '{disease_class}', which has no entry in pathogen_params.json. "
            "No automated decision is possible -- please inspect the plant manually."
        ),
        "sensors_available": _sensors_available(temperature, humidity, soil_moisture, air_quality),
        "flagged_for_inspection": True,
        "category": None,
        "action": None,
        "precautionary": False,
        "manual_inspection_recommended": True,
        "advisory": None,
    }


def _advisory_decision(disease_class, confidence, top2_confidence, Sv, top2_class,
                       temperature, humidity, soil_moisture, air_quality) -> dict:
    """Advisory classes never get CADRI/EIL (both null). Order: the same
    confidence-gap gate as the spray path, then the precaution rule, else a
    plain advisory."""
    params = PATHOGEN_PARAMS[disease_class]
    display_name = DISEASE_METADATA[disease_class]["display_name"]
    sensors_available = _sensors_available(temperature, humidity, soil_moisture, air_quality)
    gap = confidence - top2_confidence
    flagged = gap < CONFIDENCE_GAP_THRESHOLD and confidence < LOW_CONFIDENCE_THRESHOLD
    result = {
        "disease": display_name,
        "confidence": round(confidence, 4),
        "severity_score": round(Sv, 4),
        "environmental_risk": None,
        "cadri": None,
        "eil": None,
        "sensors_available": sensors_available,
        "flagged_for_inspection": flagged,
        "category": params["category"],
        "action": "advisory",
        "precautionary": False,
        "manual_inspection_recommended": False,
        "advisory": params["advisory"],
    }

    if flagged:
        return result | {
            "decision": "manual_inspection",
            "advisory": None,
            "manual_inspection_recommended": True,
            "reasoning": (
                f"Prediction ambiguous: top class '{display_name}' at {confidence:.0%} confidence is only "
                f"{gap:.0%} ahead of the second-most-likely class ({top2_confidence:.0%}). "
                "Flagging for manual inspection instead of an automated decision."
            ),
        }

    if top2_class in HIGH_HARM_CLASSES and top2_confidence >= PRECAUTION_MIN_PROB:
        top2_name = DISEASE_METADATA[top2_class]["display_name"]
        er2 = (environmental_risk_score(top2_class, temperature, humidity, soil_moisture, air_quality)
               if sensors_available else None)
        precaution = {"trigger_class": top2_class, "trigger_probability": round(top2_confidence, 4),
                      "trigger_environmental_risk": round(er2, 4) if er2 is not None else None}
        if er2 is not None and er2 >= PRECAUTION_MIN_ER:
            return result | {
                "decision": "light_spray",
                "precautionary": True,
                "manual_inspection_recommended": True,
                "precaution": precaution,
                "reasoning": (
                    f"Most likely {display_name} ({confidence:.0%}), which a spray doesn't treat -- but "
                    f"{top2_name} is the runner-up at {top2_confidence:.0%} and current conditions favour it "
                    f"(environmental risk {er2:.2f}). Precautionary light spray; please inspect the plant "
                    f"manually to confirm. {params['advisory']['finding']}"
                ),
            }
        why = ("current conditions don't favour it "
               f"(environmental risk {er2:.2f} < {PRECAUTION_MIN_ER})" if er2 is not None
               else "sensor data is unavailable to check whether conditions favour it")
        return result | {
            "decision": "advisory",
            "manual_inspection_recommended": True,
            "precaution": precaution,
            "reasoning": (
                f"{display_name} detected ({confidence:.0%}). {top2_name} is the runner-up at "
                f"{top2_confidence:.0%}, but no precautionary spray because {why}. "
                f"Please inspect the plant manually for {top2_name}. {params['advisory']['why_no_spray']}"
            ),
        }

    return result | {
        "decision": "advisory",
        "reasoning": f"{params['advisory']['finding']} {params['advisory']['why_no_spray']}",
    }


def _cadri_decision(
    disease_class: str,
    confidence: float,
    top2_confidence: float,
    Sv: float,
    temperature: float | None,
    humidity: float | None,
    soil_moisture: float | None,
    air_quality: float | None,
    alpha: float,
    treatment_cost: float,
    msp_per_quintal: float,
    cadri_scale: float = 1.0,
) -> dict:
    """The original spray-class flow: confidence-gap check, then
    Er/CADRI/EIL, returning the structured decision dict described in the
    module's design doc.

    `cadri_scale` (the ASI discount, 1.0 = none) multiplies CADRI before the
    EIL comparison and spray banding; "cadri" is the scaled value actually
    used, "cadri_raw" the unscaled one. The vision-only path ignores it.

    Sensor readings are optional -- when the Arduino isn't connected, the
    caller passes all four as None rather than faking values, and this
    falls back to a vision-only CADRI (confidence * Sv) with no spray
    decision, since EIL is meaningless without an environmental risk term
    to compare it against.
    """
    meta = DISEASE_METADATA[disease_class]
    display_name = meta["display_name"]

    gap = confidence - top2_confidence
    flagged = gap < CONFIDENCE_GAP_THRESHOLD and confidence < LOW_CONFIDENCE_THRESHOLD

    sensors_available = not all(v is None for v in (temperature, humidity, soil_moisture, air_quality))

    if not sensors_available:
        cadri = confidence * Sv
        reasoning = (
            f"{display_name} detected with {Sv:.0%} leaf area affected ({confidence:.0%} confidence). "
            "Sensor data unavailable — connect Arduino for environmental risk assessment and spray decision."
        )
        return {
            "disease": display_name,
            "confidence": round(confidence, 4),
            "severity_score": round(Sv, 4),
            "environmental_risk": None,
            "cadri": round(cadri, 4),
            "cadri_raw": round(cadri, 4),
            "eil": None,
            "decision": "sensors_unavailable",
            "reasoning": reasoning,
            "sensors_available": False,
            "flagged_for_inspection": flagged,
        }

    Er = environmental_risk_score(disease_class, temperature, humidity, soil_moisture, air_quality)
    cadri_raw = compute_cadri(confidence, Sv, Er, alpha)
    cadri = cadri_raw * cadri_scale
    eil = compute_eil(disease_class, treatment_cost, msp_per_quintal)

    if flagged:
        decision = "manual_inspection"
        reasoning = (
            f"Prediction ambiguous: top class '{display_name}' at {confidence:.0%} confidence is only "
            f"{gap:.0%} ahead of the second-most-likely class ({top2_confidence:.0%}). "
            "Flagging for manual inspection instead of an automated spray decision."
        )
    elif not math.isfinite(eil):
        decision = "no_spray"
        reasoning = (
            f"{display_name}: no yield-damaging pathogen detected, so no treatment threshold applies. "
            "Continue routine monitoring."
        )
    elif cadri > eil:
        decision = _spray_intensity(cadri, eil)
        intensity_phrase = {
            "light_spray": "Light spray",
            "moderate_spray": "Moderate spray",
            "full_spray": "Full spray",
        }[decision]
        reasoning = (
            f"{display_name} detected with {Sv:.0%} leaf area affected. "
            f"Temperature {temperature:.0f}°C and humidity {humidity:.0f}% "
            f"{'closely match' if Er >= 0.6 else 'partially match' if Er >= 0.3 else 'are far from'} optimal conditions for {meta['scientific_name']}. "
            f"CADRI ({cadri:.1%}) exceeds EIL ({eil:.1%}). {intensity_phrase} recommended. {meta['treatment']}"
        )
    else:
        decision = "no_spray"
        reasoning = (
            f"{display_name} detected with {Sv:.0%} leaf area affected, but CADRI ({cadri:.1%}) does not exceed "
            f"EIL ({eil:.1%}) -- treatment cost would exceed the prevented yield loss. Continue monitoring."
        )

    return {
        "disease": display_name,
        "confidence": round(confidence, 4),
        "severity_score": round(Sv, 4),
        "environmental_risk": round(Er, 4),
        "cadri": round(cadri, 4),
        "cadri_raw": round(cadri_raw, 4),
        "eil": round(eil, 4) if math.isfinite(eil) else None,
        "decision": decision,
        "reasoning": reasoning,
        "sensors_available": True,
        "flagged_for_inspection": flagged,
    }
