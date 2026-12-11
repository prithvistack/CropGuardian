"""Hybrid leaf-severity score (Sv): colour lesions, gated by Grad-CAM, over a leaf mask.

The legacy Sv (src/cropguardian/inference/gradcam.py) is the fraction of the
*whole crop* whose Grad-CAM value is >= 0.5. That counts background pixels
in the denominator and attention (not tissue) in the numerator. This module
measures it on the leaf instead:

    leaf    = leaf pixels inside the YOLO crop (colour segmentation, holes filled
              so lesions inside the leaf stay part of it)
    lesion  = leaf pixels that are not healthy green (minus shadow / glare)
    gate    = Grad-CAM heatmap for the predicted class, upsampled, >= GATE_TAU

    sv_hybrid         = |lesion & gate| / |leaf|   -- discoloured AND where the model looked
    sv_colour         = |lesion| / |leaf|
    sv_gradcam        = |heatmap >= 0.5| / |leaf|  -- old numerator, leaf denominator
    sv_gradcam_legacy = the old value, unchanged
    agreement         = IoU(lesion, heatmap >= 0.5)

Only numpy, OpenCV and Pillow (already deployment dependencies via
ultralytics / predictor.py); no deep-learning framework. compute_severity()
never raises: on a bad crop or heatmap it returns the legacy value with
leaf_mask_source="error" and a reason.

Set CROPGUARDIAN_DEBUG_SEVERITY=1 to save crop / leaf mask / lesion mask /
gate / overlay PNGs for every computed severity to artifacts/severity_debug/<timestamp>/.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ============================================================================
# Tunables -- every threshold lives here. Hue/saturation/value are OpenCV HSV
# on 8-bit images: H in 0-179 (degrees / 2), S and V in 0-255.
# ============================================================================
MIN_LEAF_FRACTION = 0.15   # leaf mask smaller than this share of the crop -> use the whole crop ("bbox_fallback")
GATE_TAU = 0.3             # Grad-CAM gate threshold on the normalised, upsampled heatmap
HOT_TAU = 0.5              # "heatmap >= 0.5" for sv_gradcam and agreement (same tau as the legacy Sv)
LOW_AGREEMENT = 0.02       # agreement below this -> low_agreement = True (0.2 flagged 148 of 150 real leaves)

# Leaf segmentation seed: green-ish, reasonably saturated, not black.
LEAF_HUE_MIN, LEAF_HUE_MAX = 25, 95   # 50-190 deg: yellow-green .. blue-green
LEAF_S_MIN = 40
LEAF_V_MIN = 25
LEAF_OPEN_FRAC = 0.01      # speckle removal kernel, as a fraction of the crop's short side
LEAF_CLOSE_FRAC = 0.03     # gap-bridging kernel (lesions that nick the outline, thin veins)

# Leaf on plain paper / a plain backdrop: when the crop's border is one even colour, anything
# that differs from it is leaf too. Catches brown, dead tissue the green seed misses.
PLAIN_BORDER_FRAC = 0.04   # width of the border strip, as a fraction of the crop's short side
PLAIN_BORDER_SHARE = 0.55  # share of border pixels that must be close to the border's median colour
PLAIN_BORDER_AB = 10.0     # "close", and "differs", as a distance in Lab a/b (ignores brightness, so shadows)

# Healthy tissue inside the leaf. Anything else (yellow, brown, grey, black-brown) is lesion...
HEALTHY_HUE_MIN, HEALTHY_HUE_MAX = 32, 95   # 64-190 deg; 25-31 (chlorotic yellow) counts as lesion
HEALTHY_S_MIN = 35                          # below this a pixel is greyish -> not healthy green
# ...except pixels too dark or too bright for their colour to mean anything.
SHADOW_V_MAX = 35          # V below this = deep shadow, never lesion
SPECULAR_V_MIN = 230       # V at or above this with low saturation = glare, never lesion
SPECULAR_S_MAX = 40
LESION_OPEN_FRAC = 0.01    # speckle removal kernel for the lesion mask

PROC_MAX_SIDE = 512        # crops are downscaled to this before segmentation (fractions are scale-free)
MIN_CROP_SIDE = 8          # smaller crops are rejected as "error"

# Legacy Sv, reproduced exactly as gradcam.run_gradcam computes it.
LEGACY_SIZE = 384
LEGACY_TAU = 0.5

DEBUG_SEVERITY = os.environ.get("CROPGUARDIAN_DEBUG_SEVERITY", "").lower() in ("1", "true", "yes")
DEBUG_DIR = PROJECT_ROOT / "artifacts" / "severity_debug"
# ============================================================================

RESULT_KEYS = ("sv_hybrid", "sv_colour", "sv_gradcam", "sv_gradcam_legacy", "agreement",
               "leaf_mask_source", "low_agreement", "leaf_fraction", "reason")


@dataclass
class SeverityAnalysis:
    """compute_severity()'s result plus the intermediate masks (all at the
    processing resolution), for debug images and the comparison script.
    The arrays are None when leaf_mask_source == "error"."""

    result: dict
    rgb: np.ndarray | None = None      # uint8 (H, W, 3)
    leaf: np.ndarray | None = None     # bool (H, W)
    lesion: np.ndarray | None = None   # bool (H, W)
    gate: np.ndarray | None = None     # bool (H, W)
    heat: np.ndarray | None = None     # float32 (H, W), upsampled heatmap in [0, 1]


# ---------------------------------------------------------------- helpers

def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _as_rgb(crop) -> np.ndarray:
    """PIL image or array -> contiguous uint8 (H, W, 3) RGB. Raises ValueError on unusable input."""
    if crop is None:
        raise ValueError("no crop given")
    arr = np.asarray(crop.convert("RGB")) if isinstance(crop, Image.Image) else np.asarray(crop)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected an HxWx3 crop, got shape {arr.shape}")
    arr = arr[..., :3]
    if min(arr.shape[:2]) < MIN_CROP_SIDE:
        raise ValueError(f"crop {arr.shape[1]}x{arr.shape[0]} is smaller than {MIN_CROP_SIDE}px")
    if arr.dtype != np.uint8:
        arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _downscale(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = PROC_MAX_SIDE / max(h, w)
    if scale >= 1:
        return rgb
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def _clean_heatmap(heatmap) -> np.ndarray:
    if heatmap is None:
        raise ValueError("no heatmap given")
    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim == 3 and hm.shape[-1] == 1:
        hm = hm[..., 0]
    if hm.ndim != 2 or hm.size == 0:
        raise ValueError(f"expected a 2-D heatmap, got shape {hm.shape}")
    return np.clip(np.nan_to_num(hm, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)


def _kernel(shape: tuple[int, ...], frac: float) -> np.ndarray:
    k = max(3, int(round(min(shape[:2]) * frac)))
    k += 1 - k % 2  # odd
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros(mask.shape, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fills background regions fully enclosed by the mask (lesions inside the leaf)."""
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask.astype(np.uint8)
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return mask.astype(bool) | holes


def _hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]


def _differs_from_plain_backdrop(rgb: np.ndarray) -> np.ndarray | None:
    """Pixels unlike the crop's border colour, or None if the border isn't one even, non-green colour."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    width = max(2, round(min(rgb.shape[:2]) * PLAIN_BORDER_FRAC))
    border = np.ones(rgb.shape[:2], bool)
    border[width:-width, width:-width] = False
    centre = np.median(lab[border], axis=0)
    if np.hypot(*(centre[1:] - 128)) > 25:  # strongly coloured: the border is probably leaf or field
        return None
    distance = np.hypot(lab[..., 1] - centre[1], lab[..., 2] - centre[2])
    if (distance[border] < PLAIN_BORDER_AB).mean() < PLAIN_BORDER_SHARE:
        return None
    return distance > PLAIN_BORDER_AB


def _leaf_mask_with_fraction(rgb: np.ndarray) -> tuple[np.ndarray, str, float]:
    h, s, v = _hsv(rgb)
    seed = (h >= LEAF_HUE_MIN) & (h <= LEAF_HUE_MAX) & (s >= LEAF_S_MIN) & (v >= LEAF_V_MIN)
    other = _differs_from_plain_backdrop(rgb)
    if other is not None:
        seed |= other
    m = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_OPEN, _kernel(rgb.shape, LEAF_OPEN_FRAC))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _kernel(rgb.shape, LEAF_CLOSE_FRAC))
    leaf = _fill_holes(_largest_component(m))
    fraction = float(leaf.mean())
    if fraction < MIN_LEAF_FRACTION:
        return np.ones(leaf.shape, bool), "bbox_fallback", fraction
    return leaf, "mask", fraction


def _upsample_heatmap(heatmap, shape: tuple[int, ...]) -> np.ndarray:
    hm = _clean_heatmap(heatmap)
    up = cv2.resize(hm, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    peak = float(up.max())
    return up / peak if peak > 0 else up


# ---------------------------------------------------------------- public API

def leaf_mask(crop) -> tuple[np.ndarray, str]:
    """(bool mask, source). source is "mask", or "bbox_fallback" (mask = whole
    crop) when the segmented leaf covers < MIN_LEAF_FRACTION of the crop."""
    mask, source, _ = _leaf_mask_with_fraction(_as_rgb(crop))
    return mask, source


def lesion_mask(crop, leaf: np.ndarray) -> np.ndarray:
    """Leaf pixels that are not healthy green, excluding deep shadow and glare."""
    rgb = _as_rgb(crop)
    h, s, v = _hsv(rgb)
    healthy = (h >= HEALTHY_HUE_MIN) & (h <= HEALTHY_HUE_MAX) & (s >= HEALTHY_S_MIN)
    shadow = v < SHADOW_V_MAX
    specular = (v >= SPECULAR_V_MIN) & (s <= SPECULAR_S_MAX)
    lesion = leaf & ~healthy & ~shadow & ~specular
    lesion = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN, _kernel(rgb.shape, LESION_OPEN_FRAC))
    return lesion.astype(bool) & leaf


def gradcam_gate(heatmap, shape: tuple[int, ...]) -> np.ndarray:
    """Heatmap upsampled (bilinear) to `shape`, normalised to [0, 1], >= GATE_TAU."""
    return _upsample_heatmap(heatmap, shape) >= GATE_TAU


def legacy_gradcam_sv(heatmap) -> float:
    """The current Sv, exactly as gradcam.run_gradcam computes it: PIL-bilinear
    resize to 384x384, fraction of all pixels >= 0.5. A heatmap that is already
    384x384 (LeafResult.heatmap) passes through the resize unchanged."""
    hm = _clean_heatmap(heatmap)
    resized = np.array(Image.fromarray(hm).resize((LEGACY_SIZE, LEGACY_SIZE), Image.BILINEAR))
    return float(np.count_nonzero(resized >= LEGACY_TAU)) / resized.size


def _safe_legacy(legacy_sv: float | None, heatmap) -> float | None:
    try:
        return _clip01(legacy_sv) if legacy_sv is not None else _clip01(legacy_gradcam_sv(heatmap))
    except Exception:
        return None


def analyze(crop, heatmap, legacy_sv: float | None = None) -> SeverityAnalysis:
    """compute_severity() plus the masks. Never raises."""
    try:
        legacy = _safe_legacy(legacy_sv, heatmap)
        rgb = _downscale(_as_rgb(crop))
        heat = _upsample_heatmap(heatmap, rgb.shape)
        leaf, source, fraction = _leaf_mask_with_fraction(rgb)
        lesion = lesion_mask(rgb, leaf)
        gate = heat >= GATE_TAU
        hot = heat >= HOT_TAU

        n_leaf = int(leaf.sum())  # >= 1: the fallback mask is the whole crop
        union = int((lesion | hot).sum())
        agreement = 1.0 if union == 0 else int((lesion & hot).sum()) / union
        result = {
            "sv_hybrid": _clip01((lesion & gate).sum() / n_leaf),
            "sv_colour": _clip01(lesion.sum() / n_leaf),
            "sv_gradcam": _clip01(hot.sum() / n_leaf),
            "sv_gradcam_legacy": legacy,
            "agreement": _clip01(agreement),
            "leaf_mask_source": source,
            "low_agreement": agreement < LOW_AGREEMENT,
            "leaf_fraction": fraction,
            "reason": None if source == "mask" else (
                f"leaf mask covered {fraction:.1%} of the crop (< {MIN_LEAF_FRACTION:.0%}); "
                "measured over the whole crop instead"),
        }
        return SeverityAnalysis(result, rgb, leaf, lesion, gate, heat)
    except Exception as exc:  # noqa: BLE001 -- the contract is "never raise"
        legacy = _safe_legacy(legacy_sv, heatmap)
        return SeverityAnalysis({
            "sv_hybrid": legacy,
            "sv_colour": None,
            "sv_gradcam": None,
            "sv_gradcam_legacy": legacy,
            "agreement": None,
            "leaf_mask_source": "error",
            "low_agreement": False,
            "leaf_fraction": None,
            "reason": f"{type(exc).__name__}: {exc}",
        })


def compute_severity(crop, heatmap, legacy_sv: float | None = None, debug: bool | None = None) -> dict:
    """Severity fields for one leaf (see module docstring). `crop` is the YOLO
    crop before the classifier's resize (PIL image or RGB array); `heatmap`
    the predicted class's Grad-CAM map at any resolution; `legacy_sv` the
    pipeline's existing Sv (computed from `heatmap` if omitted).
    On error, sv_hybrid carries the legacy value so callers can use it as-is."""
    analysis = analyze(crop, heatmap, legacy_sv)
    if (DEBUG_SEVERITY if debug is None else debug) and analysis.rgb is not None:
        try:
            save_debug(analysis)
        except Exception:  # noqa: BLE001 -- debug output must never break an analysis
            pass
    return analysis.result


# ---------------------------------------------------------------- visualisation

def _mask_rgb(mask: np.ndarray) -> np.ndarray:
    return np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=-1)


def _draw_outline(img: np.ndarray, mask: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.ascontiguousarray(img)
    cv2.drawContours(out, contours, -1, colour, max(1, min(img.shape[:2]) // 200))
    return out


def debug_panels(a: SeverityAnalysis) -> dict[str, np.ndarray]:
    """RGB uint8 images: crop, leaf_mask, lesion_mask, gate (heatmap with the
    gate outlined) and overlay (red = lesion inside the gate, i.e. sv_hybrid;
    yellow = lesion outside it; cyan = leaf outline; background dimmed)."""
    if a.rgb is None:
        return {}
    heat_rgb = cv2.applyColorMap((a.heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    overlay = a.rgb.astype(np.float32)
    overlay[~a.leaf] *= 0.4
    for mask, colour in ((a.lesion & a.gate, (255, 0, 0)), (a.lesion & ~a.gate, (255, 220, 0))):
        overlay[mask] = 0.4 * overlay[mask] + 0.6 * np.array(colour, np.float32)
    return {
        "crop": a.rgb,
        "leaf_mask": _mask_rgb(a.leaf),
        "lesion_mask": _mask_rgb(a.lesion),
        "gate": _draw_outline(heat_rgb, a.gate, (255, 255, 255)),
        "overlay": _draw_outline(overlay.astype(np.uint8), a.leaf, (0, 255, 255)),
    }


def _fmt(x) -> str:
    return "-" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def contact_sheet(a: SeverityAnalysis, title: str = "", panel: int = 256) -> np.ndarray:
    """crop | leaf mask | lesion mask | gate | overlay, with a title bar and the sv_* values."""
    panels = debug_panels(a)
    names = ("crop", "leaf_mask", "lesion_mask", "gate", "overlay")
    tiles = []
    for name in names:
        tile = np.full((panel, panel, 3), 40, np.uint8)
        if name in panels:
            img = panels[name]
            scale = panel / max(img.shape[:2])
            resized = cv2.resize(img, (max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale))),
                                 interpolation=cv2.INTER_NEAREST if name.endswith("mask") else cv2.INTER_AREA)
            y, x = (panel - resized.shape[0]) // 2, (panel - resized.shape[1]) // 2
            tile[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2.putText(tile, name, (4, panel - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    body = np.hstack(tiles)
    r = a.result
    lines = [
        title,
        f"hybrid {_fmt(r['sv_hybrid'])}  colour {_fmt(r['sv_colour'])}  gradcam {_fmt(r['sv_gradcam'])}  "
        f"legacy {_fmt(r['sv_gradcam_legacy'])}  agreement {_fmt(r['agreement'])}  "
        f"mask {r['leaf_mask_source']}  leaf {_fmt(r['leaf_fraction'])}"
        + ("  LOW AGREEMENT" if r["low_agreement"] else ""),
    ]
    if r.get("reason"):
        lines.append(str(r["reason"]))
    header = np.full((20 * len(lines) + 6, body.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(header, line[:200], (6, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([header, body])


def save_debug(a: SeverityAnalysis, out_dir: Path | None = None) -> Path:
    """Writes the debug panels plus result.json; returns the folder."""
    if out_dir is None:
        out_dir = DEBUG_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, img in debug_panels(a).items():
        Image.fromarray(img).save(out_dir / f"{name}.png")
    (out_dir / "result.json").write_text(json.dumps(a.result, indent=2))
    return out_dir
