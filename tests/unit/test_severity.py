"""Tests for pipeline/severity.py on synthetic leaves (no model needed).

Leaves are flat green ellipses on grey, lesions flat brown discs drawn
without anti-aliasing, so the true leaf / lesion areas are known exactly.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from PIL import Image

from pipeline import severity
from pipeline.severity import compute_severity, gradcam_gate, leaf_mask, lesion_mask

SIZE = 400
GREEN = (60, 140, 40)
BROWN = (120, 70, 30)
GREY = (128, 128, 128)
SV_KEYS = ("sv_hybrid", "sv_colour", "sv_gradcam", "sv_gradcam_legacy", "agreement")

# Six r=22 discs inside the default 150x100 ellipse: ~19-20% of its area.
SIX_LESIONS = [(130, 200), (175, 170), (175, 235), (225, 170), (225, 235), (270, 200)]


def make_leaf(axes=(150, 100), lesions=(), lesion_r=22, size=SIZE):
    img = np.full((size, size, 3), GREY, np.uint8)
    leaf = np.zeros((size, size), np.uint8)
    cv2.ellipse(leaf, (size // 2, size // 2), axes, 0, 0, 360, 1, -1, lineType=cv2.LINE_8)
    les = np.zeros((size, size), np.uint8)
    for c in lesions:
        cv2.circle(les, c, lesion_r, 1, -1, lineType=cv2.LINE_8)
    leaf, les = leaf.astype(bool), les.astype(bool) & leaf.astype(bool)
    img[leaf] = GREEN
    img[les] = BROWN
    return img, leaf, les


def heat_over(centres, r, size=SIZE, pad=8):
    """Heatmap = 1 over discs slightly larger than the lesions, 0 elsewhere."""
    h = np.zeros((size, size), np.float32)
    for c in centres:
        cv2.circle(h, c, r + pad, 1.0, -1)
    return h


def assert_in_unit_range(result):
    for key in SV_KEYS:
        if result[key] is not None:
            assert 0.0 <= result[key] <= 1.0, (key, result[key])


def test_plain_leaf_with_uniform_heatmap_has_zero_severity() -> None:
    img, leaf, _ = make_leaf()
    r = compute_severity(img, np.ones((12, 12), np.float32))
    assert r["leaf_mask_source"] == "mask"
    assert r["sv_hybrid"] < 0.01 and r["sv_colour"] < 0.01
    assert abs(r["leaf_fraction"] - leaf.mean()) < 0.01
    assert_in_unit_range(r)


def test_lesions_covering_20pct_with_heatmap_on_them() -> None:
    img, leaf, les = make_leaf(lesions=SIX_LESIONS)
    truth = les.sum() / leaf.sum()
    assert abs(truth - 0.20) < 0.02  # the fixture is what it claims to be
    r = compute_severity(img, heat_over(SIX_LESIONS, 22))
    assert r["leaf_mask_source"] == "mask"
    assert abs(r["sv_hybrid"] - 0.20) <= 0.05
    assert abs(r["sv_colour"] - 0.20) <= 0.05
    assert r["low_agreement"] is False


def test_heatmap_on_half_the_lesions_halves_hybrid_but_not_colour() -> None:
    img, leaf, les = make_leaf(lesions=SIX_LESIONS)
    r = compute_severity(img, heat_over(SIX_LESIONS[:3], 22))
    assert abs(r["sv_hybrid"] - 0.10) <= 0.03
    assert abs(r["sv_colour"] - 0.20) <= 0.05


def test_leaf_covering_5pct_of_crop_falls_back_to_bbox() -> None:
    radius = round(math.sqrt(0.05 * SIZE * SIZE / math.pi))
    img, leaf, _ = make_leaf(axes=(radius, radius))
    r = compute_severity(img, np.ones((12, 12), np.float32))
    assert r["leaf_mask_source"] == "bbox_fallback"
    assert r["leaf_fraction"] < severity.MIN_LEAF_FRACTION
    assert r["reason"]
    mask, source = leaf_mask(img)
    assert source == "bbox_fallback" and mask.all()


def test_dark_shadow_band_is_not_a_lesion() -> None:
    img, leaf, _ = make_leaf()
    img[180:230] = (img[180:230] * 0.35).astype(np.uint8)  # band across leaf and background
    r = compute_severity(img, np.ones((12, 12), np.float32))
    assert r["leaf_mask_source"] == "mask"
    assert abs(r["leaf_fraction"] - leaf.mean()) < 0.02  # shaded leaf still counted as leaf
    assert r["sv_hybrid"] < 0.02 and r["sv_colour"] < 0.02


def test_denominator_is_the_leaf_not_the_crop() -> None:
    # Leaf = 50% of the crop, eight r=25 lesions on a ring = ~20% of the leaf (10% of the crop).
    centres = [(200 + round(90 * math.cos(k * math.pi / 4)), 200 + round(90 * math.sin(k * math.pi / 4)))
               for k in range(8)]
    img, leaf, les = make_leaf(axes=(160, 160), lesions=centres, lesion_r=25)
    assert abs(leaf.mean() - 0.50) < 0.01
    assert abs(les.sum() / leaf.sum() - 0.20) < 0.02
    r = compute_severity(img, heat_over(centres, 25))
    assert r["leaf_mask_source"] == "mask"
    assert abs(r["sv_hybrid"] - 0.20) <= 0.05  # not ~0.10


@pytest.mark.parametrize("crop", [
    np.zeros((200, 200, 3), np.uint8),
    np.full((200, 200, 3), 255, np.uint8),
    Image.new("RGB", (200, 200)),
], ids=["black", "white", "pil-black"])
def test_blank_crop_does_not_raise(crop) -> None:
    r = compute_severity(crop, np.zeros((12, 12), np.float32))
    assert r["leaf_mask_source"] in ("error", "bbox_fallback")
    assert_in_unit_range(r)


@pytest.mark.parametrize("crop, heatmap", [
    (None, np.ones((12, 12))),
    (np.zeros((4, 4, 3), np.uint8), np.ones((12, 12))),
    (np.zeros((100, 100), np.uint8).reshape(10, 10, 100), np.ones((12, 12))),
    (np.zeros((100, 100, 3), np.uint8), None),
    (np.zeros((100, 100, 3), np.uint8), np.ones(5)),
], ids=["no-crop", "tiny", "bad-shape", "no-heatmap", "1d-heatmap"])
def test_bad_input_returns_legacy_value_with_error_source(crop, heatmap) -> None:
    r = compute_severity(crop, heatmap, legacy_sv=0.42)
    assert r["leaf_mask_source"] == "error"
    assert r["sv_hybrid"] == 0.42 and r["sv_gradcam_legacy"] == 0.42
    assert r["sv_colour"] is None and r["low_agreement"] is False
    assert r["reason"]


def test_nan_heatmap_is_treated_as_zero() -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    r = compute_severity(img, np.full((12, 12), np.nan, np.float32))
    assert r["leaf_mask_source"] == "mask"
    assert r["sv_hybrid"] == 0.0 and r["sv_colour"] > 0.15


def test_sv_gradcam_is_clipped_when_heat_exceeds_the_leaf() -> None:
    img, _, _ = make_leaf()  # leaf ~29% of the crop, heatmap hot everywhere
    r = compute_severity(img, np.ones((12, 12), np.float32))
    assert r["sv_gradcam"] == 1.0


def test_legacy_value_passes_through_unchanged() -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    assert compute_severity(img, heat_over(SIX_LESIONS, 22), legacy_sv=0.1234)["sv_gradcam_legacy"] == 0.1234


def test_legacy_value_computed_like_gradcam_when_not_given() -> None:
    heat = np.zeros((12, 12), np.float32)
    heat[:6] = 1.0  # top half hot
    img, _, _ = make_leaf()
    assert abs(compute_severity(img, heat)["sv_gradcam_legacy"] - 0.5) < 0.05


def test_large_crop_is_downscaled_without_changing_the_fractions() -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    big = cv2.resize(img, (SIZE * 3, SIZE * 3), interpolation=cv2.INTER_NEAREST)
    r = compute_severity(big, cv2.resize(heat_over(SIX_LESIONS, 22), (36, 36)))
    assert abs(r["sv_colour"] - 0.20) <= 0.05


def test_low_agreement_when_heatmap_ignores_the_lesions() -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    heat = np.zeros((SIZE, SIZE), np.float32)
    heat[:60, :60] = 1.0  # background corner
    r = compute_severity(img, heat)
    assert r["low_agreement"] is True and r["agreement"] < severity.LOW_AGREEMENT
    assert r["sv_hybrid"] < 0.01


def test_building_blocks_match_compute_severity() -> None:
    img, leaf, les = make_leaf(lesions=SIX_LESIONS)
    mask, source = leaf_mask(img)
    assert source == "mask"
    assert (mask ^ leaf).mean() < 0.01
    assert (lesion_mask(img, mask) ^ les).mean() < 0.01
    gate = gradcam_gate(np.eye(4, dtype=np.float32), (SIZE, SIZE))
    assert gate.shape == (SIZE, SIZE) and gate.dtype == bool and gate[0, 0] and not gate[0, -1]


def test_debug_output_is_written(tmp_path) -> None:
    img, _, _ = make_leaf(lesions=SIX_LESIONS)
    a = severity.analyze(img, heat_over(SIX_LESIONS, 22))
    out = severity.save_debug(a, tmp_path / "dbg")
    assert sorted(p.name for p in out.iterdir()) == [
        "crop.png", "gate.png", "leaf_mask.png", "lesion_mask.png", "overlay.png", "result.json"]
    sheet = severity.contact_sheet(a, title="test")
    assert sheet.ndim == 3 and sheet.shape[1] == 5 * 256


def test_dead_brown_leaf_on_paper_is_outlined_and_reads_high() -> None:
    img = np.full((300, 300, 3), (205, 210, 225), np.uint8)
    cv2.ellipse(img, (150, 150), (110, 70), 0, 0, 360, (120, 85, 50), -1)   # dead tissue
    cv2.ellipse(img, (75, 150), (25, 30), 0, 0, 360, (60, 130, 40), -1)     # the last green part
    r = compute_severity(img, np.zeros((12, 12), np.float32))
    assert r["leaf_mask_source"] == "mask"
    assert abs(r["leaf_fraction"] - np.pi * 110 * 70 / 300**2) < 0.03
    assert r["sv_colour"] > 0.8


def test_explanation_images_are_jpegs_and_never_raise() -> None:
    from pipeline.explain import explanation_images

    crop = Image.fromarray(np.full((120, 90, 3), (60, 130, 40), np.uint8))
    images = explanation_images(crop, np.eye(12, dtype=np.float32), with_affected_area=True)
    assert all(images[k].startswith("data:image/jpeg;base64,") for k in ("gradcam", "affected_area"))
    assert explanation_images(crop, np.eye(12, dtype=np.float32), with_affected_area=False)["affected_area"] is None
    assert explanation_images(None, None, with_affected_area=True) is None
