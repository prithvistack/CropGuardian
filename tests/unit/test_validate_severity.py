import numpy as np
import pytest

from training.v3.validate_severity import iou, masks_from_outlines, summarise


def square(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_first_outline_is_the_leaf_and_lesions_are_clipped_to_it():
    leaf, lesion = masks_from_outlines([square(0, 0, 49, 99), square(40, 0, 80, 99)], (100, 100))
    assert leaf.sum() == 50 * 100
    assert lesion.sum() == 10 * 100


def test_healthy_leaf_has_no_lesion():
    leaf, lesion = masks_from_outlines([square(0, 0, 49, 49)], (100, 100))
    assert leaf.any() and not lesion.any()


def test_iou():
    a, b = np.zeros((2, 10), bool), np.zeros((2, 10), bool)
    assert iou(a, b) is None
    a[0], b[:] = True, True
    assert iou(a, b) == pytest.approx(0.5)


def test_summary_reports_bias_and_error():
    record = {"true_sv": 0.2, "sv_hybrid": 0.25, "sv_colour": 0.5, "sv_gradcam_legacy": 0.2,
              "leaf_iou": 0.9, "lesion_iou": None}
    text = "\n".join(summarise([record, record]))
    assert "2 annotated leaves" in text
    assert "+5.0%" in text and "+30.0%" in text
    assert "leaf outline): 0.90" in text or "leaf outline: 0.90" in text
