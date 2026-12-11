"""Pictures that explain one result on the dashboard: the Grad-CAM heatmap over the
leaf, and the affected area the severity score measured. Display only."""

from __future__ import annotations

import base64
import logging
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from pipeline.severity import analyze

logger = logging.getLogger(__name__)
MAX_SIDE = 480


def _data_url(rgb: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(rgb).save(buffer, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def explanation_images(crop, heatmap, with_affected_area: bool) -> dict | None:
    """{"gradcam": data URL, "affected_area": data URL or None}. Never raises: None on any problem."""
    try:
        image = crop.convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        result = analyze(image, heatmap)
        if result.rgb is None:
            return None
        colours = cv2.applyColorMap((result.heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
        # Little attention stays the plain photo; strong attention is mostly colour.
        strength = (0.65 * np.clip(result.heat * 1.6, 0, 1))[..., None]
        gradcam = (result.rgb * (1 - strength) + colours * strength).astype(np.uint8)

        area = None
        if with_affected_area:
            painted = result.rgb.astype(np.float32)
            painted[result.lesion] = 0.45 * painted[result.lesion] + 0.55 * np.array([230, 30, 60], np.float32)
            painted = np.ascontiguousarray(painted.astype(np.uint8))
            contours, _ = cv2.findContours(result.leaf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(painted, contours, -1, (0, 200, 255), 2)
            area = _data_url(painted)
        return {"gradcam": _data_url(gradcam), "affected_area": area}
    except Exception:  # noqa: BLE001 -- a missing picture must never fail the analysis
        logger.exception("Could not draw the explanation images")
        return None
