#!/usr/bin/env python3
"""Is the retrained model better or worse than the deployed v3_ext? Inference only.

Both see the same leaf-split test photos (Tomato-Village as YOLO crops). The
comparison is NOT even-handed on field photos: v3_ext was trained on the older
per-photo split, so it has already seen nearly every one of these leaves, while the
new model has seen none. So:
  - new >= v3_ext on a field row: the new model is better there.
  - new <  v3_ext on a field row: undecided, the gap may just be v3_ext's
    memory. Only photos of new leaves can settle it.
  - PlantVillage rows are fair: both models had the same split.

Usage:
    .venv/bin/python training/v3/compare_to_deployed.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets KERAS_BACKEND before keras is imported)
import keras  # noqa: E402
import numpy as np  # noqa: E402
from common import PROJECT_ROOT  # noqa: E402
from train_v3_crop import BLIGHTS, CROP_DIR, HEALTHY, CropEvalSequence, load_boxes  # noqa: E402

DEPLOYED = PROJECT_ROOT / "models" / "efficientnetv2_classifier" / "v3_ext" / "model_v3_ext.keras"
OUTPUT = PROJECT_ROOT / "artifacts" / "v3_crop_analysis" / "vs_deployed.txt"


def table(rows: list[dict], old: np.ndarray, new: np.ndarray) -> list[str]:
    y = np.array([r["label"] for r in rows])
    source = np.array([r["source_dataset"] for r in rows])
    tv, blight = source == "tomato_village", np.isin(y, BLIGHTS)
    lines = [f"{'':<44} {'n':>5} {'v3_ext':>8} {'new':>8}"]

    def add(label, mask, hit):
        if mask.any():
            lines.append(f"{label:<44} {mask.sum():>5} {hit(old)[mask].mean():>8.1%} {hit(new)[mask].mean():>8.1%}")

    add("PlantVillage accuracy (fair)", source == "plantvillage", lambda p: p == y)
    add("Tomato-Village accuracy (favours v3_ext)", tv, lambda p: p == y)
    add("  Healthy recognised", tv & (y == HEALTHY), lambda p: p == y)
    add("  blight recognised (right one)", tv & blight, lambda p: p == y)
    add("  blight called healthy (lower is better)", tv & blight, lambda p: p == HEALTHY)
    add("Bangladesh accuracy (favours v3_ext)", source == "bangladesh", lambda p: p == y)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=CROP_DIR / "model_v3_crop.keras")
    parser.add_argument("--deployed", type=Path, default=DEPLOYED)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    rows = common.load_manifest("test")
    sequence = CropEvalSequence(rows, load_boxes(rows), common.BATCH_SIZE, 6)
    old, new = (keras.models.load_model(path, compile=False).predict(sequence, verbose=0).argmax(axis=1)
                for path in (args.deployed, args.model))
    text = "\n".join([f"new = {args.model}", *table(rows, old, new), "", __doc__.split("\n\n")[1]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
