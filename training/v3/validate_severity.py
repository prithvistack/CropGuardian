#!/usr/bin/env python3
"""Checks the severity score against lesion areas you mark by hand.

No dataset here has lesion masks (Tomato-Village's boxes mark whole leaves), so
the true affected area has to be drawn once. Three steps, no training:

1. Pick leaves and save their YOLO crops with the app's own Grad-CAM heatmap:
       .venv/bin/python training/v3/validate_severity.py prepare
2. Outline the leaf and its lesions in a window, without seeing the model's answer:
       .venv/bin/python training/v3/validate_severity.py annotate
   Left click adds a point, right click or Enter closes the outline, u undoes,
   n saves and goes to the next image, q quits (progress is kept). The FIRST
   outline is the whole leaf; every later one is a lesion. A healthy leaf has
   only the first outline.
3. Compare:
       .venv/bin/python training/v3/validate_severity.py score

Everything is in artifacts/severity_validation/. `prepare` refuses to replace
an existing sample, so annotations can't be lost.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pipeline.severity import compute_severity, leaf_mask, lesion_mask  # noqa: E402

DEFAULT_DIR = PROJECT_ROOT / "artifacts" / "severity_validation"
METHODS = ("sv_hybrid", "sv_colour", "sv_gradcam_legacy")
MAX_VIEW = 900


def masks_from_outlines(outlines: list, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(leaf, lesion) boolean masks; lesions are clipped to the leaf."""
    def fill(polygons):
        mask = np.zeros(shape, np.uint8)
        for polygon in polygons:
            cv2.fillPoly(mask, [np.array(polygon, np.int32)], 1)
        return mask.astype(bool)

    leaf = fill(outlines[:1])
    return leaf, fill(outlines[1:]) & leaf


def iou(a: np.ndarray, b: np.ndarray) -> float | None:
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else None


def summarise(records: list[dict]) -> list[str]:
    truth = np.array([r["true_sv"] for r in records])
    lines = [f"{len(records)} annotated leaves, true affected area {truth.mean():.1%} on average",
             f"{'method':<18} {'mean':>7} {'bias':>7} {'abs err':>8} {'within 10 pts':>14} {'correlation':>12}"]
    for method in METHODS:
        values = np.array([r[method] for r in records])
        error = values - truth
        varied = len(records) > 2 and values.std() > 0 and truth.std() > 0
        corr = f"{np.corrcoef(values, truth)[0, 1]:.2f}" if varied else "-"
        lines.append(f"{method:<18} {values.mean():>7.1%} {error.mean():>+7.1%} {np.abs(error).mean():>8.1%} "
                     f"{(np.abs(error) <= 0.10).mean():>14.0%} {corr:>12}")
    for key, label in (("leaf_iou", "leaf outline"), ("lesion_iou", "lesion area")):
        found = [r[key] for r in records if r[key] is not None]
        if found:
            lines.append(f"mean overlap (IoU) with your {label}: {np.mean(found):.2f}")
    return lines


def prepare(folder: Path, per_class: int, seed: int) -> None:
    if (folder / "sample.json").exists():
        raise SystemExit(f"{folder} already has a sample; move it away first to draw a new one")
    from pipeline.cadri_engine import PATHOGEN_PARAMS
    from src.cropguardian.inference.pipeline import DiseasePipeline

    with open(PROJECT_ROOT / "datasets" / "cropguardian_v3" / "manifest.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r.get("removed") and r["split"] == "test"]
    rng = random.Random(seed)
    chosen = []
    for cls in sorted(c for c, p in PATHOGEN_PARAMS.items() if p["action"] in ("spray", "none")):
        # Each source separately: PlantVillage would otherwise crowd out the field leaves.
        for source in sorted({r["source_dataset"] for r in rows if r["class"] == cls}):
            pool = sorted((r for r in rows if r["class"] == cls and r["source_dataset"] == source),
                          key=lambda r: r["new_path"])
            chosen += rng.sample(pool, min(per_class, len(pool)))
    rng.shuffle(chosen)  # so annotation order gives no hint of the class

    pipe, sample = DiseasePipeline(), []
    (folder / "crops").mkdir(parents=True, exist_ok=True)
    for row in chosen:
        with Image.open(PROJECT_ROOT / row["new_path"]) as im:
            leaves = pipe.run(im.convert("RGB"))
        if not leaves:
            print(f"no leaf found, skipped: {row['new_path']}")
            continue
        leaf, name = leaves[0], f"{len(sample):03d}"
        leaf.crop.save(folder / "crops" / (name + ".png"))
        np.save(folder / "crops" / (name + "_heatmap.npy"), leaf.heatmap)
        sample.append({"name": name, "path": row["new_path"], "true_class": row["class"], "source": row["source_dataset"],
                       "pred_class": leaf.class_name, "sv_gradcam_legacy": leaf.severity_score})
    (folder / "sample.json").write_text(json.dumps(sample, indent=2))
    print(f"{len(sample)} crops in {folder}. Next: annotate")


def annotate(folder: Path) -> None:
    sample = json.loads((folder / "sample.json").read_text())
    path = folder / "annotations.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    window = "severity"
    cv2.namedWindow(window)
    for k, item in enumerate(sample):
        if item["name"] in done:
            continue
        image = cv2.imread(str(folder / "crops" / (item["name"] + ".png")))
        scale = MAX_VIEW / max(image.shape[:2])
        view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        outlines, points = [], []

        def close():
            if len(points) >= 3:
                outlines.append([[x / scale, y / scale] for x, y in points])
            points.clear()

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((x, y))
            elif event == cv2.EVENT_RBUTTONDOWN:
                close()

        cv2.setMouseCallback(window, on_mouse)
        while True:
            canvas = view.copy()
            for i, outline in enumerate(outlines):
                cv2.polylines(canvas, [(np.array(outline) * scale).astype(np.int32)], True,
                              (0, 255, 0) if i == 0 else (0, 0, 255), 2)
            if points:
                cv2.polylines(canvas, [np.array(points, np.int32)], False, (0, 255, 255), 2)
            text = f"{k + 1}/{len(sample)}  outline the {'LEAF' if not outlines else 'next LESION, or n = next image'}"
            cv2.putText(canvas, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (10, 13):
                close()
            elif key == ord("u"):
                points.pop() if points else (outlines.pop() if outlines else None)
            elif key == ord("q"):
                cv2.destroyAllWindows()
                return
            elif key == ord("n"):
                close()
                if outlines:
                    done[item["name"]] = outlines
                    path.write_text(json.dumps(done))
                    break
    cv2.destroyAllWindows()
    print("All images annotated. Next: score")


def score(folder: Path) -> None:
    annotations = folder / "annotations.json"
    if not annotations.exists():
        raise SystemExit("Nothing annotated yet; run the annotate step first")
    done, records = json.loads(annotations.read_text()), []
    for item in json.loads((folder / "sample.json").read_text()):
        if item["name"] not in done:
            continue
        crop = np.asarray(Image.open(folder / "crops" / (item["name"] + ".png")).convert("RGB"))
        heatmap = np.load(folder / "crops" / (item["name"] + "_heatmap.npy"))
        true_leaf, true_lesion = masks_from_outlines(done[item["name"]], crop.shape[:2])
        if not true_leaf.any():
            print(f"skipped {item['name']}: empty leaf outline")
            continue
        result = compute_severity(crop, heatmap, legacy_sv=item["sv_gradcam_legacy"])
        leaf, _ = leaf_mask(crop)
        leaf = np.asarray(leaf, bool)
        lesion = np.asarray(lesion_mask(crop, leaf), bool)
        records.append(item | {"true_sv": np.count_nonzero(true_lesion) / np.count_nonzero(true_leaf)}
                       | {m: result[m] for m in METHODS}
                       | {"leaf_iou": iou(leaf, true_leaf),
                          "lesion_iou": iou(lesion, true_lesion) if true_lesion.any() else None})
    if not records:
        raise SystemExit("No usable annotations")
    with open(folder / "scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines = summarise(records)
    for source in sorted({r["source"] for r in records}):
        lines += ["", f"== {source} =="] + summarise([r for r in records if r["source"] == source])
    text = "\n".join(lines)
    (folder / "summary.txt").write_text(text + "\n")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("prepare", "annotate", "score"))
    p.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p.add_argument("--per-class", type=int, default=5, help="prepare: leaves per source for each spray class and for healthy")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.step == "prepare":
        prepare(args.dir, args.per_class, args.seed)
    elif args.step == "annotate":
        annotate(args.dir)
    else:
        score(args.dir)


if __name__ == "__main__":
    main()
