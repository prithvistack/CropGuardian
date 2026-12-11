#!/usr/bin/env python3
"""Precaution-threshold calibration and YOLO-crop re-score for a v3 model
(by default the leaf-split one; the report in artifacts/v3_ext_analysis/ was made with the deployed
v3_ext on the older per-photo split, whose test leaves overlap its training leaves).

Read-only on the model, the dataset and configs/pathogen_params.json; writes
only to artifacts/v3_crop_analysis/ (--out-dir):
    predictions.csv                 test_field_tv, one row per image per mode (full, crop)
    predictions_test_all_crop.csv   whole test split in crop mode (Part A secondary check)
    report.txt                      everything printed
    inspect/                        copies of images for a visual check (originals untouched)

Modes
  full  whole image -> classifier, same preprocessing as evaluate_v3.py
        (common.load_image: RGB decode ignoring EXIF, bilinear squash to 384x384).
  crop  the deployment path: the image opened the way api/arduino_bridge.py
        opens an upload (PIL, convert("RGB")), then
        src/cropguardian/inference/detector.LeafDetector.detect() + .crop()
        -- the exact calls DiseasePipeline.run() makes -- then each crop goes
        through the same 384x384 bilinear preprocessing into the v3_ext model.
        Like DiseasePipeline, every detected leaf is classified; the image's
        prediction is leaves[0] (highest YOLO confidence), which is the leaf the
        Disease Detection page shows. No detection -> the pipeline returns no
        leaves and the app shows "No Leaf Detected": recorded as pred NO_LEAF
        and counted as wrong.

The precaution rule calibrated in Part A has no sensor data here, so the
Er >= 0.5 condition is ignored: rescue/false-trigger counts are upper bounds.

Usage:
    .venv/bin/python training/v3/analyze_v3_ext.py
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets KERAS_BACKEND before keras is imported)
from common import CLASS_INDEX, CLASS_NAMES_V3, PROJECT_ROOT  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT))
import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.cropguardian.inference.detector import DEFAULT_CONFIDENCE_THRESHOLD, LeafDetector  # noqa: E402

DEFAULT_MODEL = PROJECT_ROOT / "models" / "efficientnetv2_classifier" / "leaf_split" / "v3_crop" / "model_v3_crop.keras"
OUT_DIR = PROJECT_ROOT / "artifacts" / "v3_crop_analysis"  # artifacts/v3_ext_analysis/ is the old-split report
PATHOGEN_PARAMS = PROJECT_ROOT / "configs" / "pathogen_params.json"

ADVISORY = [
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_Leaf_Miner",
    "Tomato_Insect_Damage",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_Spotted_Wilt_Virus",
    "Tomato_Nutrient_Deficiency",
]
HIGH_HARM = ["Tomato_Late_blight", "Tomato_Early_blight"]
HEALTHY = "Tomato_healthy"
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
NO_LEAF = "NO_LEAF"
LABELS = CLASS_NAMES_V3 + [NO_LEAF]  # NO_LEAF only ever appears as a crop-mode prediction
SHORT = {
    "Tomato_Bacterial_spot": "Bacterial_spot", "Tomato_Early_blight": "Early_blight",
    "Tomato_Late_blight": "Late_blight", "Tomato_Leaf_Mold": "Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Septoria", "Tomato_Spider_mites_Two_spotted_spider_mite": "Spider_mites",
    "Tomato__Target_Spot": "Target_Spot", "Tomato__Tomato_YellowLeaf__Curl_Virus": "YellowLeaf_Curl",
    "Tomato__Tomato_mosaic_virus": "Mosaic_virus", "Tomato_healthy": "healthy",
    "Tomato_Leaf_Miner": "Leaf_Miner", "Tomato_Nutrient_Deficiency": "Nutrient_Def",
    "Tomato_Spotted_Wilt_Virus": "Spotted_Wilt", "Tomato_Insect_Damage": "Insect_Damage",
    "Tomato_Cercospora_Leaf_Mold": "Cercospora", NO_LEAF: "NO_LEAF",
}
CSV_COLUMNS = ["path", "true_class", "mode", "yolo_detected", "n_leaves", "pred_class", "top1_prob",
               "top2_class", "top2_prob", *CLASS_NAMES_V3]


class Report:
    """Collects detail lines; the summary is assembled at the end and printed first."""

    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, line: str = "") -> None:
        self.lines.append(line)


# ---------------------------------------------------------------- inference

def preprocess_array(rgb: np.ndarray) -> np.ndarray:
    """Same resize as common.load_image (float32, bilinear, no antialias) for an in-memory RGB crop."""
    return cv2.resize(rgb.astype(np.float32), (common.IMG_SIZE, common.IMG_SIZE), interpolation=cv2.INTER_LINEAR)


def predict_batches(model: keras.Model, images: list[np.ndarray], batch_size: int) -> np.ndarray:
    if not images:
        return np.zeros((0, len(CLASS_NAMES_V3)), np.float32)
    out = [model.predict(np.stack(images[i:i + batch_size]), verbose=0) for i in range(0, len(images), batch_size)]
    return np.concatenate(out)


def record(row: dict, mode: str, probs: np.ndarray | None, yolo_detected=None, n_leaves=None) -> dict:
    rec = {"path": row["new_path"], "true_class": row["class"], "mode": mode,
           "yolo_detected": yolo_detected, "n_leaves": n_leaves}
    if probs is None:
        return rec | {"pred_class": NO_LEAF, "top1_prob": None, "top2_class": None, "top2_prob": None,
                      "probs": None}
    order = np.argsort(-probs)
    return rec | {"pred_class": CLASS_NAMES_V3[order[0]], "top1_prob": float(probs[order[0]]),
                  "top2_class": CLASS_NAMES_V3[order[1]], "top2_prob": float(probs[order[1]]),
                  "probs": probs}


def run_full(model, rows, args) -> list[dict]:
    probs = model.predict(common.EvalSequence(rows, args.batch_size, workers=args.workers), verbose=0)
    return [record(r, "full", p) for r, p in zip(rows, probs)]


def run_crop(model, detector: LeafDetector, rows, args, keep_crops: bool = False):
    """Returns (records, crops_by_path). Classifies every detected leaf like
    DiseasePipeline.run; the image's prediction is leaves[0]."""
    leaf_inputs, owners, n_leaves, crops = [], [], [], {}
    for k, row in enumerate(rows):
        with Image.open(row["path"]) as raw:
            image = raw.convert("RGB")  # as api/arduino_bridge.py: Image.open(...).convert("RGB")
        detections = detector.detect(image)
        n_leaves.append(len(detections))
        for j, detection in enumerate(detections):
            crop = detector.crop(image, detection)
            leaf_inputs.append(preprocess_array(np.asarray(crop)))
            owners.append((k, j))
            if keep_crops and j == 0:
                crops[row["new_path"]] = crop
        if (k + 1) % 200 == 0:
            print(f"  YOLO {k + 1}/{len(rows)}", flush=True)
    probs = predict_batches(model, leaf_inputs, args.batch_size)
    first_leaf = {k: probs[i] for i, (k, j) in enumerate(owners) if j == 0}
    records = [record(r, "crop", first_leaf.get(k), yolo_detected=n_leaves[k] > 0, n_leaves=n_leaves[k])
               for k, r in enumerate(rows)]
    return records, crops


def write_csv(path: Path, records: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            probs = rec["probs"]
            row = {k: rec[k] for k in CSV_COLUMNS[:9]}
            for k in ("top1_prob", "top2_prob"):
                row[k] = "" if row[k] is None else f"{row[k]:.6f}"
            for k in ("yolo_detected", "n_leaves"):
                row[k] = "" if row[k] is None else row[k]
            for i, name in enumerate(CLASS_NAMES_V3):
                row[name] = "" if probs is None else f"{probs[i]:.6f}"
            writer.writerow(row)


# ---------------------------------------------------------------- analysis helpers

def rank_of(rec: dict, cls: str) -> int | None:
    if rec["probs"] is None:
        return None
    p = rec["probs"][CLASS_INDEX[cls]]
    return 1 + int((rec["probs"] > p).sum())


def prob_of(rec: dict, cls: str) -> float | None:
    return None if rec["probs"] is None else float(rec["probs"][CLASS_INDEX[cls]])


def table(rows: list[list[str]], header: list[str]) -> list[str]:
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = lambda r: "  ".join(str(x).ljust(w) for x, w in zip(r, widths))  # noqa: E731
    return [fmt(header), fmt(["-" * w for w in widths]), *[fmt(r) for r in rows]]


def precaution_analysis(records: list[dict], mode: str, out: Report) -> dict:
    """Part A for one mode. Returns {t: (rescued, missed, false_triggers)}."""
    missed = [r for r in records if r["true_class"] in HIGH_HARM and r["pred_class"] in ADVISORY]
    by_true = Counter(r["true_class"] for r in missed)
    unrescuable = [r for r in missed if (rank_of(r, r["true_class"]) or 99) >= 3]
    rank2_low = [r for r in missed if rank_of(r, r["true_class"]) == 2 and prob_of(r, r["true_class"]) < min(THRESHOLDS)]
    high_to_healthy = [r for r in records if r["true_class"] in HIGH_HARM and r["pred_class"] == HEALTHY]
    candidates = [r for r in records if (r["true_class"] in ADVISORY or r["true_class"] == HEALTHY)
                  and r["pred_class"] in ADVISORY and r["top2_class"] in HIGH_HARM]

    out(f"--- Part A, mode={mode} ---")
    out(f"MISSED high-harm (true high-harm, top-1 advisory): {len(missed)}  "
        + ", ".join(f"{SHORT[c]} {n}" for c, n in sorted(by_true.items())))
    out(f"  not rescuable at any t (true class rank >= 3): {len(unrescuable)}")
    for r in unrescuable:
        out(f"    {r['path']}  true={SHORT[r['true_class']]}  pred={SHORT[r['pred_class']]} "
            f"rank={rank_of(r, r['true_class'])}  p_true={prob_of(r, r['true_class']):.3f}")
    if rank2_low:
        out(f"  rank 2 but below t={min(THRESHOLDS)}: {len(rank2_low)}")
    out(f"  (outside this rule: true high-harm predicted healthy: {len(high_to_healthy)})")

    results = {}
    rows = []
    for t in THRESHOLDS:
        rescued = [r for r in missed if r["top2_class"] == r["true_class"] and r["top2_prob"] >= t]
        false = [r for r in candidates if r["top2_prob"] >= t]
        results[t] = (len(rescued), len(missed), len(false))
        rescued_by = Counter(r["true_class"] for r in rescued)
        false_by = Counter(r["true_class"] for r in false)
        rows.append([f"{t:.2f}", f"{len(rescued)}/{len(missed)}",
                     ", ".join(f"{SHORT[c]} {n}" for c, n in sorted(rescued_by.items())) or "-",
                     str(len(false)), ", ".join(f"{SHORT[c]} {n}" for c, n in sorted(false_by.items())) or "-"])
    out()
    for line in table(rows, ["t", "rescued/missed", "rescued by class", "false triggers", "false by true class"]):
        out(line)
    out("(upper bound: the real rule also needs Er(top-2) >= 0.5, which needs sensor data these images don't have)")
    out()
    return results


def false_trigger_table(records: list[dict], label: str, out: Report) -> None:
    candidates = [r for r in records if (r["true_class"] in ADVISORY or r["true_class"] == HEALTHY)
                  and r["pred_class"] in ADVISORY and r["top2_class"] in HIGH_HARM]
    pool = sum(1 for r in records if r["true_class"] in ADVISORY or r["true_class"] == HEALTHY)
    out(f"--- Part A secondary: false triggers, {label} (n advisory/healthy images = {pool}) ---")
    rows = []
    for t in THRESHOLDS:
        false = [r for r in candidates if r["top2_prob"] >= t]
        by = Counter(r["true_class"] for r in false)
        rows.append([f"{t:.2f}", str(len(false)), ", ".join(f"{SHORT[c]} {n}" for c, n in sorted(by.items())) or "-"])
    for line in table(rows, ["t", "false triggers", "by true class"]):
        out(line)
    out()


def late_blight_detail(records: list[dict], mode: str, out: Report) -> None:
    hits = [r for r in records if r["true_class"] == "Tomato_Late_blight"
            and r["pred_class"] in ("Tomato_Spotted_Wilt_Virus", "Tomato_Nutrient_Deficiency")]
    out(f"--- Late_blight predicted Spotted_Wilt / Nutrient_Def, mode={mode}: {len(hits)} ---")
    rows = [[r["path"], SHORT[r["pred_class"]], f"{r['top1_prob']:.3f}", str(rank_of(r, "Tomato_Late_blight")),
             f"{prob_of(r, 'Tomato_Late_blight'):.3f}"] for r in hits]
    for line in table(rows, ["path", "pred", "top1_prob", "LB rank", "LB prob"]) if rows else ["(none)"]:
        out(line)
    out()


def metrics(records: list[dict]) -> dict:
    y_true = np.array([LABELS.index(r["true_class"]) for r in records])
    y_pred = np.array([LABELS.index(r["pred_class"]) for r in records])
    cm = common.confusion(y_true, y_pred, len(LABELS))
    precision, recall, f1, support = common.per_class_metrics(cm)
    present = support > 0
    off = cm.copy()
    np.fill_diagonal(off, 0)
    confusions = sorted(((int(off[i, j]), LABELS[i], LABELS[j]) for i in range(len(LABELS))
                         for j in range(len(LABELS)) if off[i, j]), reverse=True)
    return {"accuracy": float((y_true == y_pred).mean()), "macro_f1": float(f1[present].mean()), "cm": cm,
            "per_class": {LABELS[i]: (precision[i], recall[i], f1[i], int(support[i]))
                          for i in range(len(LABELS)) if present[i]},
            "confusions": confusions}


def pair_count(m: dict, true_cls: str, pred_cls: str) -> int:
    return int(m["cm"][LABELS.index(true_cls), LABELS.index(pred_cls)])


# ---------------------------------------------------------------- inspection images

def save_inspect(folder: Path, rec: dict, crop: Image.Image | None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    src = PROJECT_ROOT / rec["path"]
    stem = src.stem  # dataset files have safe names (tv_000123); never formatted with %
    shutil.copyfile(src, folder / (stem + "_full" + src.suffix.lower()))
    if crop is not None:
        crop.save(folder / (stem + "_crop.jpg"), "JPEG", quality=95)


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=common.BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR,
                        help="use a separate folder per model so earlier reports are kept")
    args = parser.parse_args()
    out_dir = PROJECT_ROOT / args.out_dir  # an absolute --out-dir stays as is
    if not args.model.exists():
        raise SystemExit(f"No model at {args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = Report()
    started = time.time()

    device, _ = common.accelerator()
    print(f"Classifier: keras {keras.__version__} [{keras.backend.backend()}] on {device}", flush=True)
    model = keras.models.load_model(args.model, compile=False)
    if model.output_shape[-1] != len(CLASS_NAMES_V3):
        raise SystemExit(f"{args.model} has {model.output_shape[-1]} outputs, expected {len(CLASS_NAMES_V3)}")
    detector = LeafDetector()
    detector.detect(Image.new("RGB", (64, 64)))  # warm-up so the device is known
    yolo_device = getattr(getattr(detector.model, "predictor", None), "device", "ultralytics default")
    print(f"YOLO leaf detector: {detector.weights_path.relative_to(PROJECT_ROOT)} on {yolo_device}, "
          f"conf >= {DEFAULT_CONFIDENCE_THRESHOLD}", flush=True)

    out("=== Setup ===")
    out(f"model: {args.model.relative_to(PROJECT_ROOT) if args.model.is_relative_to(PROJECT_ROOT) else args.model}")
    out(f"classifier device: {device} | YOLO device: {yolo_device} | YOLO conf >= {DEFAULT_CONFIDENCE_THRESHOLD}")
    out("crop mode = DiseasePipeline.run(): every YOLO box is cropped (clipped to the image) and classified; "
        "the image's prediction is leaves[0], the highest-confidence box, which the Disease Detection page shows. "
        "No detection -> no leaves -> app shows 'No Leaf Detected'; recorded here as NO_LEAF and counted wrong.")
    out("crop-mode preprocessing note: deployment's predictor.py resizes with PIL bicubic into the 10-class TFLite "
        "model; here crops use the evaluate_v3.py bilinear resize into the v3_ext Keras model.")
    config = json.loads(PATHOGEN_PARAMS.read_text())["diseases"]  # read-only cross-check
    out("class sets used (exact model class names):")
    out("  ADVISORY : " + ", ".join(ADVISORY))
    out("  HIGH-HARM: " + ", ".join(HIGH_HARM))
    cfg_adv = sorted(k for k, v in config.items() if v.get("action") == "advisory")
    cfg_high = sorted(k for k, v in config.items() if v.get("high_harm"))
    out(f"  matches configs/pathogen_params.json: advisory {'yes' if cfg_adv == sorted(ADVISORY) else 'NO -> ' + str(cfg_adv)}, "
        f"high_harm {'yes' if cfg_high == sorted(HIGH_HARM) else 'NO -> ' + str(cfg_high)}")
    for name in ADVISORY + HIGH_HARM:
        assert name in CLASS_INDEX, name
    out()

    # Part 0
    field_rows = common.load_manifest("test_field_tv")
    print(f"Part 0: test_field_tv ({len(field_rows)}) full mode ...", flush=True)
    full = run_full(model, field_rows, args)
    print("Part 0: test_field_tv crop mode (YOLO -> crop -> classifier) ...", flush=True)
    crop, crops = run_crop(model, detector, field_rows, args, keep_crops=True)
    write_csv(out_dir / "predictions.csv", full + crop)
    test_rows = common.load_manifest("test")
    print(f"Part A secondary: whole test split ({len(test_rows)}) crop mode ...", flush=True)
    test_crop, _ = run_crop(model, detector, test_rows, args)
    write_csv(out_dir / "predictions_test_all_crop.csv", test_crop)

    # Part A
    out("=== Part A: precaution-rule calibration (test_field_tv) ===")
    part_a = {"full": precaution_analysis(full, "full", out), "crop": precaution_analysis(crop, "crop", out)}
    false_trigger_table(test_crop, "whole test split (all sources), crop mode", out)
    late_blight_detail(full, "full", out)
    late_blight_detail(crop, "crop", out)

    # Part B
    out("=== Part B: full vs crop on test_field_tv ===")
    detected = [r for r in crop if r["yolo_detected"]]
    no_leaf = [r for r in crop if not r["yolo_detected"]]
    out(f"YOLO detection: {len(detected)}/{len(crop)} images ({len(detected) / len(crop):.1%}) had >= 1 leaf; "
        f"{len(no_leaf)} had none (pipeline returns no leaves -> 'No Leaf Detected', no classification, no decision).")
    leaves_hist = Counter(r["n_leaves"] for r in crop)
    out("leaves per image: " + ", ".join(f"{k}: {v}" for k, v in sorted(leaves_hist.items())))
    rows = []
    for cls in sorted({r["true_class"] for r in crop}):
        group = [r for r in crop if r["true_class"] == cls]
        miss = sum(1 for r in group if not r["yolo_detected"])
        rows.append([SHORT[cls], str(len(group)), str(miss), f"{1 - miss / len(group):.1%}"])
    for line in table(rows, ["true class", "n", "no leaf", "detection rate"]):
        out(line)
    out()

    m_full, m_crop = metrics(full), metrics(crop)
    m_crop_det = metrics(detected) if detected else None
    out(f"full: accuracy {m_full['accuracy']:.1%}, macro F1 {m_full['macro_f1']:.4f}")
    out(f"crop: accuracy {m_crop['accuracy']:.1%}, macro F1 {m_crop['macro_f1']:.4f} (NO_LEAF counted wrong)")
    if m_crop_det:
        out(f"crop, detected images only (n={len(detected)}): accuracy {m_crop_det['accuracy']:.1%}, "
            f"macro F1 {m_crop_det['macro_f1']:.4f}")
    out("macro F1 is over the true classes present (6); NO_LEAF is never a true class.")
    out()
    rows = []
    for cls in [c for c in LABELS if c in m_full["per_class"]]:
        pf, rf, ff, n = m_full["per_class"][cls]
        pc, rc, fc, _ = m_crop["per_class"][cls]
        rows.append([SHORT[cls], str(n), f"{pf:.3f}/{rf:.3f}/{ff:.3f}", f"{pc:.3f}/{rc:.3f}/{fc:.3f}"])
    for line in table(rows, ["class", "support", "full P/R/F1", "crop P/R/F1"]):
        out(line)
    out()
    for label, m in (("full", m_full), ("crop", m_crop)):
        out(f"top confusions ({label}): " + "; ".join(f"{SHORT[t]} -> {SHORT[p]} x{n}" for n, t, p in m["confusions"][:8]))
    out()
    for label, m in (("full", m_full), ("crop", m_crop)):
        out(f"{label}: healthy recall {m['per_class'][HEALTHY][1]:.1%} "
            f"(healthy -> Leaf_Miner x{pair_count(m, HEALTHY, 'Tomato_Leaf_Miner')}), "
            f"Late_blight -> Spotted_Wilt x{pair_count(m, 'Tomato_Late_blight', 'Tomato_Spotted_Wilt_Virus')}")
    out()

    # Part C
    inspect = out_dir / "inspect"
    by_path = {"full": {r["path"]: r for r in full}, "crop": {r["path"]: r for r in crop}}
    counts = Counter()
    for path in sorted(by_path["full"]):
        rf, rc = by_path["full"][path], by_path["crop"][path]
        if rf["true_class"] == HEALTHY and "Tomato_Leaf_Miner" in (rf["pred_class"], rc["pred_class"]):
            save_inspect(inspect / "healthy_as_leafminer", rf, crops.get(path))
            counts["healthy_as_leafminer"] += 1
        if rf["true_class"] == "Tomato_Late_blight" and "Tomato_Spotted_Wilt_Virus" in (rf["pred_class"], rc["pred_class"]):
            save_inspect(inspect / "lateblight_as_spottedwilt", rf, crops.get(path))
            counts["lateblight_as_spottedwilt"] += 1
        if not rc["yolo_detected"]:
            save_inspect(inspect / "no_leaf_detected", rf, None)
            counts["no_leaf_detected"] += 1
    out("=== Part C: images for visual check (copies; originals untouched) ===")
    for name in ("healthy_as_leafminer", "lateblight_as_spottedwilt", "no_leaf_detected"):
        out(f"{inspect / name}/: {counts[name]} image(s)"
            + ("" if name == "no_leaf_detected" else " (<stem>_full + <stem>_crop when a leaf was detected)"))
    out(f"\nruntime {common.format_duration(time.time() - started)}")

    # Summary first
    summary = [
        f"=== SUMMARY ({args.model.stem.removeprefix('model_')}, test_field_tv n={len(full)}) ===",
        f"YOLO detection: {len(detected)}/{len(crop)} ({len(detected) / len(crop):.1%}); no leaf: {len(no_leaf)}",
        f"full: acc {m_full['accuracy']:.1%}  macro F1 {m_full['macro_f1']:.4f}",
        f"crop: acc {m_crop['accuracy']:.1%}  macro F1 {m_crop['macro_f1']:.4f}"
        + (f"  (detected only: acc {m_crop_det['accuracy']:.1%}, F1 {m_crop_det['macro_f1']:.4f})" if m_crop_det else ""),
        f"healthy recall: full {m_full['per_class'][HEALTHY][1]:.1%}, crop {m_crop['per_class'][HEALTHY][1]:.1%}",
        f"Late_blight -> Spotted_Wilt: full {pair_count(m_full, 'Tomato_Late_blight', 'Tomato_Spotted_Wilt_Virus')}, "
        f"crop {pair_count(m_crop, 'Tomato_Late_blight', 'Tomato_Spotted_Wilt_Virus')}",
        "Part A, crop mode (upper bound, no Er check):",
    ]
    summary += ["  " + line for line in table(
        [[f"{t:.2f}", f"{res}/{miss}", str(false)] for t, (res, miss, false) in part_a["crop"].items()],
        ["t", "rescued/missed", "false triggers"])]
    summary.append("")

    text = "\n".join(summary + out.lines)
    print("\n" + text)
    (out_dir / "report.txt").write_text(text + "\n")
    print(f"\nWrote {out_dir / 'report.txt'}, predictions.csv, "
          f"predictions_test_all_crop.csv, inspect/")


if __name__ == "__main__":
    main()
