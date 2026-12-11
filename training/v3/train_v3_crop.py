#!/usr/bin/env python3
"""Fine-tunes the v3_ext classifier on YOLO leaf crops, to raise field Healthy recall.

Why: analyze_v3_ext.py showed that the YOLO crop, which is what the deployed
pipeline classifies, does not lift Tomato-Village (TV) Healthy recall above
50% (full image 50.0%, crop 45.5%, n=22; the misses go to Leaf_Miner), and
costs ~8 points of TV accuracy. v3_ext was trained on full TV photos only.

What changes compared with `train_v3.py --extend`:
  - TV training images are shown as their YOLO crop (slightly jittered box) in
    --crop-prob of the draws, else as the full photo. PlantVillage images are
    single leaves and Bangladesh ones were already cropped, so those are as is.
  - Healthy gets --healthy-boost times the draws of any other class, and
    --tv-healthy-share of them come from TV.
  - The background/lighting/shadow augmentation, which v3_ext applied to TV
    Healthy only, is applied to every TV class with the same probability.
    On one class alone its artefacts can act as a label cue that real
    photos don't have.
  - Selection / early stopping use val images in crop mode:
        score = 0.6 * macro F1 (TV val crops) + 0.2 * Healthy F1 (TV val crops)
              + 0.2 * macro F1 (Bangladesh val)
    and an epoch can't become "best" if it calls more than
    MAX_EXTRA_BLIGHT_AS_HEALTHY more TV blight crops healthy than v3_ext does.
Test sets are never read here.

This is the last of three steps on the leaf-grouped dataset; training/v3/train_leaf_split.sh
runs all of them in order. "v3_ext" below means leaf_split/v3_ext, not the deployed model.

Starts from leaf_split/v3_ext/checkpoints/best.keras (read-only). Writes only to
models/efficientnetv2_classifier/leaf_split/v3_crop/ (model_v3_crop.keras = best weights)
and the YOLO box cache artifacts/v3_crop/yolo_boxes.json.

Usage (from the project root):
    .venv/bin/python training/v3/train_v3_crop.py --baseline-only   # score v3_ext on val crops, no training
    .venv/bin/python training/v3/train_v3_crop.py                   # train
    .venv/bin/python training/v3/train_v3_crop.py --resume          # after an interruption
Then:
    .venv/bin/python training/v3/analyze_v3_ext.py \\
        --model models/efficientnetv2_classifier/leaf_split/v3_crop/model_v3_crop.keras \\
        --out-dir artifacts/v3_crop_analysis
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets KERAS_BACKEND before keras is imported)
from common import CLASS_INDEX, CLASS_NAMES_V3, IMG_SIZE, PROJECT_ROOT, format_duration  # noqa: E402

import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

from train_v3 import EXT_DIR, BatchProgress, Run, compile_for_stage  # noqa: E402

SOURCE_CKPT = EXT_DIR / "checkpoints" / "best.keras"
CROP_DIR = EXT_DIR.parent / "v3_crop"
BOX_CACHE = PROJECT_ROOT / "artifacts" / "v3_crop" / "yolo_boxes.json"

HEALTHY = CLASS_INDEX["Tomato_healthy"]
BLIGHTS = [CLASS_INDEX["Tomato_Early_blight"], CLASS_INDEX["Tomato_Late_blight"]]
SCORE_WEIGHTS = {"tv_crop_macro_f1": 0.6, "tv_crop_healthy_f1": 0.2, "bd_macro_f1": 0.2}
MAX_EXTRA_BLIGHT_AS_HEALTHY = 1
BOX_JITTER = (-0.05, 0.10)  # each side moves in/out by this fraction of the box size
RUN_ARGS = ("epochs", "patience", "lr", "batch_size", "samples_per_epoch", "unfreeze_units",
            "crop_prob", "healthy_boost", "tv_healthy_share", "tv_augment_prob")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", action="store_true", help="continue the run in v3_crop/ with its own settings")
    p.add_argument("--baseline-only", action="store_true", help="score v3_ext on the val crops and exit; no training")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=common.BATCH_SIZE)
    p.add_argument("--samples-per-epoch", type=int, default=12000)
    p.add_argument("--unfreeze-units", type=int, default=3, help="only used if the optimizer state can't be restored")
    p.add_argument("--crop-prob", type=float, default=0.75)
    p.add_argument("--healthy-boost", type=float, default=1.5)
    p.add_argument("--tv-healthy-share", type=float, default=0.6)
    p.add_argument("--tv-augment-prob", type=float, default=0.4)
    p.add_argument("--workers", type=int, default=6)
    return p.parse_args()


# ---------------------------------------------------------------- data

def is_tv(row: dict) -> bool:
    return row["source_dataset"] == "tomato_village"


def load_boxes(rows: list[dict]) -> dict[str, list[int] | None]:
    """Top YOLO box (xyxy) per TV image, or None without a detection: the same
    leaf the app shows (leaves[0]). Cached, since it never changes."""
    boxes = json.loads(BOX_CACHE.read_text()) if BOX_CACHE.exists() else {}
    todo = [r for r in rows if is_tv(r) and r["new_path"] not in boxes]
    if todo:
        sys.path.insert(0, str(PROJECT_ROOT))
        from PIL import Image

        from src.cropguardian.inference.detector import LeafDetector

        detector = LeafDetector()
        print(f"Finding leaves in {len(todo)} Tomato-Village images (once; cached in "
              f"{BOX_CACHE.relative_to(PROJECT_ROOT)})", flush=True)
        for k, row in enumerate(todo, 1):
            with Image.open(row["path"]) as raw:
                detections = detector.detect(raw.convert("RGB"))
            boxes[row["new_path"]] = list(detections[0].box_xyxy) if detections else None
            if k % 500 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
        BOX_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = BOX_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(boxes))
        os.replace(tmp, BOX_CACHE)
    return boxes


def jitter_box(box, width: int, height: int, rng: np.random.Generator) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    dx1, dy1, dx2, dy2 = rng.uniform(*BOX_JITTER, size=4)
    return (max(0, int(x1 - dx1 * w)), max(0, int(y1 - dy1 * h)),
            min(width, int(x2 + dx2 * w)), min(height, int(y2 + dy2 * h)))


def load_crop(path: Path, box, rng: np.random.Generator | None = None) -> np.ndarray:
    """common.load_image() restricted to `box` (jittered when rng is given).
    EXIF orientation is ignored, like the PIL path the boxes come from."""
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Could not decode {path}")
    if rng is not None:
        box = jitter_box(box, bgr.shape[1], bgr.shape[0], rng)
    x1, y1, x2, y2 = box
    crop = bgr[y1:y2, x1:x2]
    if crop.size == 0:
        crop = bgr
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


def sampling_probabilities(rows: list[dict], healthy_boost: float, tv_healthy_share: float) -> np.ndarray:
    """Equal mass per class except Healthy (x healthy_boost). Healthy splits
    tv_healthy_share to TV and the rest evenly between the other sources' images;
    the other classes split 50/50 between field and PlantVillage, as in v3_ext."""
    labels = np.array([r["label"] for r in rows])
    tv = np.array([is_tv(r) for r in rows])
    field = np.array([r["source_dataset"] != "plantvillage" for r in rows])
    p = np.zeros(len(rows))
    for label in np.unique(labels):
        in_class = labels == label
        healthy = label == HEALTHY
        first, share = (tv, tv_healthy_share) if healthy else (field, 0.5)
        a, b = in_class & first, in_class & ~first
        if a.any() and b.any():
            p[a], p[b] = share / a.sum(), (1 - share) / b.sum()
        else:
            p[in_class] = 1 / in_class.sum()
        if healthy:
            p[in_class] *= healthy_boost
    return p / p.sum()


class CropTrainSequence(common.TrainSequence):
    def __init__(self, rows, boxes, args):
        super().__init__(rows, args.batch_size, args.samples_per_epoch, workers=args.workers, field_share=0.5)
        self.boxes = boxes
        self.crop_prob, self.tv_augment_prob = args.crop_prob, args.tv_augment_prob
        self.backgrounds = [r["path"] for r in rows if is_tv(r) and r["augmented"] == "no"]
        self.probabilities = sampling_probabilities(rows, args.healthy_boost, args.tv_healthy_share)
        self.set_epoch(0)

    def load(self, row: dict, rng: np.random.Generator) -> np.ndarray:
        if not is_tv(row):
            return common.augment(common.load_image(row["path"]), rng)
        box = self.boxes.get(row["new_path"])
        use_crop = box is not None and rng.random() < self.crop_prob
        image = load_crop(row["path"], box, rng) if use_crop else common.load_image(row["path"])
        if rng.random() < self.tv_augment_prob:
            image = common.field_healthy_augment(image, rng, self.backgrounds)
        return common.augment(image, rng)

    def __getitem__(self, index: int):
        rng = np.random.default_rng([self.seed, self.epoch, index])
        batch = [self.rows[i] for i in self.order[index * self.batch_size:(index + 1) * self.batch_size]]
        return np.stack([self.load(r, rng) for r in batch]), np.array([r["label"] for r in batch], np.int32)


class CropEvalSequence(common.EvalSequence):
    """Un-augmented; TV images as their top YOLO crop (full photo if no leaf was found)."""

    def __init__(self, rows, boxes, batch_size, workers):
        super().__init__(rows, batch_size, workers=workers)
        self.boxes = boxes

    def __getitem__(self, index: int):
        batch = self.rows[index * self.batch_size:(index + 1) * self.batch_size]
        return (np.stack([load_crop(r["path"], box) if (box := self.boxes.get(r["new_path"])) else
                          common.load_image(r["path"]) for r in batch]),)


# ---------------------------------------------------------------- selection

def val_metrics(rows: list[dict], pred: np.ndarray) -> dict:
    y = np.array([r["label"] for r in rows])
    tv = np.array([is_tv(r) for r in rows])
    bd = np.array([r["source_dataset"] == "bangladesh" for r in rows])
    _, recall, f1, support = common.per_class_metrics(common.confusion(y[tv], pred[tv]))
    out = {
        "val_macro_f1": common.macro_f1(y, pred),
        "tv_crop_macro_f1": float(f1[support > 0].mean()),
        "tv_crop_accuracy": float((y[tv] == pred[tv]).mean()),
        "tv_crop_healthy_recall": float(recall[HEALTHY]),
        "tv_crop_healthy_f1": float(f1[HEALTHY]),
        "tv_healthy_n": int(support[HEALTHY]),
        "blight_as_healthy": int((np.isin(y[tv], BLIGHTS) & (pred[tv] == HEALTHY)).sum()),
        "bd_macro_f1": common.macro_f1(y[bd], pred[bd]),
    }
    out["score"] = sum(w * out[k] for k, w in SCORE_WEIGHTS.items())
    return out


def is_improvement(metrics: dict, best_score: float, baseline: dict) -> bool:
    return (metrics["score"] > best_score + 1e-4
            and metrics["blight_as_healthy"] <= baseline["blight_as_healthy"] + MAX_EXTRA_BLIGHT_AS_HEALTHY)


def describe(m: dict) -> str:
    return (f"score {m['score']:.4f} | TV crops: acc {m['tv_crop_accuracy']:.4f} F1 {m['tv_crop_macro_f1']:.4f} "
            f"Healthy recall {m['tv_crop_healthy_recall']:.1%} (n={m['tv_healthy_n']}) F1 {m['tv_crop_healthy_f1']:.4f} "
            f"blight->healthy {m['blight_as_healthy']} | BD F1 {m['bd_macro_f1']:.4f} | all val F1 {m['val_macro_f1']:.4f}")


# ---------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    common.check_class_names_match_predictor()
    if not SOURCE_CKPT.exists():
        raise SystemExit(f"No v3_ext checkpoint at {SOURCE_CKPT}")
    val_rows = common.load_manifest("val")

    if args.baseline_only:
        boxes = load_boxes(val_rows)
        model = keras.models.load_model(SOURCE_CKPT, compile=False)
        probs = model.predict(CropEvalSequence(val_rows, boxes, args.batch_size, args.workers), verbose=0)
        print(f"v3_ext on val: {describe(val_metrics(val_rows, probs.argmax(axis=1)))}")
        return

    run = Run(CROP_DIR)
    if args.resume:
        if not run.state_path.exists():
            raise SystemExit(f"--resume given but no run at {run.state_path}")
        state = json.loads(run.state_path.read_text())
        if state["finished"]:
            raise SystemExit(f"The run in {CROP_DIR} already finished")
        for key in RUN_ARGS:
            setattr(args, key, state["args"][key])
    else:
        if run.state_path.exists() or run.last.exists():
            raise SystemExit(f"{CROP_DIR} already holds a run. Use --resume, or move that folder away first "
                             "(this script never overwrites a run).")
        state = {"source_checkpoint": str(SOURCE_CKPT.relative_to(PROJECT_ROOT)),
                 "args": {k: getattr(args, k) for k in RUN_ARGS}, "score_weights": SCORE_WEIGHTS,
                 "epoch": 0, "baseline": None, "best_score": None, "best_epoch": 0,
                 "epochs_since_improvement": 0, "history": [], "finished": False,
                 "started": datetime.now().isoformat(timespec="seconds")}
    run.ckpt_dir.mkdir(parents=True, exist_ok=True)

    device, is_gpu = common.accelerator()
    run.log(f"\n=== {'Resuming' if args.resume else 'Starting'} v3_crop {datetime.now():%Y-%m-%d %H:%M} | "
            f"keras {keras.__version__} [{keras.backend.backend()}] | {device}")
    if not is_gpu:
        run.log("WARNING: no GPU in use -- this will be very slow. Run training/v3/preflight.py.")

    keras.utils.set_random_seed(common.SEED + 2)
    train_rows = common.load_manifest("train")
    boxes = load_boxes(train_rows + val_rows)
    train_seq = CropTrainSequence(train_rows, boxes, args)
    val_seq = CropEvalSequence(val_rows, boxes, args.batch_size, args.workers)
    tv_healthy = sum(p for r, p in zip(train_rows, train_seq.probabilities) if common.is_tv_healthy(r))
    run.log(f"train {len(train_rows)} ({args.samples_per_epoch} draws/epoch, {len(train_seq)} steps) | "
            f"val {len(val_rows)} | TV Healthy {tv_healthy:.1%} of draws (~{tv_healthy * args.samples_per_epoch:.0f}/epoch)")

    checkpoint = run.last if args.resume and run.last.exists() else SOURCE_CKPT
    model = keras.models.load_model(checkpoint)
    if model.optimizer is None:
        run.log("Checkpoint has no optimizer state; recompiling (Adam moments restart)")
        compile_for_stage(model, "B", argparse.Namespace(lr_b=args.lr, unfreeze_units=args.unfreeze_units))
    model.optimizer.learning_rate = args.lr
    run.log(f"Loaded {checkpoint.relative_to(PROJECT_ROOT)} "
            f"({common.count_params(model.trainable_weights):,} trainable params), lr {args.lr}")

    def validate() -> dict:
        return val_metrics(val_rows, model.predict(val_seq, verbose=0).argmax(axis=1))

    if state["baseline"] is None:
        state["baseline"] = validate()
        state["best_score"] = state["baseline"]["score"]
        shutil.copyfile(SOURCE_CKPT, run.best)
        run.save_state(state)
        run.log(f"[start v3_ext] {describe(state['baseline'])}  <- baseline to beat")

    while state["epoch"] < args.epochs and state["epochs_since_improvement"] < args.patience:
        label = f"[C {state['epoch'] + 1:02d}/{args.epochs}]"
        train_seq.set_epoch(2000 + state["epoch"])  # not a replay of the v3 / v3_ext draws
        start = time.time()
        fit = model.fit(train_seq, epochs=1, verbose=0, callbacks=[BatchProgress(label, len(train_seq))])
        metrics = validate()
        seconds = time.time() - start

        state["epoch"] += 1
        improved = is_improvement(metrics, state["best_score"], state["baseline"])
        state["history"].append({"epoch": state["epoch"], "loss": float(fit.history["loss"][-1]), **metrics,
                                 "seconds": seconds})
        run.save_last(model)
        if improved:
            shutil.copyfile(run.last, run.best)
            state.update(best_score=metrics["score"], best_epoch=state["epoch"], epochs_since_improvement=0)
        else:
            state["epochs_since_improvement"] += 1
        run.save_state(state)
        remaining = (args.epochs - state["epoch"]) * float(np.mean([h["seconds"] for h in state["history"]]))
        run.log(f"{label} loss {state['history'][-1]['loss']:.4f} | {describe(metrics)}{' *best' if improved else ''}"
                f" | {format_duration(seconds)} | ETA <= {format_duration(remaining)}")

    final = CROP_DIR / "model_v3_crop.keras"
    shutil.copyfile(run.best, final)
    (CROP_DIR / "class_names.json").write_text(json.dumps(CLASS_NAMES_V3, indent=2))
    (CROP_DIR / "history.json").write_text(json.dumps(state["history"], indent=2))
    state["finished"] = True
    state["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run.save_state(state)
    best = f"epoch {state['best_epoch']}" if state["best_epoch"] else "the starting v3_ext weights (no epoch beat them)"
    run.log(f"Done. Best score {state['best_score']:.4f} at {best} -> {final}")
    run.log(f"Next: .venv/bin/python training/v3/analyze_v3_ext.py --model {final.relative_to(PROJECT_ROOT)} "
            "--out-dir artifacts/v3_crop_analysis")


if __name__ == "__main__":
    main()
