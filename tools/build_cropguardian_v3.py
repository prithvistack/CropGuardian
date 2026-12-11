#!/usr/bin/env python3
"""Builds datasets/cropguardian_v3/ -- the curated 15-class tomato leaf
dataset (PlantVillage + Tomato-Village Variant-a + Bangladesh/Daffodil) for
retraining the classifier. Dapoli is excluded.

Read-only on every source: datasets/plantvillage_tomato/, datasets/raw/...
Everything is written under datasets/cropguardian_v3/:

    {train,val,test,test_field}/<class>/*.jpg
    manifest.csv        one row per output file (see MANIFEST_COLUMNS)
    build_report.json   counts, fallbacks, skipped files

Pipeline:
  1. PlantVillage: existing split kept. 14 exact-duplicate pairs collapsed;
     when a pair spans splits the held-out copy (test > val > train) is kept
     so no image leaks between train and evaluation.
  2. Tomato-Village Variant-a: its own train/val/test kept; non-image files
     (desktop.ini) skipped.
  3. Bangladesh: exact duplicates dropped, stratified 70/15/15 split per
     class by photo (seed 42), then each photo is run through the YOLOv8n
     leaf detector; up to 3 largest boxes with shorter side >= 128 px are
     cropped, falling back to a centre square crop when nothing usable is
     detected. Crops are resized to shorter side 384 and saved as JPEG q95.
  4. test_field/ = Tomato-Village test + Bangladesh test (real-field only).
  5. Train-only augmentation: Tomato_Insect_Damage and
     Tomato_Cercospora_Leaf_Mold are topped up to ~500 images, and every
     class gets augmented copies of a random 17.5% of its train images, so
     augmentation itself isn't a class signal. Backgrounds come from
     Tomato-Village *train* images (never Bangladesh, never val/test).

Source filenames (Bangladesh ones contain a literal "%02d") are never used
as format strings -- every output gets a fresh <source>_<n>.jpg name and the
original path is recorded in the manifest.

With --leaf-split the Tomato-Village and Bangladesh splits come from
configs/leaf_split.csv instead (no leaf is in two splits; see
tools/make_leaf_split.py), the crops in configs/excluded_crops.csv are left
out, the Bangladesh train backgrounds are replaced right away
(datasets/cropguardian_v3/scripts/patch_bd_backgrounds.py) and everything goes
to datasets/cropguardian_v3_leaf/. datasets/cropguardian_v3/ isn't touched.

Usage:
    .venv/bin/python tools/build_cropguardian_v3.py --leaf-split
    .venv/bin/python tools/build_cropguardian_v3.py [--force]      # the original, per-photo split
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PV_ROOT = PROJECT_ROOT / "datasets" / "plantvillage_tomato"
TV_ROOT = PROJECT_ROOT / "datasets" / "raw" / "tomato_village" / "Variant-a(Multiclass Classification)"
BD_ROOT = PROJECT_ROOT / "datasets" / "raw" / "Tomato leaf diseases" / "Tomato Leaf"
OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "cropguardian_v3"
LEAF_OUTPUT_ROOT = PROJECT_ROOT / "datasets" / "cropguardian_v3_leaf"
LEAF_SPLIT = PROJECT_ROOT / "configs" / "leaf_split.csv"
EXCLUDED_CROPS = PROJECT_ROOT / "configs" / "excluded_crops.csv"
DETECTOR_WEIGHTS = PROJECT_ROOT / "artifacts" / "yolo_leaf_detector" / "tomato_leaf_detector" / "weights" / "best.pt"
DETECTOR_CONFIDENCE = 0.25  # same default as src/cropguardian/inference/detector.py

SEED = 42
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# The first 10 are predictor.py's CLASS_NAMES verbatim (not imported: that
# module pulls in the TFLite runtime).
CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
    "Tomato_Leaf_Miner",
    "Tomato_Nutrient_Deficiency",
    "Tomato_Spotted_Wilt_Virus",
    "Tomato_Insect_Damage",
    "Tomato_Cercospora_Leaf_Mold",
]

TV_CLASS_MAP = {
    "Early_blight": "Tomato_Early_blight",
    "Late_blight": "Tomato_Late_blight",
    "Healthy": "Tomato_healthy",
    "Leaf Miner": "Tomato_Leaf_Miner",
    "Magnesium Deficiency": "Tomato_Nutrient_Deficiency",
    "Nitrogen Deficiency": "Tomato_Nutrient_Deficiency",
    "Pottassium Deficiency": "Tomato_Nutrient_Deficiency",
    "Spotted Wilt Virus": "Tomato_Spotted_Wilt_Virus",
}
BD_CLASS_MAP = {
    "Early Blight": "Tomato_Early_blight",
    "Late Blight": "Tomato_Late_blight",
    "Healthy": "Tomato_healthy",
    "Bacterial Spot": "Tomato_Bacterial_spot",
    "Spider Mites": "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Leaf Mold": "Tomato_Leaf_Mold",
    "Tomato Leaf Curl Virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Leaf Miner": "Tomato_Leaf_Miner",
    "Insect Damage": "Tomato_Insect_Damage",
    "Cercospora leaf mold": "Tomato_Cercospora_Leaf_Mold",
}
# Folders we'd drop if present (the brief mentions one; it isn't in the current download).
BD_DROP_FOLDERS = {"Uncategorized", "Other", "Uncategorized/Other"}

BD_SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
BD_MIN_CROP_SIDE = 128
BD_MAX_CROPS = 3
BD_OUTPUT_SHORT_SIDE = 384
JPEG_QUALITY = 95

BOOSTED_CLASSES = {"Tomato_Insect_Damage": 500, "Tomato_Cercospora_Leaf_Mold": 500}
BASELINE_AUG_FRACTION = 0.175

MANIFEST_COLUMNS = [
    "new_path", "class", "source_dataset", "split", "original_path",
    "augmented", "augmentation_types", "preprocessing",
]


@dataclass
class Item:
    source: str           # plantvillage | tomato_village | bangladesh
    split: str
    cls: str
    src_path: Path        # raw file on disk
    new_path: Path | None = None
    preprocessing: str = ""
    extra: dict = field(default_factory=dict)


def rel(path: Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_images(folder: Path, skipped: list[dict]) -> list[Path]:
    images = []
    for path in sorted(folder.iterdir()):
        if path.name == ".DS_Store":
            continue
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
        else:
            skipped.append({"path": rel(path), "reason": "not an image"})
    return images


# ---------------------------------------------------------------- collection

def collect_plantvillage(skipped: list[dict]) -> list[Item]:
    items = []
    for split in SPLITS:
        for class_dir in sorted(p for p in (PV_ROOT / split).iterdir() if p.is_dir()):
            if class_dir.name not in CLASS_NAMES[:10]:
                raise ValueError(f"Unexpected PlantVillage class folder: {class_dir}")
            items += [Item("plantvillage", split, class_dir.name, p) for p in list_images(class_dir, skipped)]

    # Keep the held-out copy when a duplicate pair spans splits.
    split_rank = {"test": 0, "val": 1, "train": 2}
    by_hash = defaultdict(list)
    for item in items:
        by_hash[md5(item.src_path)].append(item)
    kept = []
    for group in by_hash.values():
        group.sort(key=lambda it: (split_rank[it.split], str(it.src_path)))
        kept.append(group[0])
        for dup in group[1:]:
            skipped.append({
                "path": rel(dup.src_path),
                "reason": f"PlantVillage exact duplicate of {rel(group[0].src_path)}",
            })
    kept.sort(key=lambda it: str(it.src_path))
    return kept


def collect_tomato_village(skipped: list[dict]) -> list[Item]:
    items = []
    for split in SPLITS:
        for class_dir in sorted(p for p in (TV_ROOT / split).iterdir() if p.is_dir()):
            if class_dir.name not in TV_CLASS_MAP:
                raise ValueError(f"Unmapped Tomato-Village class folder: {class_dir}")
            cls = TV_CLASS_MAP[class_dir.name]
            items += [Item("tomato_village", split, cls, p) for p in list_images(class_dir, skipped)]
    seen = {}
    unique = []
    for item in items:
        digest = md5(item.src_path)
        if digest in seen:
            skipped.append({"path": rel(item.src_path), "reason": f"Tomato-Village duplicate of {rel(seen[digest])}"})
            continue
        seen[digest] = item.src_path
        unique.append(item)
    return unique


def collect_bangladesh(skipped: list[dict]) -> dict[str, list[Path]]:
    photos_by_class = {}
    for class_dir in sorted(p for p in BD_ROOT.iterdir() if p.is_dir()):
        if class_dir.name in BD_DROP_FOLDERS:
            skipped.append({"path": rel(class_dir), "reason": "Bangladesh uncategorized folder dropped"})
            continue
        if class_dir.name not in BD_CLASS_MAP:
            raise ValueError(f"Unmapped Bangladesh class folder: {class_dir}")
        cls = BD_CLASS_MAP[class_dir.name]
        by_hash = defaultdict(list)
        for path in list_images(class_dir, skipped):
            by_hash[md5(path)].append(path)
        kept = []
        for group in by_hash.values():
            # "IMG_5596 2_..." is the copy; prefer the shorter original name.
            group.sort(key=lambda p: (len(p.name), p.name))
            kept.append(group[0])
            for dup in group[1:]:
                skipped.append({"path": rel(dup), "reason": f"Bangladesh exact duplicate of {rel(group[0])}"})
        photos_by_class.setdefault(cls, []).extend(sorted(kept))
    return photos_by_class


def load_leaf_split() -> dict[str, str]:
    """original_path -> split ("unused" = leave the photo out)."""
    with open(LEAF_SPLIT, newline="") as f:
        return {r["original_path"]: r["split"] for r in csv.DictReader(f)}


def load_excluded_crops() -> dict[str, list[tuple[int, ...]]]:
    boxes = defaultdict(list)
    with open(EXCLUDED_CROPS, newline="") as f:
        for r in csv.DictReader(f):
            boxes[r["original_path"]].append(tuple(int(v) for v in r["box"].split(",")))
    return boxes


def is_excluded(note: str, boxes: list[tuple[int, ...]]) -> bool:
    """Whether a crop's "box=x1,y1,x2,y2" note matches an excluded box (within 3 px)."""
    box = [int(v) for v in note.split("box=")[1].split(" ")[0].split(",")]
    return any(max(abs(a - b) for a, b in zip(box, other)) <= 3 for other in boxes)


def replace_bd_backgrounds(dataset_root: Path) -> None:
    """Runs patch_bd_backgrounds.py on `dataset_root`, then drops the images it couldn't segment."""
    spec = importlib.util.spec_from_file_location(
        "patch_bd_backgrounds", PROJECT_ROOT / "datasets/cropguardian_v3/scripts/patch_bd_backgrounds.py")
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    patch.DATASET_ROOT, patch.MANIFEST_PATH = dataset_root, dataset_root / "manifest.csv"
    patch.main()
    with open(patch.MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if "bg_segmentation_failed" not in r["preprocessing"]]
    for r in rows:
        if "bg_segmentation_failed" in r["preprocessing"]:
            (PROJECT_ROOT / r["new_path"]).unlink()
    with open(patch.MANIFEST_PATH, "w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        csv_writer.writeheader()
        csv_writer.writerows(kept)
    print(f"Dropped {len(rows) - len(kept)} images whose background couldn't be segmented")


def split_bangladesh(photos_by_class: dict[str, list[Path]]) -> dict[Path, str]:
    rng = random.Random(SEED)
    assignment = {}
    for cls in sorted(photos_by_class):
        photos = sorted(photos_by_class[cls])
        rng.shuffle(photos)
        n_train = round(len(photos) * BD_SPLIT_RATIOS["train"])
        n_val = round(len(photos) * BD_SPLIT_RATIOS["val"])
        for i, photo in enumerate(photos):
            assignment[photo] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return assignment


# ---------------------------------------------------------------- Bangladesh crops

def resize_short_side(image: Image.Image, short_side: int) -> Image.Image:
    w, h = image.size
    scale = short_side / min(w, h)
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def detect_leaf_boxes(model: YOLO, image: Image.Image) -> list[tuple[tuple[int, int, int, int], float]]:
    result = model.predict(image, conf=DETECTOR_CONFIDENCE, verbose=False, device="cpu")[0]
    width, height = image.size
    boxes = []
    for box in result.boxes:
        xmin, ymin, xmax, ymax = box.xyxy[0].tolist()
        # Clip like LeafDetector.detect -- PIL pads out-of-bounds crops with black.
        xyxy = (max(0, int(xmin)), max(0, int(ymin)), min(width, int(xmax)), min(height, int(ymax)))
        boxes.append((xyxy, float(box.conf[0])))
    return boxes


def crop_bangladesh_photo(model: YOLO, photo: Path) -> tuple[list[tuple[Image.Image, str]], str]:
    """Returns ([(crop, preprocessing note)], status) where status is
    'detected', 'fallback_no_detection' or 'fallback_too_small'."""
    with Image.open(photo) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    boxes = detect_leaf_boxes(model, image)
    usable = [
        (xyxy, conf) for xyxy, conf in boxes
        if min(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]) >= BD_MIN_CROP_SIDE
    ]
    usable.sort(key=lambda b: (b[0][2] - b[0][0]) * (b[0][3] - b[0][1]), reverse=True)
    if usable:
        crops = []
        for xyxy, conf in usable[:BD_MAX_CROPS]:
            note = "yolo_crop box={},{},{},{} conf={:.3f}".format(*xyxy, conf)
            crops.append((resize_short_side(image.crop(xyxy), BD_OUTPUT_SHORT_SIDE), note))
        return crops, "detected"
    w, h = image.size
    side = min(w, h)
    xyxy = ((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side)
    status = "fallback_too_small" if boxes else "fallback_no_detection"
    note = "centre_crop ({}) box={},{},{},{}".format(status, *xyxy)
    return [(resize_short_side(image.crop(xyxy), BD_OUTPUT_SHORT_SIDE), note)], status


# ---------------------------------------------------------------- augmentation

PLAIN_BACKGROUND_COLOURS = [
    (92, 64, 42), (120, 92, 62), (70, 52, 38),      # soil browns
    (54, 82, 40), (36, 60, 30),                     # dark foliage greens
    (128, 128, 128), (190, 186, 178), (235, 232, 225),  # greys / off-white
    (25, 25, 25),
]


class Augmenter:
    def __init__(self, background_sources: list[Path], seed: int):
        self.rng = np.random.default_rng(seed)
        self.background_sources = background_sources
        cv2.setRNGSeed(seed)

    def segment_leaf(self, arr: np.ndarray) -> np.ndarray | None:
        """GrabCut on a <=256 px copy; returns a float alpha mask in [0,1] or None."""
        h, w = arr.shape[:2]
        scale = min(1.0, 256 / max(h, w))
        small = cv2.resize(arr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        mx, my = max(2, round(sw * 0.04)), max(2, round(sh * 0.04))
        mask = np.zeros((sh, sw), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, (mx, my, sw - 2 * mx, sh - 2 * my),
                        bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
        except cv2.error:
            return None
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        if n <= 1:
            return None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(labels == largest, 255, 0).astype(np.uint8)
        fraction = fg.mean() / 255
        if not 0.08 <= fraction <= 0.97:
            return None
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(fg, (0, 0), sigmaX=max(1.0, min(h, w) / 150)).astype(np.float32) / 255

    def background(self, h: int, w: int) -> tuple[np.ndarray, str]:
        if self.rng.random() < 0.7:
            path = self.background_sources[self.rng.integers(len(self.background_sources))]
            with Image.open(path) as im:
                src = np.asarray(im.convert("RGB"))
            sh, sw = src.shape[:2]
            frac = self.rng.uniform(0.4, 0.75)
            ch, cw = max(8, int(sh * frac)), max(8, int(sw * frac))
            y, x = self.rng.integers(0, sh - ch + 1), self.rng.integers(0, sw - cw + 1)
            bg = cv2.resize(src[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
            if self.rng.random() < 0.5:
                bg = bg[:, ::-1]
            # Defocus so lesions in the borrowed region read as background, not disease texture.
            return cv2.GaussianBlur(np.ascontiguousarray(bg), (0, 0), sigmaX=self.rng.uniform(2.0, 5.0)), "bg_tomato_village"
        colour = np.array(PLAIN_BACKGROUND_COLOURS[self.rng.integers(len(PLAIN_BACKGROUND_COLOURS))], np.float32)
        gradient = np.linspace(self.rng.uniform(0.8, 1.0), self.rng.uniform(1.0, 1.2), h, dtype=np.float32)[:, None, None]
        noise = self.rng.normal(0, 6, (h, w, 3)).astype(np.float32)
        return np.clip(colour * gradient + noise, 0, 255).astype(np.uint8), "bg_plain"

    def paste(self, arr: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, str]:
        h, w = arr.shape[:2]
        bg, kind = self.background(h, w)
        scale = self.rng.uniform(0.75, 1.0)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        leaf = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        a = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., None]
        y, x = self.rng.integers(0, h - nh + 1), self.rng.integers(0, w - nw + 1)
        out = bg.astype(np.float32)
        region = out[y:y + nh, x:x + nw]
        out[y:y + nh, x:x + nw] = a * leaf + (1 - a) * region
        return out.clip(0, 255).astype(np.uint8), kind

    def photometric(self, arr: np.ndarray) -> np.ndarray:
        x = arr.astype(np.float32)
        x *= self.rng.uniform(0.7, 1.3)                                   # brightness
        mean = x.mean()
        x = (x - mean) * self.rng.uniform(0.75, 1.25) + mean              # contrast
        t = self.rng.uniform(-1, 1)                                       # colour temperature
        x[..., 0] *= 1 + 0.12 * t
        x[..., 2] *= 1 - 0.12 * t
        return x.clip(0, 255).astype(np.uint8)

    def shadow(self, arr: np.ndarray) -> np.ndarray:
        h, w = arr.shape[:2]
        mask = np.zeros((h, w), np.float32)
        centre = (int(self.rng.integers(0, w)), int(self.rng.integers(0, h)))
        axes = (int(w * self.rng.uniform(0.25, 0.7)), int(h * self.rng.uniform(0.15, 0.5)))
        cv2.ellipse(mask, centre, axes, float(self.rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=min(h, w) * 0.12)
        strength = self.rng.uniform(0.3, 0.55)
        return (arr.astype(np.float32) * (1 - strength * mask[..., None])).clip(0, 255).astype(np.uint8)

    def motion_blur(self, arr: np.ndarray) -> np.ndarray:
        size = int(self.rng.choice([3, 5, 7]))
        kernel = np.zeros((size, size), np.float32)
        kernel[size // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), float(self.rng.uniform(0, 180)), 1.0)
        kernel = cv2.warpAffine(kernel, rot, (size, size))
        kernel /= max(kernel.sum(), 1e-6)
        return cv2.filter2D(arr, -1, kernel)

    def augment(self, image: Image.Image) -> tuple[Image.Image, list[str], int]:
        """Returns (augmented image, augmentation types, JPEG quality to save with)."""
        arr = np.asarray(image.convert("RGB"))
        types = []
        if self.rng.random() < 0.8:
            alpha = self.segment_leaf(arr)
            if alpha is None:
                types.append("segment_failed")
            else:
                arr, kind = self.paste(arr, alpha)
                types.append(kind)
        arr = self.photometric(arr)
        types += ["brightness", "contrast", "color_temp"]
        if self.rng.random() < 0.5:
            arr = self.shadow(arr)
            types.append("shadow")
        if self.rng.random() < 0.4:
            arr = self.motion_blur(arr)
            types.append("motion_blur")
        out = Image.fromarray(arr)
        quality = JPEG_QUALITY
        if self.rng.random() < 0.35:
            side = min(out.size)
            left, top = (out.width - side) // 2, (out.height - side) // 2
            out = out.crop((left, top, left + side, top + side)).resize((256, 256), Image.LANCZOS)
            quality = int(self.rng.integers(60, 86))
            types.append(f"downscale256_jpeg{quality}")
        return out, types, quality


# ---------------------------------------------------------------- build

class Writer:
    def __init__(self):
        self.counters = Counter()
        self.rows = []

    def new_path(self, split: str, cls: str, prefix: str) -> Path:
        self.counters[prefix] += 1
        path = OUTPUT_ROOT / split / cls / f"{prefix}_{self.counters[prefix]:06d}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def record(self, path: Path, cls: str, source: str, split: str, original: Path,
               augmented: bool = False, aug_types: str = "", preprocessing: str = "") -> None:
        self.rows.append({
            "new_path": rel(path), "class": cls, "source_dataset": source, "split": split,
            "original_path": rel(original), "augmented": "yes" if augmented else "no",
            "augmentation_types": aug_types, "preprocessing": preprocessing,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="delete an existing datasets/cropguardian_v3/ first")
    parser.add_argument("--leaf-split", action="store_true",
                        help="use configs/leaf_split.csv and write datasets/cropguardian_v3_leaf/")
    args = parser.parse_args()
    leaf_split, excluded = {}, {}
    if args.leaf_split:
        global OUTPUT_ROOT
        OUTPUT_ROOT = LEAF_OUTPUT_ROOT
        leaf_split, excluded = load_leaf_split(), load_excluded_crops()

    if OUTPUT_ROOT.exists():
        if not args.force or args.leaf_split:
            raise SystemExit(f"{OUTPUT_ROOT} already exists; "
                             + ("move it away first" if args.leaf_split else "pass --force to rebuild it"))
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)

    skipped: list[dict] = []
    failed: list[dict] = []
    writer = Writer()
    train_items: dict[str, list[Item]] = defaultdict(list)

    print("Collecting PlantVillage ...")
    pv_items = collect_plantvillage(skipped)
    print("Collecting Tomato-Village Variant-a ...")
    tv_items = collect_tomato_village(skipped)
    if leaf_split:
        for item in tv_items:
            item.split = leaf_split[rel(item.src_path)]
        tv_items = [item for item in tv_items if item.split != "unused"]
    for item in pv_items + tv_items:
        prefix = "pv" if item.source == "plantvillage" else "tv"
        item.new_path = writer.new_path(item.split, item.cls, prefix)
        shutil.copyfile(item.src_path, item.new_path)
        writer.record(item.new_path, item.cls, item.source, item.split, item.src_path)
        if item.split == "train":
            train_items[item.cls].append(item)

    print("Collecting Bangladesh ...")
    bd_photos = collect_bangladesh(skipped)
    bd_split = ({p: leaf_split[rel(p)] for photos in bd_photos.values() for p in photos}
                if leaf_split else split_bangladesh(bd_photos))
    model = YOLO(str(DETECTOR_WEIGHTS))
    bd_status = Counter()
    bd_status_by_class = defaultdict(Counter)
    bd_items: list[Item] = []
    total = sum(len(v) for v in bd_photos.values())
    done = 0
    for cls in sorted(bd_photos):
        for photo in bd_photos[cls]:
            done += 1
            if done % 200 == 0:
                print(f"  Bangladesh {done}/{total}")
            split = bd_split[photo]
            try:
                crops, status = crop_bangladesh_photo(model, photo)
            except Exception as exc:  # unreadable photo -- record and move on
                failed.append({"path": rel(photo), "reason": repr(exc)})
                continue
            bd_status[status] += 1
            bd_status_by_class[cls][status] += 1
            for crop, note in crops:
                if is_excluded(note, excluded.get(rel(photo), [])):
                    skipped.append({"path": rel(photo), "reason": f"excluded crop: {note}"})
                    continue
                item = Item("bangladesh", split, cls, photo, preprocessing=note)
                item.new_path = writer.new_path(split, cls, "bd")
                crop.save(item.new_path, "JPEG", quality=JPEG_QUALITY)
                writer.record(item.new_path, cls, item.source, split, photo, preprocessing=note)
                bd_items.append(item)
                if split == "train":
                    train_items[cls].append(item)

    print("Building test_field ...")
    for item in [it for it in tv_items + bd_items if it.split == "test"]:
        dest = OUTPUT_ROOT / "test_field" / item.cls / item.new_path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item.new_path, dest)
        writer.record(dest, item.cls, item.source, "test_field", item.src_path, preprocessing=item.preprocessing)

    print("Augmenting train split ...")
    background_sources = sorted(it.src_path for it in tv_items if it.split == "train")
    augmenter = Augmenter(background_sources, SEED)
    pick_rng = random.Random(SEED)
    aug_summary = {}
    for cls in CLASS_NAMES:
        originals = sorted(train_items[cls], key=lambda it: str(it.new_path))
        n = len(originals)
        n_baseline = round(n * BASELINE_AUG_FRACTION)
        n_aug = max(BOOSTED_CLASSES.get(cls, 0) - n, n_baseline)
        if n_aug <= n:
            sources = pick_rng.sample(originals, n_aug)
        else:  # boosted: cycle through every original as evenly as possible
            sources = []
            while len(sources) < n_aug:
                batch = originals[:]
                pick_rng.shuffle(batch)
                sources += batch[: n_aug - len(sources)]
        segment_failures = 0
        for src in sources:
            try:
                with Image.open(src.new_path) as im:
                    out, types, quality = augmenter.augment(im)
            except Exception as exc:
                failed.append({"path": rel(src.new_path), "reason": f"augmentation: {exc!r}"})
                continue
            segment_failures += "segment_failed" in types
            dest = writer.new_path("train", cls, "aug")
            out.save(dest, "JPEG", quality=quality)
            note = f"aug_of={rel(src.new_path)}"
            if src.preprocessing:
                note += f"; {src.preprocessing}"
            writer.record(dest, cls, src.source, "train", src.src_path, True, ";".join(types), note)
        aug_summary[cls] = {
            "train_originals": n, "augmented_added": len(sources),
            "train_total": n + len(sources),
            "augmented_fraction_of_train": round(len(sources) / (n + len(sources)), 3) if n else None,
            "augmented_per_original": round(len(sources) / n, 2) if n else None,
            "segment_failed": segment_failures,
        }
        print(f"  {cls}: {n} originals + {len(sources)} augmented")

    with open(OUTPUT_ROOT / "manifest.csv", "w", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        csv_writer.writeheader()
        csv_writer.writerows(writer.rows)

    counts = defaultdict(Counter)
    for row in writer.rows:
        counts[row["class"]][f"{row['split']}|{row['source_dataset']}|{row['augmented']}"] += 1
    report = {
        "seed": SEED,
        "counts": {cls: dict(sorted(counts[cls].items())) for cls in CLASS_NAMES},
        "bangladesh_photos": {
            "total_after_dedup": total,
            "status": dict(bd_status),
            "status_by_class": {c: dict(s) for c, s in sorted(bd_status_by_class.items())},
            "photos_per_split": dict(Counter(bd_split.values())),
        },
        "augmentation": aug_summary,
        "skipped": skipped,
        "failed": failed,
    }
    (OUTPUT_ROOT / "build_report.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote {len(writer.rows)} manifest rows; skipped {len(skipped)}, failed {len(failed)}")
    print(f"Bangladesh crop status: {dict(bd_status)}")
    if args.leaf_split:
        replace_bd_backgrounds(OUTPUT_ROOT)


if __name__ == "__main__":
    main()
