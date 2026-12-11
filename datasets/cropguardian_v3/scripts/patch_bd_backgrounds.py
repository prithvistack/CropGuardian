#!/usr/bin/env python3
"""One-off patch of datasets/cropguardian_v3/ (run once, after
tools/build_cropguardian_v3.py; not idempotent).

1. Every Bangladesh image in train/ has its light-blue backdrop replaced
   with a random background -- Tomato-Village field crops (TV *train*
   images only), PlantVillage-like plain grey, or procedural soil /
   foliage texture -- except ~10% per class that stay on the blue backdrop.
     * Originals: the backdrop is segmented by colour (Lab distance to the
       backdrop blue, plus bright glare) and replaced in place.
     * Augmented copies: re-segmenting them is unreliable (colour-temperature
       shifts, earlier GrabCut pastes), so each is regenerated from its
       source crop's *pre-patch* pixels: new background, then the same
       optional steps the manifest recorded (shadow, motion blur,
       downscale+JPEG quality); brightness/contrast/colour temp re-drawn.
     * Images whose segmentation fails are left untouched and flagged.
   val/, test/ and the field test sets are not touched.
2. test_field/ is split into test_field_tv/ and test_field_bd/ (files
   moved, names unchanged) and the combined folder removed.
3. manifest.csv gets a background_replaced column (yes / no for Bangladesh
   train rows, n/a elsewhere) and the new split names; build_report.json
   gets a "patch_bd_backgrounds" section.

Usage (from the project root):
    .venv/bin/python datasets/cropguardian_v3/scripts/patch_bd_backgrounds.py
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DATASET_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DATASET_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
from build_cropguardian_v3 import Augmenter  # noqa: E402  (read-only reuse of shadow/blur/photometric)

SEED = 42
KEEP_BLUE_FRACTION = 0.10
JPEG_QUALITY = 95
BACKDROP_AB = (0.0, -16.0)     # Lab (a, b) of the backdrop, measured on the BD crops
BACKDROP_AB_RADIUS = 16.0
BACKGROUND_KINDS = [("tv_field", 0.40), ("grey", 0.30), ("soil", 0.15), ("foliage", 0.15)]
SOIL_COLOURS = [(96, 70, 48), (120, 92, 64), (78, 58, 42), (140, 112, 82)]
FOLIAGE_COLOURS = [(46, 78, 34), (64, 98, 44), (34, 60, 28), (88, 112, 52)]
MANIFEST_PATH = DATASET_ROOT / "manifest.csv"


def segment_backdrop(rgb: np.ndarray) -> np.ndarray | None:
    """Returns a float32 leaf alpha in [0,1] (1 = leaf), or None if segmentation looks wrong."""
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    blue = (np.hypot(a - BACKDROP_AB[0], b - BACKDROP_AB[1]) < BACKDROP_AB_RADIUS) & (lum > 70)
    glare = (lum > 200) & (np.hypot(a, b) < 10)
    candidate = (blue | glare).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
    backdrop = np.zeros((h, w), bool)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        component = labels == i
        touches_border = x == 0 or y == 0 or x + cw == w or y + ch == h
        # Interior regions only count as backdrop if they're large and genuinely
        # blue (insect holes), so whitish leaf-miner trails / pale lesions stay leaf.
        if touches_border or (area > 0.002 * h * w and b[component].mean() < -8):
            backdrop |= component

    leaf = (~backdrop).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(leaf)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.005 * h * w:
            leaf[labels == i] = 0
    fraction = leaf.mean()
    if not 0.05 <= fraction <= 0.97 or backdrop.mean() < 0.02:
        return None
    leaf = cv2.erode(leaf, np.ones((3, 3), np.uint8))  # trim the blue fringe
    return cv2.GaussianBlur(leaf.astype(np.float32), (0, 0), sigmaX=1.0)


class BackgroundMaker:
    def __init__(self, tv_sources: list[Path], rng: np.random.Generator):
        self.tv_sources = tv_sources
        self.rng = rng

    def make(self, h: int, w: int) -> tuple[np.ndarray, str]:
        kinds, weights = zip(*BACKGROUND_KINDS)
        kind = kinds[self.rng.choice(len(kinds), p=weights)]
        return getattr(self, kind)(h, w), kind

    def tv_field(self, h, w):
        # Some TV frames contain sky / pale-blue sheeting; don't reintroduce the backdrop cue.
        for _ in range(10):
            bg = self._tv_crop(h, w)
            mean_lab = cv2.cvtColor(bg.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0) - (0, 128, 128)
            if np.hypot(mean_lab[1] - BACKDROP_AB[0], mean_lab[2] - BACKDROP_AB[1]) >= BACKDROP_AB_RADIUS:
                return bg
        return self.grey(h, w)

    def _tv_crop(self, h, w):
        with Image.open(self.tv_sources[self.rng.integers(len(self.tv_sources))]) as im:
            src = np.asarray(im.convert("RGB"))
        sh, sw = src.shape[:2]
        frac = self.rng.uniform(0.4, 0.75)
        ch, cw = max(8, int(sh * frac)), max(8, int(sw * frac))
        y, x = self.rng.integers(0, sh - ch + 1), self.rng.integers(0, sw - cw + 1)
        bg = cv2.resize(src[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        if self.rng.random() < 0.5:
            bg = np.ascontiguousarray(bg[:, ::-1])
        return cv2.GaussianBlur(bg, (0, 0), sigmaX=self.rng.uniform(1.5, 4.0))

    def grey(self, h, w):
        level = self.rng.uniform(130, 200)
        tint = self.rng.uniform(-5, 5, 3)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot((xx - w / 2) / w, (yy - h / 2) / h)
        vignette = 1 - self.rng.uniform(0.05, 0.2) * r
        base = (level + tint)[None, None, :] * vignette[..., None]
        return np.clip(base + self.rng.normal(0, 2.5, (h, w, 3)), 0, 255).astype(np.uint8)

    def _noise(self, h, w, scales, amps):
        total = np.zeros((h, w), np.float32)
        for scale, amp in zip(scales, amps):
            small = self.rng.normal(0, 1, (max(2, h // scale), max(2, w // scale))).astype(np.float32)
            total += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        return total

    def soil(self, h, w):
        colour = np.array(SOIL_COLOURS[self.rng.integers(len(SOIL_COLOURS))], np.float32)
        tex = self._noise(h, w, (48, 12, 3, 1), (0.12, 0.10, 0.08, 0.05))
        out = colour[None, None, :] * (1 + tex[..., None])
        for _ in range(int(self.rng.integers(10, 40))):  # pebbles / clods
            c = (int(self.rng.integers(0, w)), int(self.rng.integers(0, h)))
            cv2.circle(out, c, int(self.rng.integers(2, 7)), (colour * self.rng.uniform(0.6, 1.4)).tolist(), -1)
        return cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (0, 0), sigmaX=0.8)

    def foliage(self, h, w):
        colour = np.array(FOLIAGE_COLOURS[self.rng.integers(len(FOLIAGE_COLOURS))], np.float32)
        tex = self._noise(h, w, (64, 24, 8), (0.30, 0.20, 0.08))
        out = colour[None, None, :] * (1 + tex[..., None])
        for _ in range(int(self.rng.integers(6, 16))):   # out-of-focus leaf blobs
            c = (int(self.rng.integers(0, w)), int(self.rng.integers(0, h)))
            axes = (int(self.rng.integers(w // 10, w // 3)), int(self.rng.integers(h // 14, h // 5)))
            shade = FOLIAGE_COLOURS[self.rng.integers(len(FOLIAGE_COLOURS))]
            cv2.ellipse(out, c, axes, float(self.rng.uniform(0, 180)), 0, 360,
                        (np.array(shade) * self.rng.uniform(0.7, 1.3)).tolist(), -1)
        return cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (0, 0), sigmaX=self.rng.uniform(3, 7))


def composite(leaf_rgb, alpha, bg, scale, rng):
    h, w = bg.shape[:2]
    nh, nw = max(1, round(leaf_rgb.shape[0] * scale)), max(1, round(leaf_rgb.shape[1] * scale))
    leaf = cv2.resize(leaf_rgb, (nw, nh), interpolation=cv2.INTER_AREA) if scale != 1 else leaf_rgb
    a = (cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR) if scale != 1 else alpha)[..., None]
    y, x = rng.integers(0, h - nh + 1), rng.integers(0, w - nw + 1)
    out = bg.astype(np.float32)
    out[y:y + nh, x:x + nw] = a * leaf + (1 - a) * out[y:y + nh, x:x + nw]
    return out.clip(0, 255).astype(np.uint8)


def main() -> None:
    if not (DATASET_ROOT / "test_field").is_dir():
        raise SystemExit("test_field/ not found -- this patch has already been applied")

    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    columns = list(rows[0].keys()) + ["background_replaced"]
    by_path = {r["new_path"]: r for r in rows}
    for r in rows:
        r["background_replaced"] = "n/a"

    bd_train = [r for r in rows if r["source_dataset"] == "bangladesh" and r["split"] == "train"]
    tv_sources = sorted(PROJECT_ROOT / r["new_path"] for r in rows
                        if r["source_dataset"] == "tomato_village" and r["split"] == "train" and r["augmented"] == "no")

    # Keep ~10% per class on the blue backdrop, chosen only among images that
    # are still on it (originals, and augmented copies that never got a new background).
    pick = random.Random(SEED)
    keep_blue = set()
    by_class = defaultdict(list)
    for r in bd_train:
        by_class[r["class"]].append(r)
    for cls in sorted(by_class):
        pool = [r["new_path"] for r in by_class[cls]
                if r["augmented"] == "no" or not any(t.startswith("bg_") for t in r["augmentation_types"].split(";"))]
        keep_blue.update(pick.sample(sorted(pool), round(len(by_class[cls]) * KEEP_BLUE_FRACTION)))

    rng = np.random.default_rng(SEED)
    backgrounds = BackgroundMaker(tv_sources, rng)
    augmenter = Augmenter(tv_sources, SEED + 1)

    # Segment every original from its pre-patch pixels first (augmented copies need them).
    originals = {}
    for r in bd_train:
        if r["augmented"] == "no":
            rgb = np.asarray(Image.open(PROJECT_ROOT / r["new_path"]).convert("RGB"))
            originals[r["new_path"]] = (rgb, segment_backdrop(rgb))

    stats = Counter()
    kinds = Counter()
    failures = []
    outputs = {}
    for r in sorted(bd_train, key=lambda r: r["new_path"]):
        path = r["new_path"]
        if path in keep_blue:
            r["background_replaced"] = "no"
            r["preprocessing"] += "; kept_blue_backdrop"
            stats["kept_blue"] += 1
            continue
        source = path if r["augmented"] == "no" else r["preprocessing"].split(";")[0].removeprefix("aug_of=")
        rgb, alpha = originals[source]
        if alpha is None:
            r["background_replaced"] = "no"
            r["preprocessing"] += "; bg_segmentation_failed (left unchanged)"
            stats["segmentation_failed"] += 1
            failures.append({"new_path": path, "segmented_source": source, "class": r["class"]})
            continue
        bg, kind = backgrounds.make(*rgb.shape[:2])
        kinds[kind] += 1
        quality = JPEG_QUALITY
        if r["augmented"] == "no":
            out = Image.fromarray(composite(rgb, alpha, bg, 1.0, rng))
        else:
            old = r["augmentation_types"].split(";")
            arr = composite(rgb, alpha, bg, rng.uniform(0.75, 1.0), rng)
            arr = augmenter.photometric(arr)
            types = [f"bg_{kind}", "brightness", "contrast", "color_temp"]
            if "shadow" in old:
                arr = augmenter.shadow(arr)
                types.append("shadow")
            if "motion_blur" in old:
                arr = augmenter.motion_blur(arr)
                types.append("motion_blur")
            out = Image.fromarray(arr)
            downscale = [t for t in old if t.startswith("downscale256_jpeg")]
            if downscale:
                side = min(out.size)
                left, top = (out.width - side) // 2, (out.height - side) // 2
                out = out.crop((left, top, left + side, top + side)).resize((256, 256), Image.LANCZOS)
                quality = int(downscale[0].removeprefix("downscale256_jpeg"))
                types.append(downscale[0])
            r["augmentation_types"] = ";".join(types)
        outputs[path] = (out, quality)
        r["background_replaced"] = "yes"
        r["preprocessing"] += f"; bg_replaced={kind}"
        stats["replaced_original" if r["augmented"] == "no" else "replaced_augmented"] += 1

    for path, (out, quality) in outputs.items():
        out.save(PROJECT_ROOT / path, "JPEG", quality=quality)

    # Split test_field/ by source.
    field_counts = defaultdict(Counter)
    for r in rows:
        if r["split"] != "test_field":
            continue
        new_split = {"tomato_village": "test_field_tv", "bangladesh": "test_field_bd"}[r["source_dataset"]]
        old = PROJECT_ROOT / r["new_path"]
        dest = DATASET_ROOT / new_split / r["class"] / old.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(old, dest)
        r["split"], r["new_path"] = new_split, str(dest.relative_to(PROJECT_ROOT))
        field_counts[new_split][r["class"]] += 1
    leftovers = [p for p in (DATASET_ROOT / "test_field").rglob("*") if p.is_file()]
    if leftovers:
        raise SystemExit(f"test_field/ still has unmanifested files: {leftovers[:5]}")
    shutil.rmtree(DATASET_ROOT / "test_field")

    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    report_path = DATASET_ROOT / "build_report.json"
    report = json.loads(report_path.read_text())
    report["patch_bd_backgrounds"] = {
        "seed": SEED,
        "bd_train_images": len(bd_train),
        "status": dict(stats),
        "background_kinds": dict(kinds),
        "segmentation_failures": failures,
        "field_test_counts": {s: dict(sorted(c.items())) for s, c in field_counts.items()},
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["patch_bd_backgrounds"], indent=2))


if __name__ == "__main__":
    main()
