#!/usr/bin/env python3
"""Decides which physical leaf each field photo shows, and gives whole leaves to
train / val / test. Writes configs/leaf_split.csv (read by
tools/build_cropguardian_v3.py --leaf-split). Reads photos only; no training.

Why: datasets/cropguardian_v3 was split per photo, so the same leaf is often in
both train and test, which inflates every field score.

  Bangladesh      About 32 leaves photographed ~85 times each, front and back, in one
                  numbered series. BD_LEAVES lists the shot ranges per leaf; they were
                  found by SIFT matching and checked by eye. Late Blight and Leaf Mold
                  are ONE leaf each, Cercospora two. Healthy has one or two that
                  can't be told apart reliably, so it counts as one.
  Tomato-Village  Photos taken <= SAME_LEAF_SECONDS apart, or within an hour of each
                  other with >= MIN_INLIERS geometrically consistent SIFT matches, count
                  as one leaf (leaves do return up to ~25 min later). Early/Late Blight and
                  Nutrient Deficiency ship with 7 augmented copies of every photo
                  (_1 .. _7): used for training only.
  PlantVillage    Not listed: it keeps its existing split, because the starting model
                  was trained on it. That split isn't leaf-checked.

Bangladesh val/test: classes with 3+ leaves give one leaf to each; one-leaf classes are
train only. Insect Damage and Cercospora exist in no other source, so they give one leaf to
test and none to val: every other leaf is needed for training.

Usage:
    .venv/bin/python tools/make_leaf_split.py
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OLD_MANIFEST = PROJECT_ROOT / "datasets" / "cropguardian_v3" / "manifest.csv"
OUTPUT = PROJECT_ROOT / "configs" / "leaf_split.csv"
COLUMNS = ["original_path", "source_dataset", "class", "leaf", "split"]
SEED = 42

SAME_LEAF_SECONDS = 20
MATCH_WINDOW_SECONDS = 3600
MIN_INLIERS = 20
TV_HELD_OUT = {"test": 0.20, "val": 0.15}  # share of each class's un-augmented photos

BD_LEAVES = {  # class -> one list of (first shot, last shot) ranges per physical leaf
    "Tomato_Bacterial_spot": [[(3612, 3664)], [(3665, 3719)], [(3720, 3770)], [(4496, 4564)], [(5646, 5793)]],
    "Tomato_Cercospora_Leaf_Mold": [[(2707, 2781)], [(4328, 4410)]],
    "Tomato_Early_blight": [[(2614, 2706)], [(4239, 4287)], [(5795, 5856)]],
    "Tomato_Insect_Damage": [[(5195, 5315)], [(5320, 5399)], [(5400, 5534)]],
    "Tomato_Late_blight": [[(4131, 4180), (5535, 5645)]],
    "Tomato_Leaf_Miner": [[(3359, 3408)], [(3409, 3458)], [(3562, 3611)], [(4081, 4130)], [(4411, 4495)],
                          [(4566, 4665)], [(4769, 4902)]],
    "Tomato_Leaf_Mold": [[(4181, 4238), (4288, 4295)]],
    "Tomato_Spider_mites_Two_spotted_spider_mite": [[(3771, 3831)], [(3832, 3882)], [(3883, 3976)], [(3977, 4078)]],
    "Tomato__Tomato_YellowLeaf__Curl_Virus": [[(4666, 4768)], [(4903, 5061)], [(5062, 5194)]],
    "Tomato_healthy": [[(3459, 3561)]],
}

BD_ONLY = {"Tomato_Insect_Damage", "Tomato_Cercospora_Leaf_Mold"}

TV_NAME = re.compile(r"(20\d{6})_?(\d{6})(_\d+)?$")
BD_NAME = re.compile(r"IMG_(\d+)")


def bd_leaf(cls: str, original_path: str) -> int:
    shot = int(BD_NAME.match(Path(original_path).name)[1])
    found = [i for i, ranges in enumerate(BD_LEAVES[cls]) if any(a <= shot <= b for a, b in ranges)]
    if len(found) != 1:
        raise SystemExit(f"{original_path}: shot {shot} isn't in exactly one BD_LEAVES range")
    return found[0]


def tv_time(original_path: str) -> tuple[float, bool]:
    """(capture time, is one of the dataset's augmented copies)."""
    match = TV_NAME.search(Path(original_path).stem)
    return datetime.strptime(match[1] + match[2], "%Y%m%d%H%M%S").timestamp(), match[3] is not None


def sift(path: str) -> tuple[np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    image = cv2.imdecode(np.fromfile(PROJECT_ROOT / path, np.uint8), cv2.IMREAD_GRAYSCALE)
    scale = 640 / max(image.shape)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points, descriptors = cv2.SIFT_create(800).detectAndCompute(image, None)
    if descriptors is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([p.pt for p in points]), descriptors


def inliers(a, b) -> int:
    if len(a[1]) < 8 or len(b[1]) < 8:
        return 0
    good = [m for m, n in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if m.distance < 0.75 * n.distance]
    if len(good) < 4:
        return 0
    _, mask = cv2.estimateAffinePartial2D(a[0][[m.queryIdx for m in good]], b[0][[m.trainIdx for m in good]],
                                          method=cv2.RANSAC, ransacReprojThreshold=8)
    return 0 if mask is None else int(mask.sum())


_features: list = []


def _match(pair: tuple[int, int]) -> int:
    return inliers(_features[pair[0]], _features[pair[1]])


def connected(n: int, links) -> list[int]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        parent[find(a)] = find(b)
    return [find(i) for i in range(n)]


def group_tv(photos: list[tuple[str, str]], workers: int) -> list[int]:
    """photos: un-augmented (class, path). Returns a leaf id per photo."""
    global _features
    times = [tv_time(path)[0] for _, path in photos]
    links, candidates = [], []
    by_class = defaultdict(list)
    for i, (cls, _) in enumerate(photos):
        by_class[cls].append(i)
    for members in by_class.values():
        members.sort(key=times.__getitem__)
        for k, a in enumerate(members):
            for b in members[k + 1:]:
                gap = times[b] - times[a]
                if gap <= SAME_LEAF_SECONDS:
                    links.append((a, b))
                elif gap <= MATCH_WINDOW_SECONDS:
                    candidates.append((a, b))
                else:
                    break
    context = get_context("fork")
    with context.Pool(workers) as pool:
        _features = pool.map(sift, [path for _, path in photos], chunksize=16)
    print(f"Matching {len(candidates)} Tomato-Village pairs ...", flush=True)
    with context.Pool(workers) as pool:  # forked after _features is filled
        counts = pool.map(_match, candidates, chunksize=256)
    links += [pair for pair, count in zip(candidates, counts) if count >= MIN_INLIERS]
    return connected(len(photos), links)


def assign_tv(leaves: dict[int, int], rng: random.Random) -> dict[int, str]:
    """leaf -> photo count for one class. Fills test, then val, with whole leaves; the largest
    leaves stay in train so a held-out set isn't a few leaves seen many times."""
    total, order = sum(leaves.values()), sorted(leaves)
    rng.shuffle(order)
    split, limit = dict.fromkeys(leaves, "train"), max(3, 0.03 * total)
    small = [leaf for leaf in order if leaves[leaf] <= limit]
    for name, share in TV_HELD_OUT.items():
        filled = 0
        while small and filled < share * total:
            leaf = small.pop()
            split[leaf] = name
            filled += leaves[leaf]
    return split


def assign_bd(n_leaves: int, rng: random.Random) -> list[str]:
    held_out = ["test", "val"] if n_leaves >= 3 else ["test"] if n_leaves == 2 else []
    splits = held_out + ["train"] * (n_leaves - len(held_out))
    rng.shuffle(splits)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if OUTPUT.exists():
        raise SystemExit(f"{OUTPUT} already exists; a new split would invalidate models trained on it. "
                         "Move it away first if you really want another one.")

    with open(OLD_MANIFEST, newline="") as f:
        photos = sorted({(r["source_dataset"], r["class"], r["original_path"]) for r in csv.DictReader(f)
                         if r["source_dataset"] != "plantvillage"})
    rng, rows = random.Random(SEED), []

    originals = [(cls, path) for source, cls, path in photos if source == "tomato_village" and not tv_time(path)[1]]
    leaf_of = {(cls, tv_time(path)[0]): leaf for (cls, path), leaf in zip(originals, group_tv(originals, args.workers))}
    for cls in sorted({cls for cls, _ in originals}):
        counts = defaultdict(int)
        for (c, _), leaf in leaf_of.items():
            counts[leaf] += c == cls
        counts = {leaf: n for leaf, n in counts.items() if n}
        split = assign_tv(counts, rng)
        number = {leaf: i for i, leaf in enumerate(sorted(counts))}
        for source, c, path in photos:
            if source != "tomato_village" or c != cls:
                continue
            time, is_copy = tv_time(path)
            leaf = leaf_of[cls, time]
            where = split[leaf]
            rows.append((path, source, cls, f"tv_{cls}_{number[leaf]:03d}",
                         "unused" if is_copy and where != "train" else where))

    for cls, leaves in BD_LEAVES.items():
        split = assign_bd(len(leaves), rng)
        if cls in BD_ONLY:
            split = ["train" if s == "val" else s for s in split]
        for source, c, path in photos:
            if source == "bangladesh" and c == cls:
                leaf = bd_leaf(cls, path)
                rows.append((path, source, cls, f"bd_{cls}_{leaf}", split[leaf]))

    with open(OUTPUT, "w", newline="") as f:
        csv.writer(f).writerows([COLUMNS, *sorted(rows)])
    summary = defaultdict(lambda: [0, set()])
    for _, source, cls, leaf, where in rows:
        summary[source, cls, where][0] += 1
        summary[source, cls, where][1].add(leaf)
    print(f"{'':<14} {'class':<45}" + "".join(f"{s:>18}" for s in ("train", "val", "test")) + "   (photos / leaves)")
    for source, cls in sorted({k[:2] for k in summary}):
        cells = (summary[source, cls, s] for s in ("train", "val", "test"))
        print(f"{source:<14} {cls:<45}" + "".join(f"{f'{n} / {len(leaves)}':>18}" for n, leaves in cells))
    print(f"Wrote {OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
