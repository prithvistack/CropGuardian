#!/usr/bin/env python3
"""Hybrid vs legacy severity (Sv) on real images, through the deployed pipeline.

For N images per spray class (action "spray" in configs/pathogen_params.json)
from test_field_tv and from the PlantVillage part of test/, plus a pool of
healthy images from both, runs exactly what /analyze runs:

    DiseasePipeline.run()  (YOLO crop -> deployed classifier -> Grad-CAM -> legacy Sv)
    -> pipeline/severity.analyze(leaf.crop, leaf.heatmap, legacy_sv=leaf.severity_score)

on leaves[0] (the highest-confidence YOLO box, the leaf the Disease Detection
page shows). Severity is computed for every image regardless of the
predicted class, so healthy images get a number too.

Read-only on models, datasets and configs. Writes only to the output folder:
    severity.csv        one row per image
    summary.txt         the printed summary
    sheets/<set>/<class>/<nnnn>_<stem>.png
                        crop | leaf mask | lesion mask | gate | overlay

Usage (from the project root):
    .venv/bin/python training/v3/compare_severity.py [--n 15] [--healthy 30] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from pipeline.cadri_engine import PATHOGEN_PARAMS  # noqa: E402
from pipeline.severity import analyze, contact_sheet  # noqa: E402

MANIFEST = PROJECT_ROOT / "datasets" / "cropguardian_v3" / "manifest.csv"
DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "severity_compare"
HEALTHY = "Tomato_healthy"
# set name -> (manifest split, source_dataset or None for any)
SETS = {"tv": ("test_field_tv", None), "pv": ("test", "plantvillage")}
CSV_FIELDS = [
    "index", "set", "path", "true_class", "pred_class", "pred_confidence", "n_leaves",
    "sv_hybrid", "sv_colour", "sv_gradcam", "sv_gradcam_legacy", "agreement", "low_agreement",
    "leaf_mask_source", "leaf_fraction", "reason", "sheet",
]


def load_rows() -> list[dict]:
    with open(MANIFEST, newline="") as f:
        return [r for r in csv.DictReader(f) if not r.get("removed")]


def set_pool(rows: list[dict], set_name: str) -> list[dict]:
    split, source = SETS[set_name]
    return [r for r in rows if r["split"] == split and (source is None or r["source_dataset"] == source)]


def select(rows: list[dict], n: int, n_healthy: int, seed: int) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    spray = sorted(name for name, p in PATHOGEN_PARAMS.items() if p["action"] == "spray")
    chosen = []
    for set_name in SETS:
        by_class = defaultdict(list)
        for r in set_pool(rows, set_name):
            by_class[r["class"]].append(r)
        for cls in spray:
            candidates = sorted(by_class.get(cls, []), key=lambda r: r["new_path"])
            if not candidates:
                continue
            if len(candidates) < n:
                print(f"note: {set_name}/{cls} has only {len(candidates)} images")
            chosen += [(set_name, r) for r in rng.sample(candidates, min(n, len(candidates)))]
    healthy = sorted(((s, r) for s in SETS for r in set_pool(rows, s) if r["class"] == HEALTHY),
                     key=lambda sr: sr[1]["new_path"])
    chosen += rng.sample(healthy, min(n_healthy, len(healthy)))
    return chosen


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fmt(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def summarise(records: list[dict]) -> list[str]:
    groups = defaultdict(list)
    for rec in records:
        key = ("healthy (all sets)", "") if rec["true_class"] == HEALTHY else (rec["set"], rec["true_class"])
        groups[key].append(rec)
    header = (f"{'set':<20} {'class':<28} {'n':>3} {'no_leaf':>7} {'pred_ok':>7} {'sv_hybrid':>9} "
              f"{'legacy':>7} {'colour':>7} {'gradcam':>7} {'agree':>6} {'fallbk':>6} {'lowagr':>6} {'error':>5}")
    lines = [header, "-" * len(header)]
    for (set_name, cls), recs in sorted(groups.items(), key=lambda kv: (kv[0][0].startswith("healthy"), kv[0])):
        done = [r for r in recs if r["leaf_mask_source"]]
        lines.append(
            f"{set_name:<20} {cls.removeprefix('Tomato_'):<28} {len(recs):>3} {len(recs) - len(done):>7} "
            f"{sum(r['pred_class'] == r['true_class'] for r in done):>7} "
            f"{fmt(mean(r['sv_hybrid'] for r in done)):>9} {fmt(mean(r['sv_gradcam_legacy'] for r in done)):>7} "
            f"{fmt(mean(r['sv_colour'] for r in done)):>7} {fmt(mean(r['sv_gradcam'] for r in done)):>7} "
            f"{fmt(mean(r['agreement'] for r in done)):>6} "
            f"{sum(r['leaf_mask_source'] == 'bbox_fallback' for r in done):>6} "
            f"{sum(bool(r['low_agreement']) for r in done):>6} "
            f"{sum(r['leaf_mask_source'] == 'error' for r in done):>5}"
        )
    lines.append("")
    lines.append("sv_* are means over images with a detected leaf; pred_ok = deployed classifier's top-1 == true class.")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=15, help="images per spray class per set (default 15)")
    parser.add_argument("--healthy", type=int, default=30, help="healthy images, pooled over both sets (default 30)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    chosen = select(load_rows(), args.n, args.healthy, args.seed)
    print(f"{len(chosen)} images selected; loading the deployed pipeline...")

    from src.cropguardian.inference.pipeline import DiseasePipeline  # heavy (YOLO + TFLite): import late

    pipe = DiseasePipeline()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    start = time.time()
    for i, (set_name, row) in enumerate(chosen):
        path = PROJECT_ROOT / row["new_path"]
        with Image.open(path) as im:
            image = im.convert("RGB")  # same as /analyze
        leaves = pipe.run(image)
        rec = {"index": i, "set": set_name, "path": row["new_path"], "true_class": row["class"],
               "n_leaves": len(leaves)}
        if not leaves:
            rec |= {k: None for k in CSV_FIELDS if k not in rec}
            rec["reason"] = "no leaf detected"
            records.append(rec)
            continue
        leaf = leaves[0]
        a = analyze(leaf.crop, leaf.heatmap, legacy_sv=leaf.severity_score)
        sheet_path = args.out / "sheets" / set_name / row["class"] / f"{i:04d}_{path.stem}.png"
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        title = (f"{set_name}  true={row['class']}  pred={leaf.class_name} ({leaf.class_confidence:.2f})  "
                 f"{path.name}")
        Image.fromarray(contact_sheet(a, title=title)).save(sheet_path)
        rec |= {"pred_class": leaf.class_name, "pred_confidence": round(leaf.class_confidence, 4),
                "sheet": str(sheet_path.relative_to(args.out))}
        rec |= {k: a.result[k] for k in ("sv_hybrid", "sv_colour", "sv_gradcam", "sv_gradcam_legacy", "agreement",
                                         "low_agreement", "leaf_mask_source", "leaf_fraction", "reason")}
        records.append(rec)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(chosen)}  ({time.time() - start:.0f}s)")

    with open(args.out / "severity.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in rec.items()})

    lines = summarise(records)
    lines.append(f"runtime {time.time() - start:.0f}s; outputs in {args.out}")
    (args.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
