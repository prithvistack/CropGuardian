#!/usr/bin/env python3
"""Evaluates a v3-family (15-class) model and writes a markdown report with
confusion-matrix PNGs and metrics.json.

Evaluation sets (from datasets/cropguardian_v3/manifest.csv, removed rows excluded):
  test (all sources), test by source (PlantVillage / Tomato-Village / Bangladesh),
  test_field_tv, test_field_bd.
For each: accuracy, macro F1 (over the classes present in that set),
per-class precision/recall/F1, confusion matrix, top confusions, and the
specific pairs we're worried about.

Forgetting check: the old 10-class model (artifacts/cropguardian_v2s_best.keras)
vs the evaluated model on the PlantVillage test images of the original 10
classes; any prediction of a new class (indices 10-14) counts as an error.

--compare adds a second 15-class model (default: the v3 model) evaluated on
the same sets and shown side by side, including its own forgetting check.

Outputs (by default derived from the model's folder name):
  v3/model_v3.keras         -> artifacts/v3_training_report.md, artifacts/v3_eval/
  v3_ext/model_v3_ext.keras -> artifacts/v3_ext_training_report.md, artifacts/v3_ext_eval/

Usage:
    .venv/bin/python training/v3/evaluate_v3.py
    .venv/bin/python training/v3/evaluate_v3.py --model models/efficientnetv2_classifier/v3_ext/model_v3_ext.keras
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets KERAS_BACKEND before keras is imported)
from common import CLASS_INDEX, CLASS_NAMES_V3, OLD_CLASS_NAMES, PROJECT_ROOT, RUN_DIR  # noqa: E402

import keras  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL = RUN_DIR / "model_v3.keras"

SHORT_NAMES = {
    "Tomato_Bacterial_spot": "Bacterial_spot",
    "Tomato_Early_blight": "Early_blight",
    "Tomato_Late_blight": "Late_blight",
    "Tomato_Leaf_Mold": "Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Septoria",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spider_mites",
    "Tomato__Target_Spot": "Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "YellowLeaf_Curl",
    "Tomato__Tomato_mosaic_virus": "Mosaic_virus",
    "Tomato_healthy": "healthy",
    "Tomato_Leaf_Miner": "Leaf_Miner",
    "Tomato_Nutrient_Deficiency": "Nutrient_Def",
    "Tomato_Spotted_Wilt_Virus": "Spotted_Wilt",
    "Tomato_Insect_Damage": "Insect_Damage",
    "Tomato_Cercospora_Leaf_Mold": "Cercospora",
}
SHORT = [SHORT_NAMES[n] for n in CLASS_NAMES_V3]

PAIRS_OF_INTEREST = [
    ("Tomato_Leaf_Mold", "Tomato_Cercospora_Leaf_Mold"),
    ("Tomato_healthy", "Tomato_Nutrient_Deficiency"),
    ("Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato_Spotted_Wilt_Virus"),
    ("Tomato_Early_blight", "Tomato_Septoria_leaf_spot"),
    ("Tomato_Early_blight", "Tomato__Target_Spot"),
]

EVAL_SETS = [  # (key, title, split, source filter on the test split)
    ("test", "test (all sources)", "test", None),
    ("test_plantvillage", "test · PlantVillage", "test", "plantvillage"),
    ("test_tomato_village", "test · Tomato-Village", "test", "tomato_village"),
    ("test_bangladesh", "test · Bangladesh", "test", "bangladesh"),
    ("test_field_tv", "test_field_tv (Tomato-Village field)", "test_field_tv", None),
    ("test_field_bd", "test_field_bd (Bangladesh, blue backdrop)", "test_field_bd", None),
]


def tag_for(model_path: Path) -> str:
    """'v3' for .../v3/model_v3.keras, 'v3_ext' for .../v3_ext/model_v3_ext.keras, else the file stem."""
    return model_path.parent.name if model_path.name == f"model_{model_path.parent.name}.keras" else model_path.stem


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)


def predict(model: keras.Model, rows: list[dict], args) -> np.ndarray:
    return model.predict(common.EvalSequence(rows, args.batch_size, workers=args.workers), verbose=0)


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    present = np.where((cm.sum(axis=1) > 0) | (cm.sum(axis=0) > 0))[0]
    sub = cm[np.ix_(present, present)]
    row_norm = sub / np.maximum(sub.sum(axis=1, keepdims=True), 1)
    labels = [SHORT[i] for i in present]
    fig, ax = plt.subplots(figsize=(1.0 + 0.6 * len(present), 0.8 + 0.55 * len(present)))
    ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(present)):
        for j in range(len(present)):
            if sub[i, j]:
                ax.text(j, i, str(sub[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if row_norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(present)), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(present)), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{title}\n(counts; colour = row-normalised recall)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_set(title: str, y_true: np.ndarray, y_pred: np.ndarray, figure: Path | None) -> dict:
    cm = common.confusion(y_true, y_pred)
    precision, recall, f1, support = common.per_class_metrics(cm)
    present = support > 0
    if figure is not None:
        plot_confusion(cm, title, figure)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = sorted(((int(off[i, j]), i, j) for i in range(len(off)) for j in range(len(off)) if off[i, j]),
                  reverse=True)
    return {
        "title": title, "n": int(len(y_true)), "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1[present].mean()), "figure": figure,
        "per_class": [
            {"class": CLASS_NAMES_V3[i], "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i])}
            for i in range(len(CLASS_NAMES_V3)) if present[i]
        ],
        "predicted_absent_classes": {CLASS_NAMES_V3[i]: int(cm[:, i].sum())
                                     for i in range(len(CLASS_NAMES_V3)) if not present[i] and cm[:, i].sum()},
        "top_confusions": [{"true": CLASS_NAMES_V3[i], "pred": CLASS_NAMES_V3[j], "count": c} for c, i, j in flat[:10]],
        "pairs": [
            {"a": a, "b": b, "a_to_b": int(cm[CLASS_INDEX[a], CLASS_INDEX[b]]),
             "b_to_a": int(cm[CLASS_INDEX[b], CLASS_INDEX[a]]),
             "support_a": int(support[CLASS_INDEX[a]]), "support_b": int(support[CLASS_INDEX[b]])}
            for a, b in PAIRS_OF_INTEREST
        ],
        "cm": cm.tolist(),
    }


def evaluate_model(model: keras.Model, label: str, args, figure_dir: Path | None) -> tuple[dict, np.ndarray]:
    """All EVAL_SETS for one model. Returns (results by set key, PlantVillage-test probabilities)."""
    rows_by_split = {split: common.load_manifest(split) for split in {s[2] for s in EVAL_SETS}}
    probs_by_split = {}
    for split, rows in rows_by_split.items():
        print(f"[{label}] predicting {split} ({len(rows)}) ...", flush=True)
        probs_by_split[split] = predict(model, rows, args)
    results = {}
    for key, title, split, source in EVAL_SETS:
        rows = rows_by_split[split]
        mask = np.array([source is None or r["source_dataset"] == source for r in rows])
        y_true = np.array([r["label"] for r in rows])[mask]
        y_pred = probs_by_split[split].argmax(axis=1)[mask]
        figure = figure_dir / f"cm_{key}.png" if figure_dir else None
        results[key] = evaluate_set(title, y_true, y_pred, figure)
    pv_mask = np.array([r["source_dataset"] == "plantvillage" for r in rows_by_split["test"]])
    return results, probs_by_split["test"][pv_mask]


def forgetting_check(old_probs: np.ndarray, new_probs: np.ndarray, y_true: np.ndarray) -> dict:
    old_pred = old_probs.argmax(axis=1)
    new_pred = new_probs.argmax(axis=1)
    n_old = len(OLD_CLASS_NAMES)
    old_cm = common.confusion(y_true, old_pred, n_old)
    new_cm = common.confusion(y_true, new_pred)  # 15 columns: new-class predictions are errors
    _, old_recall, old_f1, support = common.per_class_metrics(old_cm)
    _, new_recall, new_f1, _ = common.per_class_metrics(new_cm)
    into_new = new_cm[:n_old, n_old:]
    return {
        "n": int(len(y_true)),
        "old_accuracy": float((old_pred == y_true).mean()), "new_accuracy": float((new_pred == y_true).mean()),
        "old_macro_f1": float(old_f1.mean()), "new_macro_f1": float(new_f1[:n_old].mean()),
        "per_class": [
            {"class": OLD_CLASS_NAMES[i], "support": int(support[i]), "old_recall": float(old_recall[i]),
             "new_recall": float(new_recall[i]), "f1_old": float(old_f1[i]), "f1_new": float(new_f1[i]),
             "predicted_as_new_class": int(into_new[i].sum())}
            for i in range(n_old)
        ],
        "predicted_as_new_class": {CLASS_NAMES_V3[n_old + j]: int(into_new[:, j].sum()) for j in range(into_new.shape[1])},
        "changed_correct_to_wrong": int(((old_pred == y_true) & (new_pred != y_true)).sum()),
        "changed_wrong_to_correct": int(((old_pred != y_true) & (new_pred == y_true)).sum()),
    }


# ---------------------------------------------------------------- report

def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def signed(x: float) -> str:
    return f"{x:+.4f}"


def training_section(model_path: Path) -> list[str]:
    state_path = model_path.parent / "state.json"
    if not state_path.exists():
        return [f"_No training state found next to {rel(model_path)}._", ""]
    state = json.loads(state_path.read_text())
    if "extension_of" in state:
        return extension_training_section(state)
    history = state["history"]
    best = state.get("best") or {}
    total = sum(h["seconds"] for h in history)
    a = state["args"]
    lines = [
        f"- Started {state.get('started', '?')}, finished {state.get('finished_at', 'not finished')}; "
        f"{len(history)} epochs, {common.format_duration(total)} total.",
        f"- Stage A: output layer only, Adam {a['lr_a']}, {a['stage_a_epochs']} epochs. Stage B: last "
        f"{a['unfreeze_units']} block6 units + top_conv + head Dense (BatchNorm frozen), Adam {a['lr_b']}, "
        f"up to {a['stage_b_epochs']} epochs, early stopping patience {a['patience']} on val macro F1.",
        f"- Balanced sampling: {a['samples_per_epoch']} draws/epoch, equal per class, "
        f"Tomato-Village/Bangladesh weighted x{a['field_weight']} within a class. Batch {a['batch_size']}.",
        f"- **Best val macro F1 {state['best_val_macro_f1']:.4f}** at stage {best.get('stage')} "
        f"epoch {best.get('stage_epoch')}.",
        "",
        "| Epoch | Train loss | Val loss | Val acc | Val macro F1 | Time |",
        "|---|---|---|---|---|---|",
    ]
    for h in history:
        mark = " ★" if best and h["stage"] == best["stage"] and h["stage_epoch"] == best["stage_epoch"] else ""
        lines.append(f"| {h['stage']}{h['stage_epoch']}{mark} | {h['loss']:.4f} | {h['val_loss']:.4f} | "
                     f"{pct(h['val_accuracy'])} | {h['val_macro_f1']:.4f} | {common.format_duration(h['seconds'])} |")
    return lines + [""]


def extension_training_section(state: dict) -> list[str]:
    a = state["args"]
    history = state["history"]
    best_epoch = state["best_epoch"]
    lines = [
        f"- Extension of `{state['extension_of']}` from `{state['source_checkpoint']}` ({state['source_epoch']}), "
        f"started {state.get('started', '?')}, finished {state.get('finished_at', 'not finished')}; "
        f"{len(history)} epochs, {common.format_duration(sum(h['seconds'] for h in history))}.",
        f"- Stage-B setup unchanged (last {a['unfreeze_units']} block6 units + top_conv + head Dense, BatchNorm "
        f"frozen, Adam {a['lr_b']}, batch {a['batch_size']}, {a['samples_per_epoch']} draws/epoch), up to "
        f"{a['ext_epochs']} epochs, early stopping patience {a['ext_patience']}.",
        f"- Selection: {state['selection']} (val only). Field images ≈{a['field_share']:.0%} of draws in classes "
        "that also have PlantVillage images; extra on-the-fly augmentation for Tomato-Village Healthy.",
        f"- **Best field score {state['best_field_score']:.4f}** at "
        + ("the starting weights (no extension epoch beat them)" if best_epoch == 0 else f"extension epoch {best_epoch}")
        + ".",
        "",
        "| Epoch | Train loss | Val loss | Val acc | Val macro F1 | TV val F1 | BD val F1 | Field score | Time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rows = [{"epoch": 0, **state["start"], "loss": None, "seconds": 0}] + history
    for h in rows:
        name = f"start ({state['source_epoch']})" if h["epoch"] == 0 else f"E{h['epoch']}"
        mark = " ★" if h["epoch"] == best_epoch else ""
        loss = "–" if h["loss"] is None else f"{h['loss']:.4f}"
        lines.append(f"| {name}{mark} | {loss} | {h['val_loss']:.4f} | {pct(h['val_accuracy'])} | "
                     f"{h['val_macro_f1']:.4f} | {h['tv_macro_f1']:.4f} | {h['bd_macro_f1']:.4f} | "
                     f"{h['field_score']:.4f} | {common.format_duration(h['seconds'])} |")
    return lines + [""]


def summary_section(results: dict, compare: dict | None, tag: str, compare_tag: str | None) -> list[str]:
    if compare is None:
        lines = ["| Set | n | Accuracy | Macro F1 |", "|---|---|---|---|"]
        lines += [f"| {r['title']} | {r['n']} | {pct(r['accuracy'])} | {r['macro_f1']:.4f} |" for r in results.values()]
        return lines
    lines = [
        f"| Set | n | {compare_tag} acc | {compare_tag} macro F1 | **{tag} acc** | **{tag} macro F1** | Δ macro F1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, r in results.items():
        c = compare[key]
        lines.append(f"| {r['title']} | {r['n']} | {pct(c['accuracy'])} | {c['macro_f1']:.4f} | "
                     f"{pct(r['accuracy'])} | {r['macro_f1']:.4f} | {signed(r['macro_f1'] - c['macro_f1'])} |")
    return lines


def per_class_comparison(results: dict, compare: dict, tag: str, compare_tag: str) -> list[str]:
    lines = []
    for key in ("test_field_tv", "test_field_bd", "test"):
        r, c = results[key], compare[key]
        c_by_class = {x["class"]: x for x in c["per_class"]}
        lines += [f"**{r['title']}**", "",
                  f"| Class | Support | {compare_tag} recall | {tag} recall | {compare_tag} F1 | {tag} F1 | Δ F1 |",
                  "|---|---|---|---|---|---|---|"]
        for x in r["per_class"]:
            y = c_by_class[x["class"]]
            lines.append(f"| {SHORT_NAMES[x['class']]} | {x['support']} | {y['recall']:.3f} | {x['recall']:.3f} | "
                         f"{y['f1']:.3f} | {x['f1']:.3f} | {signed(x['f1'] - y['f1'])} |")
        lines.append("")
    return lines


def set_section(result: dict, report_dir: Path) -> list[str]:
    lines = [
        f"### {result['title']}",
        "",
        f"n = {result['n']} · accuracy **{pct(result['accuracy'])}** · macro F1 **{result['macro_f1']:.4f}** "
        f"(over the {len(result['per_class'])} classes present)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for c in result["per_class"]:
        lines.append(f"| {SHORT_NAMES[c['class']]} | {c['precision']:.3f} | {c['recall']:.3f} | "
                     f"{c['f1']:.3f} | {c['support']} |")
    if result["predicted_absent_classes"]:
        lines += ["", "Predictions into classes with no images in this set: " + ", ".join(
            f"{SHORT_NAMES[k]} ×{v}" for k, v in result["predicted_absent_classes"].items())]
    lines += ["", "Top confusions (true → predicted): " + (", ".join(
        f"{SHORT_NAMES[c['true']]} → {SHORT_NAMES[c['pred']]} ×{c['count']}" for c in result["top_confusions"])
        or "none"), "", f"![{result['title']}]({result['figure'].relative_to(report_dir)})", ""]
    return lines


def pairs_section(results: dict) -> list[str]:
    lines = [
        "Counts are true → predicted, each direction; `n/a` where a class has no images in that set.",
        "",
        "| Pair (A ↔ B) | " + " | ".join(r["title"] for r in results.values()) + " |",
        "|---|" + "---|" * len(results),
    ]
    for k, (a, b) in enumerate(PAIRS_OF_INTEREST):
        cells = []
        for r in results.values():
            p = r["pairs"][k]
            ab = f"{p['a_to_b']}/{p['support_a']}" if p["support_a"] else "n/a"
            ba = f"{p['b_to_a']}/{p['support_b']}" if p["support_b"] else "n/a"
            cells.append(f"A→B {ab}, B→A {ba}")
        lines.append(f"| {SHORT_NAMES[a]} ↔ {SHORT_NAMES[b]} | " + " | ".join(cells) + " |")
    return lines + [""]


def forgetting_section(f: dict, fc: dict | None, tag: str, compare_tag: str | None) -> list[str]:
    head = f"| | Old 10-class model | {compare_tag} | **{tag}** |" if fc else f"| | Old 10-class model | **{tag}** |"
    sep = "|---|---|---|---|" if fc else "|---|---|---|"
    mid = (lambda key, fmt: f" {fmt(fc[key])} |") if fc else (lambda key, fmt: "")
    lines = [
        f"PlantVillage test images of the original 10 classes (n = {f['n']}); a new-class prediction counts as wrong.",
        "",
        head, sep,
        f"| Accuracy | {pct(f['old_accuracy'])} |{mid('new_accuracy', pct)} {pct(f['new_accuracy'])} |",
        f"| Macro F1 (10 classes) | {f['old_macro_f1']:.4f} |{mid('new_macro_f1', lambda v: f'{v:.4f}')} "
        f"{f['new_macro_f1']:.4f} |",
        "",
        f"{tag} vs old: correct → wrong {f['changed_correct_to_wrong']} · wrong → correct "
        f"{f['changed_wrong_to_correct']} · predicted as a new class: "
        + ", ".join(f"{SHORT_NAMES[k]} ×{v}" for k, v in f["predicted_as_new_class"].items()),
        "",
        f"| Class | Support | Recall old |{f' Recall {compare_tag} |' if fc else ''} Recall {tag} | F1 old |"
        f"{f' F1 {compare_tag} |' if fc else ''} F1 {tag} | → new class ({tag}) |",
        "|---|---|---|" + ("---|" if fc else "") + "---|---|" + ("---|" if fc else "") + "---|---|",
    ]
    for k, c in enumerate(f["per_class"]):
        cc = fc["per_class"][k] if fc else None
        lines.append(f"| {SHORT_NAMES[c['class']]} | {c['support']} | {c['old_recall']:.3f} |"
                     + (f" {cc['new_recall']:.3f} |" if cc else "") + f" {c['new_recall']:.3f} | {c['f1_old']:.3f} |"
                     + (f" {cc['f1_new']:.3f} |" if cc else "") + f" {c['f1_new']:.3f} | {c['predicted_as_new_class']} |")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="15-class model to evaluate")
    parser.add_argument("--compare", default=None,
                        help="second 15-class model shown side by side (default: the v3 model when --model is "
                             "something else; 'none' to skip)")
    parser.add_argument("--old-model", type=Path, default=common.OLD_CHECKPOINT)
    parser.add_argument("--report", type=Path, default=None,
                        help="markdown output (default: artifacts/<model tag>_training_report.md)")
    parser.add_argument("--batch-size", type=int, default=common.BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    args.model = args.model.resolve()
    if not args.model.exists():
        raise SystemExit(f"No model at {args.model}")
    if args.compare is None:
        compare_path = DEFAULT_MODEL if args.model != DEFAULT_MODEL.resolve() else None
    else:
        compare_path = None if args.compare.lower() == "none" else Path(args.compare).resolve()
    if compare_path is not None and not compare_path.exists():
        raise SystemExit(f"No comparison model at {compare_path}")
    tag = tag_for(args.model)
    compare_tag = tag_for(compare_path) if compare_path else None
    report_path = (args.report or ARTIFACTS_DIR / f"{tag}_training_report.md").resolve()
    figure_dir = report_path.parent / f"{tag}_eval"
    figure_dir.mkdir(parents=True, exist_ok=True)

    common.check_class_names_match_predictor()
    for path in filter(None, [args.model, compare_path]):
        names_path = path.parent / "class_names.json"
        if names_path.exists() and json.loads(names_path.read_text()) != CLASS_NAMES_V3:
            raise SystemExit(f"{names_path} doesn't match common.CLASS_NAMES_V3")
    device, _ = common.accelerator()
    print(f"keras {keras.__version__} [{keras.backend.backend()}] on {device}")

    def load(path: Path) -> keras.Model:
        model = keras.models.load_model(path, compile=False)
        if model.output_shape[-1] != len(CLASS_NAMES_V3):
            raise SystemExit(f"{path} has {model.output_shape[-1]} outputs, expected {len(CLASS_NAMES_V3)}")
        return model

    results, pv_probs = evaluate_model(load(args.model), tag, args, figure_dir)
    compare, compare_pv_probs = (evaluate_model(load(compare_path), compare_tag, args, None)
                                 if compare_path else (None, None))

    print("Forgetting check: old model on PlantVillage test ...", flush=True)
    pv_rows = common.load_manifest("test", source="plantvillage")
    pv_true = np.array([r["label"] for r in pv_rows])
    old_probs = predict(keras.models.load_model(args.old_model, compile=False), pv_rows, args)
    forgetting = forgetting_check(old_probs, pv_probs, pv_true)
    forgetting_compare = forgetting_check(old_probs, compare_pv_probs, pv_true) if compare else None

    report = [
        f"# CropGuardian {tag} (15-class) training report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `training/v3/evaluate_v3.py` · model `{rel(args.model)}`"
        + (f" · compared with `{rel(compare_path)}`" if compare_path else "")
        + f" · forgetting baseline `{rel(args.old_model)}` · keras {keras.__version__} [{keras.backend.backend()}]",
        "",
        "## Summary",
        "",
        *summary_section(results, compare, tag, compare_tag),
        "",
        "Notes: `test_field_tv` is the same images as `test · Tomato-Village`, and `test_field_bd` the same as "
        "`test · Bangladesh`. Bangladesh val/test images are still on the light-blue backdrop, while ~90% of "
        "Bangladesh training images had it replaced, so `test_field_bd` partly measures robustness to that shift. "
        "Macro F1 is averaged over the classes present in each set. Test sets were not used for model selection.",
        "",
    ]
    if compare:
        report += [f"## Per-class: {compare_tag} vs {tag}", "", *per_class_comparison(results, compare, tag, compare_tag)]
    report += [
        "## Training",
        "",
        *training_section(args.model),
        "## Forgetting check (original 10 classes)",
        "",
        *forgetting_section(forgetting, forgetting_compare, tag, compare_tag),
        f"## Confusion pairs of interest ({tag})",
        "",
        *pairs_section({k: results[k] for k in ("test", "test_field_tv", "test_field_bd")}),
        f"## Per-set results ({tag})",
        "",
    ]
    for result in results.values():
        report += set_section(result, report_path.parent)
    report_path.write_text("\n".join(report))

    def serialisable(res: dict) -> dict:
        return {k: {**v, "figure": rel(v["figure"]) if v["figure"] else None} for k, v in res.items()}

    metrics = {"model": rel(args.model), "sets": serialisable(results), "forgetting": forgetting}
    if compare:
        metrics["compare"] = {"model": rel(compare_path), "sets": serialisable(compare),
                              "forgetting": forgetting_compare}
    (figure_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    print(f"\nWrote {rel(report_path)} (+ {rel(figure_dir)}/)")
    for key, r in results.items():
        before = f"  ({compare_tag} {compare[key]['macro_f1']:.4f})" if compare else ""
        print(f"  {r['title']:45s} acc {pct(r['accuracy']):>6s}  macro F1 {r['macro_f1']:.4f}{before}")
    print(f"  forgetting (PV test): old {pct(forgetting['old_accuracy'])} -> {tag} {pct(forgetting['new_accuracy'])}"
          + (f" ({compare_tag} {pct(forgetting_compare['new_accuracy'])})" if forgetting_compare else ""))


if __name__ == "__main__":
    main()
