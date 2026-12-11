#!/usr/bin/env python3
"""Retrains the EfficientNetV2-S tomato classifier from 10 to 15 classes on
datasets/cropguardian_v3_leaf/ (no field leaf in two splits).

Starts from artifacts/cropguardian_v2s_best.keras (read-only) with its
Dense(10) output swapped for Dense(15): the 10 existing classes keep indices
0-9 and their trained weights, the 5 new ones are appended at 10-14
(see common.CLASS_NAMES_V3).

  Stage A  backbone + hidden head frozen, only the output layer trains:
           Adam 1e-3, 10 epochs.
  Stage B  starts from the best stage-A weights; unfreezes the last 3
           block6 units + top_conv + head Dense layers (BatchNorm stays frozen,
           i.e. inference mode); Adam 1e-5, up to 20 epochs, early stopping on
           val macro F1 (patience 4), best weights kept.

Every epoch: balanced resampling (common.TrainSequence), light augmentation,
val macro F1, last.keras + state.json checkpoint, one log line (also in
train_log.txt). --resume continues from the last completed epoch.

Writes only to models/efficientnetv2_classifier/leaf_split/v3/:
    model_v3.keras       best weights (by val macro F1) -- the deliverable
    class_names.json     15 names, index order
    history.json, train_log.txt, state.json
    checkpoints/last.keras, checkpoints/best.keras

Extension (--extend): continues stage B from the finished run's final
checkpoint (v3/checkpoints/last.keras, i.e. B20, with its optimizer state)
for up to --ext-epochs more epochs, writing only to
models/efficientnetv2_classifier/leaf_split/v3_ext/ (model_v3_ext.keras = best weights).
  - Selection / early stopping (patience 5) on the field validation score
    0.7 x macro F1 (Tomato-Village val) + 0.3 x macro F1 (Bangladesh val),
    each over the classes present; the starting B20 weights are the baseline
    to beat. Overall val macro F1 is logged alongside. Test sets are never read.
  - Sampling: classes are still equally likely; within each class that has
    both field and PlantVillage images, field images get ~50% of the draws
    (PlantVillage keeps the other 50% as rehearsal).
  - Tomato-Village Healthy training images additionally get
    common.field_healthy_augment on the fly (nothing is written to disk).

Usage:
    .venv/bin/python training/v3/train_v3.py            # fresh run
    .venv/bin/python training/v3/train_v3.py --resume   # after an interruption
    .venv/bin/python training/v3/train_v3.py --extend            # extension run
    .venv/bin/python training/v3/train_v3.py --extend --resume   # resume the extension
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
from common import CLASS_NAMES_V3, RUN_DIR, format_duration  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--resume", action="store_true", help="continue the run in models/efficientnetv2_classifier/leaf_split/v3/")
    p.add_argument("--stage-a-epochs", type=int, default=10)
    p.add_argument("--stage-b-epochs", type=int, default=20)
    p.add_argument("--lr-a", type=float, default=1e-3)
    p.add_argument("--lr-b", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=4, help="stage-B early stopping on val macro F1")
    p.add_argument("--unfreeze-units", type=int, default=3, help="block6 repeat units unfrozen in stage B")
    p.add_argument("--batch-size", type=int, default=common.BATCH_SIZE)
    p.add_argument("--samples-per-epoch", type=int, default=12000,
                   help="balanced draws per epoch (~800 per class)")
    p.add_argument("--field-weight", type=float, default=2.0,
                   help="within a class, Tomato-Village/Bangladesh images are this much likelier than PlantVillage")
    p.add_argument("--workers", type=int, default=6, help="image-loading threads")
    p.add_argument("--extend", action="store_true",
                   help="continue stage B of the finished v3 run into models/efficientnetv2_classifier/leaf_split/v3_ext/")
    p.add_argument("--ext-epochs", type=int, default=15, help="extension: max extra stage-B epochs")
    p.add_argument("--ext-patience", type=int, default=5, help="extension: early stopping on the field val score")
    p.add_argument("--field-share", type=float, default=0.5,
                   help="extension: share of a class's draws given to its field (TV/BD) images")
    return p.parse_args()


class Run:
    """Owns the run directory: logging, state, checkpoints."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.ckpt_dir = run_dir / "checkpoints"
        self.state_path = run_dir / "state.json"
        self.log_path = run_dir / "train_log.txt"
        self.last = self.ckpt_dir / "last.keras"
        self.best = self.ckpt_dir / "best.keras"

    def log(self, message: str) -> None:
        print(message, flush=True)
        with open(self.log_path, "a") as f:
            f.write(message + "\n")

    def save_state(self, state: dict) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, self.state_path)

    def save_last(self, model: keras.Model) -> None:
        tmp = self.ckpt_dir / "last.tmp.keras"  # keras requires the .keras suffix
        model.save(tmp)
        os.replace(tmp, self.last)


class BatchProgress(keras.callbacks.Callback):
    """Single self-overwriting progress line inside an epoch (TTY only)."""

    def __init__(self, label: str, steps: int):
        super().__init__()
        self.label, self.steps, self.start = label, steps, time.time()

    def on_train_batch_end(self, batch, logs=None):
        if sys.stdout.isatty() and (batch % 10 == 0 or batch + 1 == self.steps):
            elapsed = time.time() - self.start
            eta = elapsed / (batch + 1) * (self.steps - batch - 1)
            loss = (logs or {}).get("loss", float("nan"))
            print(f"\r  {self.label} batch {batch + 1}/{self.steps} loss {loss:.4f} "
                  f"{format_duration(elapsed)} (epoch ETA {format_duration(eta)})   ", end="", flush=True)

    def on_train_end(self, logs=None):
        if sys.stdout.isatty():
            print("\r" + " " * 90 + "\r", end="", flush=True)


def compile_for_stage(model: keras.Model, stage: str, args) -> list[str]:
    unfrozen = common.set_stage_trainable(model, stage, args.unfreeze_units)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr_a if stage == "A" else args.lr_b),
        loss="sparse_categorical_crossentropy",
    )
    return unfrozen


def evaluate_val(model: keras.Model, val_seq, labels: np.ndarray) -> tuple[float, float, float]:
    loss, f1, acc, _ = evaluate_val_with_preds(model, val_seq, labels)
    return loss, f1, acc


def evaluate_val_with_preds(model: keras.Model, val_seq, labels: np.ndarray):
    probs = model.predict(val_seq, verbose=0)
    pred = probs.argmax(axis=1)
    loss = float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1)).mean())
    return loss, common.macro_f1(labels, pred), float((pred == labels).mean()), pred


EXT_DIR = RUN_DIR.parent / "v3_ext"
EXT_INHERITED = ("batch_size", "samples_per_epoch", "unfreeze_units", "lr_b")


def extend(args) -> None:
    run = Run(EXT_DIR)
    source_state_path = RUN_DIR / "state.json"
    source_ckpt = RUN_DIR / "checkpoints" / "last.keras"
    if not source_state_path.exists() or not source_ckpt.exists():
        raise SystemExit(f"No finished v3 run to extend in {RUN_DIR}")
    source_state = json.loads(source_state_path.read_text())
    final = source_state["history"][-1]
    if not source_state.get("finished") or final["stage"] != "B":
        raise SystemExit(f"The v3 run in {RUN_DIR} hasn't finished stage B; nothing to extend")

    if args.resume:
        if not run.state_path.exists():
            raise SystemExit(f"--extend --resume given but no extension run at {run.state_path}")
        state = json.loads(run.state_path.read_text())
        if state.get("finished"):
            raise SystemExit(f"The extension in {EXT_DIR} already finished; model at {EXT_DIR / 'model_v3_ext.keras'}")
        for key in ("ext_epochs", "ext_patience", "field_share", *EXT_INHERITED):
            setattr(args, key, state["args"][key])
    else:
        if run.state_path.exists() or run.last.exists():
            raise SystemExit(f"{EXT_DIR} already holds an extension run. Use --extend --resume to continue it, "
                             "or move that folder away first (this script never overwrites a run).")
        # Same model/optimizer setup as the run being extended.
        for key in EXT_INHERITED:
            setattr(args, key, source_state["args"][key])
        state = {
            "extension_of": str(RUN_DIR.relative_to(common.PROJECT_ROOT)),
            "source_checkpoint": str(source_ckpt.relative_to(common.PROJECT_ROOT)),
            "source_epoch": f"B{final['stage_epoch']}",
            "args": {k: getattr(args, k) for k in ("ext_epochs", "ext_patience", "field_share", "workers",
                                                   *EXT_INHERITED)},
            "selection": "field_score = 0.7 * macroF1(Tomato-Village val) + 0.3 * macroF1(Bangladesh val)",
            "epoch": 0, "best_field_score": None, "best_epoch": 0, "epochs_since_improvement": 0,
            "start": None, "history": [], "finished": False,
            "started": datetime.now().isoformat(timespec="seconds"),
        }
    run.ckpt_dir.mkdir(parents=True, exist_ok=True)

    device, is_gpu = common.accelerator()
    run.log(f"\n=== {'Resuming' if args.resume else 'Starting'} v3 extension {datetime.now():%Y-%m-%d %H:%M} | "
            f"from {state['source_checkpoint']} ({state['source_epoch']}) | "
            f"keras {keras.__version__} [{keras.backend.backend()}] | {device}")
    if not is_gpu:
        run.log("WARNING: no GPU in use -- this will be very slow. Run training/v3/preflight.py.")

    keras.utils.set_random_seed(common.SEED + 1)
    train_rows = common.load_manifest("train")
    val_rows = common.load_manifest("val")
    backgrounds = [r["path"] for r in train_rows if r["source_dataset"] == "tomato_village" and r["augmented"] == "no"]
    train_seq = common.TrainSequence(train_rows, args.batch_size, args.samples_per_epoch, workers=args.workers,
                                     field_share=args.field_share, healthy_backgrounds=backgrounds)
    val_seq = common.EvalSequence(val_rows, args.batch_size, workers=args.workers)
    val_labels = np.array([r["label"] for r in val_rows])
    shares = train_seq.field_share_by_class()
    tv_healthy = sum(p for r, p in zip(train_rows, train_seq.probabilities) if common.is_tv_healthy(r))
    run.log(f"train {len(train_rows)} images ({args.samples_per_epoch} draws/epoch, {len(train_seq)} steps, "
            f"batch {args.batch_size}) | val {len(val_rows)} "
            f"(TV {sum(r['source_dataset'] == 'tomato_village' for r in val_rows)}, "
            f"BD {sum(r['source_dataset'] == 'bangladesh' for r in val_rows)})")
    run.log("field share of draws per class: " + ", ".join(
        f"{n.removeprefix('Tomato_').lstrip('_')}={s:.0%}" for n, s in shares.items()))
    run.log(f"TV Healthy (extra augmentation): {tv_healthy:.1%} of draws "
            f"(~{tv_healthy * args.samples_per_epoch:.0f}/epoch)")

    # Stopped before the first epoch finished -> no last.keras yet; start again from B20.
    checkpoint = run.last if args.resume and run.last.exists() else source_ckpt
    try:
        model = keras.models.load_model(checkpoint)
        if model.optimizer is None:
            raise ValueError("checkpoint has no optimizer state")
    except Exception as exc:  # weights-only fallback: Adam moments restart
        run.log(f"Could not restore optimizer state ({exc}); reloading weights and recompiling")
        model = keras.models.load_model(checkpoint, compile=False)
        compile_for_stage(model, "B", args)
    trainable = [layer.name for layer in model.layers if layer.trainable and layer.weights]
    run.log(f"Loaded {checkpoint.relative_to(common.PROJECT_ROOT)}: {len(trainable)} trainable layers "
            f"({common.count_params(model.trainable_weights):,} params), lr {args.lr_b}")

    def describe(metrics: dict) -> str:
        return (f"val loss {metrics['val_loss']:.4f} acc {metrics['val_accuracy']:.4f} "
                f"macroF1 {metrics['val_macro_f1']:.4f} | field {metrics['field_score']:.4f} "
                f"(TV {metrics['tv_macro_f1']:.4f}, BD {metrics['bd_macro_f1']:.4f})")

    def validate() -> dict:
        loss, f1, acc, pred = evaluate_val_with_preds(model, val_seq, val_labels)
        scores = common.field_scores(val_rows, pred)
        return {"val_loss": loss, "val_macro_f1": f1, "val_accuracy": acc, "field_score": scores["field_score"],
                "tv_macro_f1": scores["tomato_village"], "bd_macro_f1": scores["bangladesh"]}

    if state["start"] is None:
        state["start"] = validate()
        state["best_field_score"] = state["start"]["field_score"]
        shutil.copyfile(source_ckpt, run.best)
        run.save_state(state)
        run.log(f"[start {state['source_epoch']}] {describe(state['start'])}  <- baseline to beat")

    while state["epoch"] < args.ext_epochs and state["epochs_since_improvement"] < args.ext_patience:
        label = f"[E {state['epoch'] + 1:02d}/{args.ext_epochs}]"
        train_seq.set_epoch(1000 + state["epoch"])  # fresh draws, not a replay of the v3 run's epochs
        start = time.time()
        fit = model.fit(train_seq, epochs=1, verbose=0, callbacks=[BatchProgress(label, len(train_seq))])
        metrics = validate()
        seconds = time.time() - start

        state["epoch"] += 1
        improved = metrics["field_score"] > state["best_field_score"] + 1e-4
        state["history"].append({"epoch": state["epoch"], "loss": float(fit.history["loss"][-1]),
                                 **metrics, "seconds": seconds})
        run.save_last(model)
        if improved:
            shutil.copyfile(run.last, run.best)
            state.update(best_field_score=metrics["field_score"], best_epoch=state["epoch"],
                         epochs_since_improvement=0)
        else:
            state["epochs_since_improvement"] += 1
        run.save_state(state)
        remaining = (args.ext_epochs - state["epoch"]) * float(np.mean([h["seconds"] for h in state["history"]]))
        run.log(f"{label} loss {state['history'][-1]['loss']:.4f} | {describe(metrics)}"
                f"{' *best' if improved else ''} | {format_duration(seconds)} | ETA <= {format_duration(remaining)}")

    if state["epochs_since_improvement"] >= args.ext_patience:
        run.log(f"Early stop: no field-score gain in {args.ext_patience} epochs")
    shutil.copyfile(run.best, EXT_DIR / "model_v3_ext.keras")
    (EXT_DIR / "class_names.json").write_text(json.dumps(CLASS_NAMES_V3, indent=2))
    (EXT_DIR / "history.json").write_text(json.dumps(state["history"], indent=2))
    state["finished"] = True
    state["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run.save_state(state)
    best = "the starting B20 weights (no epoch beat them)" if state["best_epoch"] == 0 else f"epoch {state['best_epoch']}"
    run.log(f"Done in {format_duration(sum(h['seconds'] for h in state['history']))}. Best field score "
            f"{state['best_field_score']:.4f} at {best} -> {EXT_DIR / 'model_v3_ext.keras'}")
    run.log("Next: .venv/bin/python training/v3/evaluate_v3.py --model "
            "models/efficientnetv2_classifier/leaf_split/v3_ext/model_v3_ext.keras")


def main() -> None:
    args = parse_args()
    if args.extend:
        common.check_class_names_match_predictor()
        extend(args)
        return
    run = Run(RUN_DIR)
    common.check_class_names_match_predictor()

    if args.resume:
        if not run.state_path.exists():
            raise SystemExit(f"--resume given but no run found at {run.state_path}")
        state = json.loads(run.state_path.read_text())
        if state.get("finished"):
            raise SystemExit(f"The run in {RUN_DIR} already finished; model at {RUN_DIR / 'model_v3.keras'}")
        # The run's own hyperparameters win over whatever was passed this time.
        for key, value in state["args"].items():
            if key != "resume":
                setattr(args, key, value)
    else:
        if run.state_path.exists() or run.last.exists():
            raise SystemExit(
                f"{RUN_DIR} already holds a run. Use --resume to continue it, or move that folder "
                "away first to start over (this script never overwrites an existing run)."
            )
        state = {
            "args": vars(args), "stage": "A", "stage_epoch": 0, "best_val_macro_f1": -1.0,
            "best": None, "epochs_since_improvement": 0, "history": [], "finished": False,
            "started": datetime.now().isoformat(timespec="seconds"),
        }
    run.ckpt_dir.mkdir(parents=True, exist_ok=True)

    device, is_gpu = common.accelerator()
    run.log(f"\n=== {'Resuming' if args.resume else 'Starting'} v3 training {datetime.now():%Y-%m-%d %H:%M} | "
            f"keras {keras.__version__} [{keras.backend.backend()}] | {device}")
    if not is_gpu:
        run.log("WARNING: no GPU in use -- this will be very slow. Run training/v3/preflight.py.")

    keras.utils.set_random_seed(common.SEED)
    train_rows = common.load_manifest("train")
    val_rows = common.load_manifest("val")
    train_seq = common.TrainSequence(train_rows, args.batch_size, args.samples_per_epoch,
                                     args.field_weight, workers=args.workers)
    val_seq = common.EvalSequence(val_rows, args.batch_size, workers=args.workers)
    val_labels = np.array([r["label"] for r in val_rows])
    run.log(f"train {len(train_rows)} images (sampling {args.samples_per_epoch}/epoch, "
            f"{len(train_seq)} steps) | val {len(val_rows)} images")

    if args.resume:
        try:
            model = keras.models.load_model(run.last)
            if model.optimizer is None:
                raise ValueError("checkpoint has no optimizer state")
            run.log(f"Loaded {run.last} (stage {state['stage']}, {state['stage_epoch']} epochs done in stage)")
        except Exception as exc:  # fall back to weights-only: optimizer moments restart
            run.log(f"Could not restore optimizer state ({exc}); reloading weights and recompiling")
            model = keras.models.load_model(run.last, compile=False)
            compile_for_stage(model, state["stage"], args)
    else:
        model = common.build_v3_model()
        unfrozen = compile_for_stage(model, "A", args)
        run.log(f"Stage A: training {unfrozen} "
                f"({common.count_params(model.trainable_weights):,} params)")
        (RUN_DIR / "class_names.json").write_text(json.dumps(CLASS_NAMES_V3, indent=2))
        share = train_seq.expected_class_share()
        run.log("expected draws/class/epoch: " + ", ".join(
            f"{name.removeprefix('Tomato_').lstrip('_')}={share[name] * args.samples_per_epoch:.0f}"
            for name in CLASS_NAMES_V3))

    while True:
        if state["stage"] == "A" and state["stage_epoch"] >= args.stage_a_epochs:
            model = keras.models.load_model(run.best, compile=False)
            unfrozen = compile_for_stage(model, "B", args)
            state.update(stage="B", stage_epoch=0, epochs_since_improvement=0)
            run.save_last(model)
            run.save_state(state)
            run.log(f"Stage B: from best stage-A weights (val macro F1 {state['best_val_macro_f1']:.4f}); "
                    f"training {len(unfrozen)} layers ({common.count_params(model.trainable_weights):,} params), "
                    f"lr {args.lr_b}")
        if state["stage"] == "B" and (state["stage_epoch"] >= args.stage_b_epochs
                                      or state["epochs_since_improvement"] >= args.patience):
            break

        stage = state["stage"]
        total_in_stage = args.stage_a_epochs if stage == "A" else args.stage_b_epochs
        label = f"[{stage} {state['stage_epoch'] + 1:02d}/{total_in_stage}]"
        train_seq.set_epoch(len(state["history"]))
        start = time.time()
        fit = model.fit(train_seq, epochs=1, verbose=0, callbacks=[BatchProgress(label, len(train_seq))])
        val_loss, val_f1, val_acc = evaluate_val(model, val_seq, val_labels)
        seconds = time.time() - start

        state["stage_epoch"] += 1
        improved = val_f1 > state["best_val_macro_f1"] + 1e-4
        record = {"stage": stage, "stage_epoch": state["stage_epoch"], "loss": float(fit.history["loss"][-1]),
                  "val_loss": val_loss, "val_macro_f1": val_f1, "val_accuracy": val_acc, "seconds": seconds}
        state["history"].append(record)
        run.save_last(model)
        if improved:
            shutil.copyfile(run.last, run.best)
            state["best_val_macro_f1"] = val_f1
            state["best"] = {"stage": stage, "stage_epoch": state["stage_epoch"]}
            state["epochs_since_improvement"] = 0
        elif stage == "B":
            state["epochs_since_improvement"] += 1
        run.save_state(state)

        stage_times = [h["seconds"] for h in state["history"] if h["stage"] == stage]
        remaining = (total_in_stage - state["stage_epoch"]) * float(np.mean(stage_times))
        if stage == "A":
            eta = f"ETA A {format_duration(remaining)} (+ stage B)"
        else:
            eta = f"ETA <= {format_duration(remaining)}"
        run.log(f"{label} loss {record['loss']:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f} "
                f"macroF1 {val_f1:.4f}{' *best' if improved else ''} | {format_duration(seconds)} | {eta}")

    if state["epochs_since_improvement"] >= args.patience:
        run.log(f"Early stop: no val macro F1 gain in {args.patience} stage-B epochs")
    shutil.copyfile(run.best, RUN_DIR / "model_v3.keras")
    (RUN_DIR / "history.json").write_text(json.dumps(state["history"], indent=2))
    state["finished"] = True
    state["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run.save_state(state)
    total = sum(h["seconds"] for h in state["history"])
    run.log(f"Done in {format_duration(total)}. Best val macro F1 {state['best_val_macro_f1']:.4f} "
            f"(stage {state['best']['stage']} epoch {state['best']['stage_epoch']}) -> {RUN_DIR / 'model_v3.keras'}")
    run.log("Next: .venv/bin/python training/v3/evaluate_v3.py")


if __name__ == "__main__":
    main()
