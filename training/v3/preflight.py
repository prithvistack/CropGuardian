#!/usr/bin/env python3
"""Pre-flight for training/v3/train_v3.py. Writes nothing.

1. Confirms Keras is computing on the Apple GPU (torch MPS, or a
   tensorflow-metal GPU) -- exits with code 1 if only the CPU is available.
2. Checks the dataset manifest/files, that no field leaf is in two splits, and that indices 0-9 match predictor.py.
3. Loads artifacts/cropguardian_v2s_best.keras, builds the 15-class model,
   and verifies the 10 copied classes give the same predictions as before.
4. Times a few real stage-A and stage-B training steps plus validation
   inference, and prints the estimated total training time.

Usage:
    .venv/bin/python training/v3/preflight.py
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (sets KERAS_BACKEND before keras is imported)
from common import format_duration  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402


class BatchTimer(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.times = [time.perf_counter()]

    def on_train_batch_end(self, batch, logs=None):
        self.times.append(time.perf_counter())


def time_training(model, rows, stage, args) -> float:
    """Seconds per training step for `stage`, excluding the first 2 (warm-up) steps."""
    common.set_stage_trainable(model, stage, args.unfreeze_units)
    model.compile(optimizer=keras.optimizers.Adam(1e-3 if stage == "A" else 1e-5),
                  loss="sparse_categorical_crossentropy")
    seq = common.TrainSequence(rows, args.batch_size, args.batch_size * (args.steps + 2), workers=args.workers)
    timer = BatchTimer()
    model.fit(seq, epochs=1, verbose=0, callbacks=[timer])
    return float(np.mean(np.diff(timer.times)[2:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=8, help="timed training steps per stage (after 2 warm-up)")
    parser.add_argument("--batch-size", type=int, default=common.BATCH_SIZE)
    parser.add_argument("--samples-per-epoch", type=int, default=12000)
    parser.add_argument("--stage-a-epochs", type=int, default=10)
    parser.add_argument("--stage-b-epochs", type=int, default=20)
    parser.add_argument("--unfreeze-units", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    print(f"Python {sys.version.split()[0]} | keras {keras.__version__} | backend {keras.backend.backend()}")

    # 1. Accelerator
    device, is_gpu = common.accelerator()
    print(f"Device: {device}")
    if not is_gpu:
        if keras.backend.backend() == "tensorflow":
            hint = ("TensorFlow sees no GPU: tensorflow-metal is not installed in this env (and has no build for "
                    "TF 2.21). Run with the default PyTorch backend instead (unset KERAS_BACKEND, or "
                    "KERAS_BACKEND=torch), which uses the Mac GPU through MPS.")
        else:
            hint = ("PyTorch MPS is not available (torch.backends.mps.is_available() is False, or "
                    "KERAS_TORCH_DEVICE forces the CPU). Needs Apple Silicon, macOS 12.3+, and an arm64 Python.")
        raise SystemExit(f"\nFAIL: only the CPU is available -- not starting a multi-hour run on CPU.\n{hint}")
    print("OK: GPU in use")

    # 2. Data
    common.check_class_names_match_predictor()
    print("OK: class order matches predictor.py CLASS_NAMES")
    splits = {s: common.load_manifest(s) for s in ("train", "val", "test", "test_field_tv", "test_field_bd")}
    missing = [r["new_path"] for rows in splits.values() for r in rows if not r["path"].exists()]
    if missing:
        raise SystemExit(f"FAIL: {len(missing)} manifest files missing, e.g. {missing[:3]}")
    print("OK: dataset files present -- " + ", ".join(f"{s} {len(r)}" for s, r in splits.items()))
    leaked = common.leaves_in_several_splits()
    if leaked:
        raise SystemExit(f"FAIL: {len(leaked)} field leaves are in more than one split, e.g. {leaked[:3]}")
    print("OK: no field leaf is in more than one split")
    train_classes = Counter(r["class"] for r in splits["train"])
    absent = [c for c in common.CLASS_NAMES_V3 if train_classes[c] == 0]
    if absent:
        raise SystemExit(f"FAIL: classes with no training images: {absent}")

    # 3. Model
    start = time.time()
    old = keras.models.load_model(common.OLD_CHECKPOINT, compile=False)
    model = common.build_v3_model()
    print(f"OK: loaded {common.OLD_CHECKPOINT.relative_to(common.PROJECT_ROOT)} and built the 15-class model "
          f"({time.time() - start:.1f}s, {model.count_params():,} params)")
    pv_val = [r for r in splits["val"] if r["source_dataset"] == "plantvillage"][::50][:16]
    images = np.stack([common.load_image(r["path"]) for r in pv_val])
    old_probs = old.predict(images, verbose=0)
    new_probs = model.predict(images, verbose=0)
    renormalised = new_probs[:, :10] / new_probs[:, :10].sum(axis=1, keepdims=True)
    max_diff = float(np.abs(renormalised - old_probs).max())
    labels = np.array([r["label"] for r in pv_val])
    print(f"   weight-copy check on {len(pv_val)} PlantVillage val images: max |p_old - p_new[0:10]| = {max_diff:.2e}; "
          f"old model correct {int((old_probs.argmax(1) == labels).sum())}/{len(labels)}")
    if max_diff > 1e-3:
        raise SystemExit("FAIL: copied classes don't reproduce the old model's outputs")
    print(f"   initial share of probability on the 5 new classes: {new_probs[:, 10:].sum(1).mean():.1%}")
    del old

    # 4. Timing
    print(f"\nTiming {args.steps} steps per stage at batch {args.batch_size} (first 2 steps excluded) ...")
    load_start = time.perf_counter()
    for r in splits["train"][:64]:
        common.load_image(r["path"])
    per_image_load = (time.perf_counter() - load_start) / 64
    t_a = time_training(model, splits["train"], "A", args)
    t_b = time_training(model, splits["train"], "B", args)
    if keras.backend.backend() == "torch":
        import os

        import torch

        if torch.backends.mps.is_available():
            used = torch.mps.driver_allocated_memory()
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            print(f"   MPS memory after timing: {used / 1e9:.1f} GB of {total / 1e9:.0f} GB RAM")
            if used > 0.6 * total:
                print(f"WARNING: batch {args.batch_size} uses over 60% of RAM; macOS will swap and steps slow down "
                      "badly as training goes on. Use a smaller --batch-size.")
    val_seq = common.EvalSequence(splits["val"][: args.batch_size * 5], args.batch_size, workers=args.workers)
    model.predict(val_seq, verbose=0)  # warm-up
    start = time.perf_counter()
    model.predict(val_seq, verbose=0)
    t_pred = (time.perf_counter() - start) / len(val_seq)

    steps = math.ceil(args.samples_per_epoch / args.batch_size)
    val_steps = math.ceil(len(splits["val"]) / args.batch_size)
    epoch_a = steps * t_a + val_steps * t_pred
    epoch_b = steps * t_b + val_steps * t_pred
    print(f"   image load+resize: {per_image_load * 1000:.0f} ms/image/thread "
          f"(~{args.batch_size * per_image_load / args.workers:.2f} s/batch across {args.workers} threads)")
    print(f"   stage A step {t_a:.2f}s | stage B step {t_b:.2f}s | inference {t_pred:.2f}s/batch")
    print(f"   epoch = {steps} train steps + {val_steps} val batches -> "
          f"stage A {format_duration(epoch_a)}/epoch, stage B {format_duration(epoch_b)}/epoch")
    full = args.stage_a_epochs * epoch_a + args.stage_b_epochs * epoch_b
    early = args.stage_a_epochs * epoch_a + min(args.stage_b_epochs, 10) * epoch_b
    print(f"\nEstimated training time: {format_duration(full)} worst case "
          f"({args.stage_a_epochs} A + {args.stage_b_epochs} B epochs); "
          f"~{format_duration(early)} if early stopping ends stage B around epoch 10.")
    print("Evaluation (evaluate_v3.py) adds roughly "
          f"{format_duration((len(splits['test']) * 2 + len(splits['test_field_tv']) + len(splits['test_field_bd'])) / args.batch_size * t_pred)}.")
    if args.batch_size * per_image_load / args.workers > 0.7 * t_a:
        print("Note: image loading is close to the stage-A step time and may be the bottleneck -- try --workers 8.")
    print("\nPreflight passed.")


if __name__ == "__main__":
    main()
