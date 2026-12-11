#!/usr/bin/env python3
"""Exports a trained CropGuardian classifier (.keras) to the two files the app
runs on: a TFLite backbone (input -> last conv feature map) and the classifier
head's weights as .npz (see src/cropguardian/inference/predictor.py).

Works for any model with the v2s layout: EfficientNetV2-S -> top_activation ->
GAP -> BatchNorm -> Dense(256, relu) -> Dense(n_classes, softmax). After
exporting, it compares the exported pair with the Keras model on real images
and fails if they disagree. Never overwrites existing files without --force.

Usage (from the project root):
    .venv/bin/python tools/export_tflite.py \\
        --model models/efficientnetv2_classifier/v3_ext/model_v3_ext.keras --name cropguardian_v3_ext
writes artifacts/<name>_backbone.tflite and artifacts/<name>_head.npz. To put
the result into use, start the API with CROPGUARDIAN_MODEL=<name>, or change
DEFAULT_MODEL_NAME (and CLASS_NAMES, if the classes changed) in predictor.py.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"  # the TFLite converter needs the TF backend
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONV_LAYER = "top_activation"
MAX_PROB_DIFF = 1e-3
DEFAULT_CHECK_DIR = PROJECT_ROOT / "datasets" / "cropguardian_v3" / "val"


def head_weights(model: keras.Model) -> dict[str, np.ndarray]:
    after = model.layers[[layer.name for layer in model.layers].index(CONV_LAYER) + 1:]
    norms = [layer for layer in after if isinstance(layer, keras.layers.BatchNormalization)]
    dense = [layer for layer in after if isinstance(layer, keras.layers.Dense)]
    if len(norms) != 1 or len(dense) != 2:
        raise SystemExit(f"Unexpected head after {CONV_LAYER}: {[layer.name for layer in after]}")
    gamma, beta, mean, var = norms[0].get_weights()
    (w1, b1), (w2, b2) = dense[0].get_weights(), dense[1].get_weights()
    return {"bn_gamma": gamma, "bn_beta": beta, "bn_mean": mean, "bn_var": var,
            "bn_eps": np.array(norms[0].epsilon), "w1": w1, "b1": b1, "w2": w2, "b2": b2}


def head_forward(conv: np.ndarray, w: dict[str, np.ndarray]) -> np.ndarray:
    """Same maths as predictor.HeadWeights.forward()."""
    x = w["bn_gamma"] * (conv.mean(axis=(0, 1)) - w["bn_mean"]) / np.sqrt(w["bn_var"] + w["bn_eps"]) + w["bn_beta"]
    z = np.maximum(x @ w["w1"] + w["b1"], 0) @ w["w2"] + w["b2"]
    e = np.exp(z - z.max())
    return e / e.sum()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--name", required=True, help="output prefix in artifacts/")
    p.add_argument("--check-dir", type=Path, default=DEFAULT_CHECK_DIR)
    p.add_argument("--check-images", type=int, default=45)
    p.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = p.parse_args()

    backbone_path = PROJECT_ROOT / "artifacts" / f"{args.name}_backbone.tflite"
    head_path = PROJECT_ROOT / "artifacts" / f"{args.name}_head.npz"
    existing = [str(f) for f in (backbone_path, head_path) if f.exists()]
    if existing and not args.force:
        raise SystemExit(f"Already exists (use --force to overwrite): {existing}")

    model = keras.models.load_model(args.model, compile=False)
    weights = head_weights(model)
    size = model.input_shape[1]
    backbone = keras.Model(model.inputs, model.get_layer(CONV_LAYER).output)

    # Not from_concrete_functions(): with Keras 3 that drops the weights and the result returns NaN.
    tflite = tf.lite.TFLiteConverter.from_keras_model(backbone).convert()

    files = sorted(args.check_dir.rglob("*.jpg"))
    files = files[::max(1, len(files) // args.check_images)][:args.check_images]
    if not files:
        raise SystemExit(f"No .jpg images to check the export with in {args.check_dir}")
    interpreter = tf.lite.Interpreter(model_content=tflite)
    interpreter.allocate_tensors()
    inp, out = interpreter.get_input_details()[0]["index"], interpreter.get_output_details()[0]["index"]
    worst, disagree = 0.0, 0
    for f in files:
        with Image.open(f) as im:
            x = np.asarray(im.convert("RGB").resize((size, size)), np.float32)[None]
        interpreter.set_tensor(inp, x)
        interpreter.invoke()
        exported = head_forward(interpreter.get_tensor(out)[0], weights)
        original = np.asarray(model(x, training=False))[0]
        if not np.isfinite(exported).all():
            raise SystemExit(f"FAIL: the exported model returns non-finite values on {f}; nothing written")
        worst = max(worst, float(np.abs(exported - original).max()))
        disagree += int(exported.argmax() != original.argmax())
    print(f"Checked {len(files)} images: max probability difference {worst:.2e}, top-1 disagreements {disagree}")
    if disagree or worst > MAX_PROB_DIFF:
        raise SystemExit("FAIL: the export does not reproduce the Keras model; nothing written")

    backbone_path.write_bytes(tflite)
    np.savez(head_path, **weights)
    print(f"Wrote {backbone_path} ({len(tflite) / 1e6:.1f} MB) and {head_path} ({weights['w2'].shape[1]} classes)")


if __name__ == "__main__":
    main()
