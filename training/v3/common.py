"""Shared pieces for the v3 (15-class) retrain: paths, class order, manifest
loading, the exact v2s preprocessing, train-time augmentation, the
10 -> 15 class head surgery, layer-freezing per stage, and metrics.

Backend: Keras 3 runs on PyTorch by default here (KERAS_BACKEND=torch),
because tensorflow-metal isn't installed in either Python env on this Mac
(and has no build for TF 2.21), so TensorFlow can only use the CPU, while
PyTorch's MPS backend drives the Apple GPU. The .keras checkpoints are
backend-agnostic, so the v2s model trained under TensorFlow loads as-is.
Override with KERAS_BACKEND=tensorflow if a TF GPU build is ever available.
"""

from __future__ import annotations

import ast
import csv
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The leaf-grouped split: no field leaf is in two splits. The deployed v3_ext was trained on the older
# per-photo split (datasets/cropguardian_v3), so it has seen some of this dataset's val and test
# leaves: scoring it here gives inflated numbers.
DATASET_ROOT = PROJECT_ROOT / "datasets" / "cropguardian_v3_leaf"
LEAF_SPLIT_PATH = PROJECT_ROOT / "configs" / "leaf_split.csv"
MANIFEST_PATH = DATASET_ROOT / "manifest.csv"
OLD_CHECKPOINT = PROJECT_ROOT / "artifacts" / "cropguardian_v2s_best.keras"  # the 98% PlantVillage model
RUN_DIR = PROJECT_ROOT / "models" / "efficientnetv2_classifier" / "leaf_split" / "v3"
PREDICTOR_PATH = PROJECT_ROOT / "src" / "cropguardian" / "inference" / "predictor.py"

IMG_SIZE = 384
# v2s trained at 32, but on the 24 GB M5 a batch of 32 at 384 px needs ~20 GB of
# MPS memory and swaps (steps slow from ~2 s to 20 s+). 16 uses ~10 GB and runs
# at the same per-image speed (~63 ms/image measured on stage A and B).
BATCH_SIZE = 16

OLD_CLASS_NAMES = [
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
]
NEW_CLASS_NAMES = [
    "Tomato_Leaf_Miner",
    "Tomato_Nutrient_Deficiency",
    "Tomato_Spotted_Wilt_Virus",
    "Tomato_Insect_Damage",
    "Tomato_Cercospora_Leaf_Mold",
]
CLASS_NAMES_V3 = OLD_CLASS_NAMES + NEW_CLASS_NAMES
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES_V3)}

# Layer names in artifacts/cropguardian_v2s_best.keras (see training/train_efficientnetv2s.py).
OLD_OUTPUT_LAYER = "dense_1"        # Dense(10, softmax)
HEAD_FEATURE_LAYER = "dropout_1"    # its input
HEAD_HIDDEN_LAYER = "dense"         # Dense(256, relu)
NEW_OUTPUT_LAYER = "classifier_v3"  # Dense(15, softmax)
BLOCK6_UNITS = "abcdefghijklmno"    # EfficientNetV2-S block6 repeat units

SOURCES = ("plantvillage", "tomato_village", "bangladesh")


def accelerator() -> tuple[str, bool]:
    """(description, is_gpu) for the device Keras will actually compute on."""
    backend = keras.backend.backend()
    if backend == "torch":
        import torch

        device = keras.ops.convert_to_tensor(np.zeros(1, np.float32)).device
        return f"torch {torch.__version__} on {device.type}", device.type in ("mps", "cuda")
    if backend == "tensorflow":
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        return f"tensorflow {tf.__version__}, GPUs: {[g.name for g in gpus] or 'none'}", bool(gpus)
    return backend, False


def check_class_names_match_predictor() -> None:
    """Parses (doesn't import) predictor.py: its CLASS_NAMES must be the 10 v2s names or all 15 v3 names, in this order."""
    tree = ast.parse(PREDICTOR_PATH.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CLASS_NAMES" for t in node.targets):
            names = ast.literal_eval(node.value)
            if names not in (OLD_CLASS_NAMES, CLASS_NAMES_V3):
                raise SystemExit(f"predictor.py CLASS_NAMES match neither the v2s nor the v3 class order:\n{names}")
            return
    raise SystemExit(f"CLASS_NAMES not found in {PREDICTOR_PATH}")


# ---------------------------------------------------------------- data

def load_manifest(split: str, source: str | None = None, augmented: bool | None = None) -> list[dict]:
    with open(MANIFEST_PATH, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split and not r.get("removed")]
    if source is not None:
        rows = [r for r in rows if r["source_dataset"] == source]
    if augmented is not None:
        rows = [r for r in rows if (r["augmented"] == "yes") == augmented]
    for r in rows:
        r["path"] = PROJECT_ROOT / r["new_path"]
        r["label"] = CLASS_INDEX[r["class"]]
    return rows


def leaves_in_several_splits() -> list[str]:
    """Physical field leaves that the manifest puts in more than one of train / val / test."""
    with open(LEAF_SPLIT_PATH, newline="") as f:
        leaf_of = {r["original_path"]: r["leaf"] for r in csv.DictReader(f)}
    splits: dict[str, set] = {}
    for split in ("train", "val", "test"):
        for r in load_manifest(split):
            if r["source_dataset"] != "plantvillage":
                splits.setdefault(leaf_of[r["original_path"]], set()).add(split)
    return sorted(leaf for leaf, found in splits.items() if len(found) > 1)


def load_image(path: Path) -> np.ndarray:
    """Same preprocessing as train_efficientnetv2s.py: image_dataset_from_directory
    decodes RGB (ignoring EXIF orientation) and squashes to 384x384 with
    bilinear, no antialiasing (cv2 INTER_LINEAR matches tf.image.resize's
    half-pixel bilinear); efficientnet_v2.preprocess_input is the identity,
    so the model gets float32 pixels in [0, 255] and rescales internally."""
    data = np.fromfile(path, np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        raise ValueError(f"Could not decode {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Resize in float32: cv2 would round a uint8 resize, tf.image.resize doesn't.
    return cv2.resize(rgb.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light train-time augmentation: flips, +/-15 deg rotation, mild colour jitter (no hue shift)."""
    if rng.random() < 0.5:
        image = image[:, ::-1]
    if rng.random() < 0.5:
        image = image[::-1]
    centre = (IMG_SIZE / 2 - 0.5, IMG_SIZE / 2 - 0.5)
    rotation = cv2.getRotationMatrix2D(centre, float(rng.uniform(-15, 15)), 1.0)
    image = cv2.warpAffine(np.ascontiguousarray(image), rotation, (IMG_SIZE, IMG_SIZE),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    image = image * rng.uniform(0.9, 1.1)                                    # brightness
    mean = image.mean()
    image = (image - mean) * rng.uniform(0.9, 1.1) + mean                    # contrast
    grey = image.mean(axis=2, keepdims=True)
    image = grey + (image - grey) * rng.uniform(0.9, 1.1)                    # saturation
    return np.clip(image, 0, 255).astype(np.float32)


PLAIN_BACKGROUNDS = [
    (96, 70, 48), (120, 92, 64), (78, 58, 42),       # soil
    (46, 78, 34), (64, 98, 44), (34, 60, 28),        # foliage
    (150, 150, 150), (175, 172, 168),                # PlantVillage-like grey
]


def _segment_leaf(arr: np.ndarray) -> np.ndarray | None:
    """GrabCut (rect init, 4% margin) on a 192 px copy -> feathered float alpha, or None if implausible."""
    h, w = arr.shape[:2]
    small = cv2.resize(arr, (192, 192), interpolation=cv2.INTER_AREA)
    mask = np.zeros((192, 192), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, (8, 8, 176, 176), bgd, fgd, 3,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    fg = np.where(labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)
    if not 0.10 <= fg.mean() / 255 <= 0.92:
        return None
    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(fg, (0, 0), sigmaX=2.0).astype(np.float32)[..., None] / 255


def field_healthy_augment(image: np.ndarray, rng: np.random.Generator, backgrounds: list[Path]) -> np.ndarray:
    """Extra on-the-fly augmentation for Tomato-Village Healthy (float32 384x384 in, same out):
    background swap (60%: blurred crop of another TV train image, or plain soil/foliage/grey),
    lighting (brightness + gamma), colour temperature, and a soft shadow (40%)."""
    arr = np.clip(image, 0, 255).astype(np.uint8)
    if rng.random() < 0.6 and (alpha := _segment_leaf(arr)) is not None:
        h, w = arr.shape[:2]
        if rng.random() < 0.6:
            src = load_image(backgrounds[rng.integers(len(backgrounds))])
            crop = rng.uniform(0.4, 0.75)
            ch, cw = int(h * crop), int(w * crop)
            y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
            bg = cv2.resize(src[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
            bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=rng.uniform(2.0, 5.0))
        else:
            colour = np.array(PLAIN_BACKGROUNDS[rng.integers(len(PLAIN_BACKGROUNDS))], np.float32)
            bg = colour * (1 + rng.normal(0, 0.06, (h, w, 1)).astype(np.float32))
            bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=3.0)
        arr = alpha * arr.astype(np.float32) + (1 - alpha) * bg
    x = np.asarray(arr, np.float32) * rng.uniform(0.7, 1.3)                       # brightness
    x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** rng.uniform(0.75, 1.35)           # gamma / exposure
    t = rng.uniform(-1, 1)                                                         # colour temperature
    x[..., 0] *= 1 + 0.12 * t
    x[..., 2] *= 1 - 0.12 * t
    if rng.random() < 0.4:                                                         # soft shadow
        shadow = np.zeros(x.shape[:2], np.float32)
        centre = (int(rng.integers(0, IMG_SIZE)), int(rng.integers(0, IMG_SIZE)))
        axes = (int(IMG_SIZE * rng.uniform(0.2, 0.6)), int(IMG_SIZE * rng.uniform(0.15, 0.45)))
        cv2.ellipse(shadow, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=IMG_SIZE * 0.1)
        x *= 1 - rng.uniform(0.25, 0.5) * shadow[..., None]
    return np.clip(x, 0, 255).astype(np.float32)


def is_tv_healthy(row: dict) -> bool:
    return row["source_dataset"] == "tomato_village" and row["class"] == "Tomato_healthy"


class TrainSequence(keras.utils.PyDataset):
    """Balanced sampling with replacement: every class gets equal probability
    mass (inverse class frequency). Within a class, either
      - field_share=None: Tomato-Village/Bangladesh images are `field_weight`
        times as likely as PlantVillage ones (the original v3 run), or
      - field_share=s: field images get a fixed share s of that class's draws
        and PlantVillage 1-s (classes with only one kind use it for 100%).
    `healthy_backgrounds` turns on field_healthy_augment for Tomato-Village
    Healthy images. Call set_epoch() before each epoch; sampling and
    augmentation are seeded by (seed, epoch, batch)."""

    def __init__(self, rows: list[dict], batch_size: int, samples_per_epoch: int,
                 field_weight: float = 2.0, seed: int = SEED, workers: int = 6,
                 field_share: float | None = None, healthy_backgrounds: list[Path] | None = None):
        super().__init__(workers=workers, use_multiprocessing=False, max_queue_size=12)
        self.rows = rows
        self.batch_size = batch_size
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.healthy_backgrounds = healthy_backgrounds
        is_field = np.array([r["source_dataset"] != "plantvillage" for r in rows])
        labels = np.array([r["label"] for r in rows])
        weights = np.zeros(len(rows))
        for label in np.unique(labels):
            in_class = labels == label
            field, plantvillage = in_class & is_field, in_class & ~is_field
            if field_share is not None and field.any() and plantvillage.any():
                weights[field] = field_share / field.sum()
                weights[plantvillage] = (1 - field_share) / plantvillage.sum()
            elif field_share is not None:
                weights[in_class] = 1 / in_class.sum()
            else:
                factor = np.where(is_field[in_class], field_weight, 1.0)
                weights[in_class] = factor / factor.sum()
        self.probabilities = weights / weights.sum()
        self.set_epoch(0)

    def field_share_by_class(self) -> dict[str, float]:
        share, total = np.zeros(len(CLASS_NAMES_V3)), np.zeros(len(CLASS_NAMES_V3))
        for r, p in zip(self.rows, self.probabilities):
            total[r["label"]] += p
            share[r["label"]] += p * (r["source_dataset"] != "plantvillage")
        return {name: float(s / t) for name, s, t in zip(CLASS_NAMES_V3, share, total) if t}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        rng = np.random.default_rng([self.seed, epoch])
        self.order = rng.choice(len(self.rows), size=self.samples_per_epoch, p=self.probabilities)

    def expected_class_share(self) -> dict[str, float]:
        share = np.zeros(len(CLASS_NAMES_V3))
        for r, p in zip(self.rows, self.probabilities):
            share[r["label"]] += p
        return {name: float(s) for name, s in zip(CLASS_NAMES_V3, share)}

    def __len__(self) -> int:
        return math.ceil(self.samples_per_epoch / self.batch_size)

    def __getitem__(self, index: int):
        rng = np.random.default_rng([self.seed, self.epoch, index])
        batch = self.order[index * self.batch_size:(index + 1) * self.batch_size]
        images = []
        for i in batch:
            image = load_image(self.rows[i]["path"])
            if self.healthy_backgrounds and is_tv_healthy(self.rows[i]):
                image = field_healthy_augment(image, rng, self.healthy_backgrounds)
            images.append(augment(image, rng))
        images = np.stack(images)
        labels = np.array([self.rows[i]["label"] for i in batch], np.int32)
        return images, labels


class EvalSequence(keras.utils.PyDataset):
    """Ordered, un-augmented batches (images only) for predict()."""

    def __init__(self, rows: list[dict], batch_size: int = BATCH_SIZE, workers: int = 6):
        super().__init__(workers=workers, use_multiprocessing=False, max_queue_size=12)
        self.rows = rows
        self.batch_size = batch_size

    def __len__(self) -> int:
        return math.ceil(len(self.rows) / self.batch_size)

    def __getitem__(self, index: int):
        batch = self.rows[index * self.batch_size:(index + 1) * self.batch_size]
        return (np.stack([load_image(r["path"]) for r in batch]),)


# ---------------------------------------------------------------- model

def build_v3_model(old_checkpoint: Path = OLD_CHECKPOINT) -> keras.Model:
    """Loads the v2s model and swaps Dense(10) for Dense(15): indices 0-9 get
    the old weights/biases verbatim (so their logits are unchanged), 10-14
    get fresh Glorot weights and the mean old bias."""
    old = keras.models.load_model(old_checkpoint, compile=False)
    old_output = old.get_layer(OLD_OUTPUT_LAYER)
    if old_output.units != len(OLD_CLASS_NAMES):
        raise SystemExit(f"{OLD_OUTPUT_LAYER} has {old_output.units} units, expected {len(OLD_CLASS_NAMES)}")
    classifier = keras.layers.Dense(len(CLASS_NAMES_V3), activation="softmax", name=NEW_OUTPUT_LAYER)
    outputs = classifier(old.get_layer(HEAD_FEATURE_LAYER).output)
    model = keras.Model(old.inputs, outputs, name="cropguardian_v3")

    old_w, old_b = old_output.get_weights()
    new_w, new_b = classifier.get_weights()
    new_w[:, :len(OLD_CLASS_NAMES)] = old_w
    new_b[:len(OLD_CLASS_NAMES)] = old_b
    new_b[len(OLD_CLASS_NAMES):] = old_b.mean()
    classifier.set_weights([new_w, new_b])
    return model


def set_stage_trainable(model: keras.Model, stage: str, unfreeze_units: int = 3) -> list[str]:
    """Stage A: only the new output layer. Stage B: the last `unfreeze_units`
    block6 repeat units + top_conv + the head's Dense layers. BatchNorm
    layers always stay frozen, which in Keras 3 also runs them in inference
    mode (moving statistics untouched)."""
    for layer in model.layers:
        layer.trainable = False
    if stage == "A":
        trainable_names = {NEW_OUTPUT_LAYER}
        prefixes = ()
    else:
        trainable_names = {NEW_OUTPUT_LAYER, HEAD_HIDDEN_LAYER, "top_conv"}
        prefixes = tuple(f"block6{u}_" for u in BLOCK6_UNITS[-unfreeze_units:])
    unfrozen = []
    for layer in model.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            continue
        if layer.name in trainable_names or (prefixes and layer.name.startswith(prefixes)):
            layer.trainable = True
            if layer.weights:
                unfrozen.append(layer.name)
    return unfrozen


def count_params(weights) -> int:
    return int(sum(np.prod(w.shape) for w in weights))


# ---------------------------------------------------------------- metrics

def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int = len(CLASS_NAMES_V3)) -> np.ndarray:
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_metrics(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return precision, recall, f1, support


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n: int = len(CLASS_NAMES_V3)) -> float:
    """Macro F1 over the classes present in y_true (predictions into absent classes still cost recall)."""
    _, _, f1, support = per_class_metrics(confusion(y_true, y_pred, n))
    return float(f1[support > 0].mean()) if (support > 0).any() else 0.0


FIELD_SCORE_WEIGHTS = {"tomato_village": 0.7, "bangladesh": 0.3}


def field_scores(rows: list[dict], y_pred: np.ndarray) -> dict[str, float]:
    """Macro F1 on the Tomato-Village and Bangladesh rows (each over its own
    classes present) and field_score = 0.7 * TV + 0.3 * BD. Meant for val rows
    only -- never select on test."""
    y_true = np.array([r["label"] for r in rows])
    scores = {}
    for source in FIELD_SCORE_WEIGHTS:
        mask = np.array([r["source_dataset"] == source for r in rows])
        scores[source] = macro_f1(y_true[mask], y_pred[mask])
    scores["field_score"] = sum(w * scores[s] for s, w in FIELD_SCORE_WEIGHTS.items())
    return scores


def format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"
