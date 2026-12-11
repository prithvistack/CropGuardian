"""Data, sampling and selection logic of training/v3/train_v3_crop.py. No training, model or dataset."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("keras")
pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training" / "v3"))
import train_v3_crop as tc  # noqa: E402

LEAF_MINER = tc.CLASS_INDEX["Tomato_Leaf_Miner"]
LATE = tc.CLASS_INDEX["Tomato_Late_blight"]


def row(label, source, path=None, name="x.png"):
    return {"label": label, "class": tc.CLASS_NAMES_V3[label], "source_dataset": source, "augmented": "no",
            "path": path, "new_path": name}


def test_sampling_boosts_healthy_and_gives_tv_its_share() -> None:
    rows = ([row(tc.HEALTHY, "plantvillage")] * 50 + [row(tc.HEALTHY, "bangladesh")] * 5
            + [row(tc.HEALTHY, "tomato_village")] * 10 + [row(LEAF_MINER, "tomato_village")] * 30
            + [row(LATE, "plantvillage")] * 40 + [row(LATE, "tomato_village")] * 8)
    p = tc.sampling_probabilities(rows, healthy_boost=1.5, tv_healthy_share=0.6)
    mass = lambda f: sum(x for r, x in zip(rows, p) if f(r))  # noqa: E731
    healthy, miner, late = (mass(lambda r, c=c: r["label"] == c) for c in (tc.HEALTHY, LEAF_MINER, LATE))
    assert p.sum() == pytest.approx(1)
    assert healthy == pytest.approx(1.5 * miner) and miner == pytest.approx(late)
    assert mass(lambda r: r["label"] == tc.HEALTHY and tc.is_tv(r)) == pytest.approx(0.6 * healthy)
    assert mass(lambda r: r["label"] == LATE and tc.is_tv(r)) == pytest.approx(0.5 * late)


def test_crop_matches_box_and_jitter_stays_inside(tmp_path) -> None:
    image = np.zeros((100, 200, 3), np.uint8)
    image[20:80, 50:150] = (10, 200, 30)
    path = tmp_path / "leaf %02d.png"  # dataset names contain a literal %02d
    Image.fromarray(image).save(path)
    crop = tc.load_crop(path, (50, 20, 150, 80))
    assert crop.shape == (tc.IMG_SIZE, tc.IMG_SIZE, 3) and np.allclose(crop, (10, 200, 30))
    rng = np.random.default_rng(0)
    for _ in range(200):
        x1, y1, x2, y2 = tc.jitter_box((0, 0, 200, 100), 200, 100, rng)
        assert 0 <= x1 < x2 <= 200 and 0 <= y1 < y2 <= 100


def test_sequences_build_batches_with_and_without_a_box(tmp_path) -> None:
    rng = np.random.default_rng(1)
    rows, boxes = [], {}
    for i, (label, source) in enumerate([(tc.HEALTHY, "tomato_village"), (LEAF_MINER, "tomato_village"),
                                         (LATE, "plantvillage")]):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (120, 160, 3), np.uint8)).save(path)
        rows.append(row(label, source, path, path.name))
    boxes = {"0.png": [10, 10, 100, 100], "1.png": None}
    args = SimpleNamespace(batch_size=4, samples_per_epoch=12, workers=1, crop_prob=0.75, tv_augment_prob=1.0,
                           healthy_boost=1.5, tv_healthy_share=0.6)
    seq = tc.CropTrainSequence(rows, boxes, args)
    images, labels = seq[0]
    assert images.shape == (4, tc.IMG_SIZE, tc.IMG_SIZE, 3) and images.dtype == np.float32 and labels.shape == (4,)
    assert np.array_equal(images, seq[0][0])  # reproducible per (seed, epoch, batch)
    assert tc.CropEvalSequence(rows, boxes, 4, 1)[0][0].shape[0] == 3


def test_an_epoch_that_calls_more_blight_healthy_is_not_best() -> None:
    baseline = {"blight_as_healthy": 2}
    assert tc.is_improvement({"score": 0.9, "blight_as_healthy": 3}, 0.8, baseline)
    assert not tc.is_improvement({"score": 0.9, "blight_as_healthy": 4}, 0.8, baseline)
    assert not tc.is_improvement({"score": 0.8, "blight_as_healthy": 0}, 0.8, baseline)


def test_val_metrics_count_healthy_recall_on_tv_only() -> None:
    rows = [row(tc.HEALTHY, "tomato_village")] * 2 + [row(LATE, "tomato_village"), row(tc.HEALTHY, "bangladesh")]
    m = tc.val_metrics(rows, np.array([tc.HEALTHY, LEAF_MINER, tc.HEALTHY, tc.HEALTHY]))
    assert m["tv_crop_healthy_recall"] == 0.5 and m["tv_healthy_n"] == 2
    assert m["blight_as_healthy"] == 1 and m["bd_macro_f1"] == 1.0


class FakeModel:
    """Stands in for the network, so the whole training loop runs without training."""

    trainable_weights: list = []

    def __init__(self, labels, accuracies):
        self.optimizer, self.labels, self.accuracies, self.epoch = SimpleNamespace(learning_rate=0), labels, accuracies, 0

    def fit(self, seq, **kwargs):
        assert seq[0][0].shape[1:] == (tc.IMG_SIZE, tc.IMG_SIZE, 3)
        self.epoch += 1
        return SimpleNamespace(history={"loss": [0.5]})

    def predict(self, seq, **kwargs):
        right = round(self.accuracies[self.epoch] * len(self.labels))
        pred = [label if i < right else LEAF_MINER for i, label in enumerate(self.labels)]
        return np.eye(len(tc.CLASS_NAMES_V3))[pred]

    def save(self, path):
        Path(path).write_text(f"epoch {self.epoch}")


def test_training_loop_keeps_the_best_epoch_stops_early_and_resumes(tmp_path, monkeypatch) -> None:
    rows = []
    for i, (label, source) in enumerate([(tc.HEALTHY, "tomato_village"), (LATE, "tomato_village"),
                                         (LATE, "bangladesh"), (tc.HEALTHY, "plantvillage")]):
        path = tmp_path / f"{i}.png"
        Image.fromarray(np.full((60, 60, 3), 90, np.uint8)).save(path)
        rows.append(row(label, source, path, path.name))
    source_ckpt = tmp_path / "source.keras"
    source_ckpt.write_text("start")
    model = FakeModel([r["label"] for r in rows], [0.25, 0.5, 1.0, 0.5, 0.5, 0.5])
    monkeypatch.setattr(tc, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tc, "SOURCE_CKPT", source_ckpt)
    monkeypatch.setattr(tc, "CROP_DIR", tmp_path / "v3_crop")
    monkeypatch.setattr(tc.common, "load_manifest", lambda split: [dict(r) for r in rows])
    monkeypatch.setattr(tc, "load_boxes", lambda _: {"0.png": [5, 5, 50, 50], "1.png": None})
    monkeypatch.setattr(tc.keras.models, "load_model", lambda *a, **k: model)
    command = ["x", "--samples-per-epoch", "4", "--batch-size", "4", "--workers", "1", "--patience", "2"]

    monkeypatch.setattr(sys, "argv", [*command, "--epochs", "9"])
    real_fit = model.fit
    monkeypatch.setattr(model, "fit", lambda *a, **k: real_fit(*a, **k) if model.epoch < 1 else 1 / 0)
    with pytest.raises(ZeroDivisionError):  # interrupted in epoch 2
        tc.main()
    monkeypatch.setattr(model, "fit", real_fit)
    monkeypatch.setattr(sys, "argv", ["x", "--resume", "--workers", "1"])
    tc.main()

    state = tc.json.loads((tmp_path / "v3_crop" / "state.json").read_text())
    assert state["finished"] and state["best_epoch"] == 2 and state["epoch"] == 4  # patience 2
    assert (tmp_path / "v3_crop" / "model_v3_crop.keras").read_text() == "epoch 2"
    with pytest.raises(SystemExit):  # never overwrites a run
        monkeypatch.setattr(sys, "argv", command)
        tc.main()


def test_new_runs_never_write_into_the_deployed_models_folder() -> None:
    import compare_to_deployed

    deployed = compare_to_deployed.DEPLOYED.parent
    for folder in (tc.common.RUN_DIR, tc.EXT_DIR, tc.CROP_DIR):
        assert folder != deployed and deployed not in folder.parents and folder.parent.name == "leaf_split"


def test_comparison_table_counts_each_model_separately() -> None:
    import compare_to_deployed

    rows = [row(tc.HEALTHY, "tomato_village"), row(LATE, "tomato_village"), row(LATE, "plantvillage")]
    lines = "\n".join(compare_to_deployed.table(rows, np.array([LEAF_MINER, LATE, LATE]),
                                                np.array([tc.HEALTHY, tc.HEALTHY, LATE])))
    assert "Healthy recognised" in lines
    healthy = next(line for line in lines.splitlines() if "Healthy recognised" in line).split()
    missed = next(line for line in lines.splitlines() if "called healthy" in line).split()
    assert healthy[-2:] == ["0.0%", "100.0%"] and missed[-2:] == ["0.0%", "100.0%"]
