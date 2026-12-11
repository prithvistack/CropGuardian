"""Leaf grouping and split assignment. Reads configs/leaf_split.csv, not the photos."""

from __future__ import annotations

import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import make_leaf_split as ls  # noqa: E402


def test_connected_groups_chains() -> None:
    groups = ls.connected(5, [(0, 1), (1, 2), (3, 4)])
    assert groups[0] == groups[1] == groups[2] != groups[3] == groups[4]


def test_names_with_percent_and_copy_suffixes_are_read() -> None:
    assert ls.bd_leaf("Tomato_Late_blight", "a/IMG_4131_%02d.jpg") == ls.bd_leaf("Tomato_Late_blight", "a/IMG_5600_%02d.jpg")
    with pytest.raises(SystemExit):
        ls.bd_leaf("Tomato_Late_blight", "a/IMG_1.jpg")
    assert ls.tv_time("x/IMG20220323181901.jpg")[1] is False
    assert ls.tv_time("x/IMG20220323181901_2.jpg") == (ls.tv_time("x/IMG20220323181901.jpg")[0], True)


def test_whole_leaves_are_assigned_and_big_ones_stay_in_train() -> None:
    leaves = {i: 2 for i in range(50)} | {99: 40}
    split = ls.assign_tv(leaves, random.Random(0))
    assert split[99] == "train" and set(split.values()) == {"train", "val", "test"}
    assert sorted(ls.assign_bd(3, random.Random(0))) == ["test", "train", "val"]
    assert ls.assign_bd(1, random.Random(0)) == ["train"]


def test_the_saved_split_has_no_leaf_in_two_splits_and_no_copies_held_out() -> None:
    splits = defaultdict(set)
    with open(ls.OUTPUT, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "unused":
                splits[r["leaf"]].add(r["split"])
            if r["source_dataset"] == "tomato_village" and r["split"] in ("val", "test"):
                assert not ls.tv_time(r["original_path"])[1]
    assert splits and all(len(s) == 1 for s in splits.values())
