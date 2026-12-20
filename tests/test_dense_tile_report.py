"""Tests for leakage-free cross-order checks in the private K72 study."""
import numpy as np
import pytest

from lookwhere.dense_budget import grid
from lookwhere.dense_tile_contract import TILE
from lookwhere.dense_tile_report import chronology, invariant, offsets


def test_offsets():
    g = grid(72)
    d = np.zeros((2, 72), dtype="int64")
    d[0, [0, 36]] = 1
    d[1, 12] = -37
    shifts = np.roll(d, 36, axis=1)
    arms = {}
    for name in ("teacher", "soft"):
        arms[name] = {"sites": g + d}
        arms[name + "_shift"] = {"sites": g + shifts}
    assert offsets(arms)["soft"] == {"cells": 144, "moved": 3, "shift_same": 142}
    arms["teacher_shift"]["sites"][1] = g + d[1]
    with pytest.raises(ValueError, match="offset"):
        offsets(arms)


def test_per_recipient_invariance():
    rows = {k: dict(sites=np.array([[1, 2], [2, 3]]), hits=np.array([2, 2]), targets=np.array([3, 4]))
            for k in ("teacher", "teacher_shift", "matched", "grid")}
    ref = invariant(["a", "b"], ["one", "two"], rows)
    shuffled = {k: {v: a[::-1].copy() for v, a in p.items()} for k, p in rows.items()}
    assert ref == invariant(["b", "a"], ["two", "one"], shuffled)
    shuffled["teacher"]["sites"] = rows["teacher"]["sites"]
    assert ref != invariant(["b", "a"], ["two", "one"], shuffled)


def test_order_and_no_overlap():
    study = {42: {"order": TILE.arms}, 43: {"order": TILE.arms[::-1]}}
    spans = {42: {"smoke": (0, 1)}, 43: {"smoke": (1.1, 2)}}
    for seed in study:
        for i, name in enumerate(study[seed]["order"]):
            t = (seed - 42) * 14 + i * 2 + 3
            spans[seed][name] = (t, t+1)
    chronology(study, spans)
    spans[43]["grid"] = spans[43]["matched"]
    with pytest.raises(ValueError, match="overlap"):
        chronology(study, spans)
