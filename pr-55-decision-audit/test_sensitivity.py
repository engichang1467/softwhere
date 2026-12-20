"""Synthetic PR55 checks. No files, observed arrays or model imports."""

import json
from itertools import product

import numpy as np
import pytest

from sensitivity import analyze


NAMES = ("live_replay", "live_exchange", "replay", "exchange", "control", "grid", "lookwhere", "frozen")
LIVE = "live_replay-live_exchange"
WEIGHTS = {
    LIVE: {"live_replay": 1, "live_exchange": -1},
    "interaction": {"live_replay": 1, "live_exchange": -1, "replay": -1, "exchange": 1},
    "live_replay-grid": {"live_replay": 1, "grid": -1},
    "live_replay-frozen": {"live_replay": 1, "frozen": -1},
}


def _arm(truth, prediction):
    # Make physically consistent counts from tiny synthetic segmentations.
    def hist(row):
        return np.bincount(row, minlength=150)

    i = np.array([hist(x[x == y]) for x, y in zip(truth, prediction, strict=True)])
    u = np.array([hist(x) + hist(y) for x, y in zip(truth, prediction, strict=True)]) - i
    return dict(intersection=i, union=u, pixels=np.full(len(i), truth.shape[1]),
                correct=i.sum(1), hits=np.zeros(len(i), int), targets=np.ones(len(i), int))


def _rare():
    truth = np.array([[0, 0], [0, 0], [1, 1]])
    left = _arm(truth, np.zeros_like(truth))
    right = _arm(truth, np.array([[0, 0], [2, 2], [1, 1]]))
    arms = {k: _arm(truth, truth) for k in NAMES}
    arms.update(live_replay=left, live_exchange=right, replay=right, exchange=left)
    return arms, ["hidden-group", "hidden-group", "another-group"]


def _random_panel():
    rng = np.random.default_rng(732)
    scenes = ["x", "y", "x", "z", "y", "s", "y"]
    # All 150 classes are represented, with unequal union sizes across the arms.
    truth = np.column_stack((np.tile(np.arange(150), (7, 1)), rng.integers(0, 90, (7, 170))))
    arms = {}
    for j, name in enumerate(NAMES):
        pred = np.where(rng.random(truth.shape) < (.12 + .04*j), rng.integers(0, 150, truth.shape), truth)
        arms[name] = _arm(truth, pred)
    return arms, scenes


def _direct(arms, weights, rows, omit=None):
    """Re-pool from selected input rows. Never subtract a group from previous totals."""
    value = 0.
    for name, weight in weights.items():
        counts = arms[name]
        i = counts["intersection"][rows].sum(axis=0)
        u = counts["union"][rows].sum(axis=0)
        keep = u > 0
        if omit is not None:
            keep[omit] = False
        value += weight * 100 * np.mean(i[keep] / u[keep])
    return value


def _check_range(row, expected, base):
    assert row["evaluated"] == len(expected) and row["undefined"] == 0
    assert row["min_pp"] == pytest.approx(min(expected), abs=1e-12)
    assert row["max_pp"] == pytest.approx(max(expected), abs=1e-12)
    assert row["max_abs_change_pp"] == pytest.approx(max(abs(v-base) for v in expected), abs=1e-12)
    pos, neg = sum(v > 1.e-12 for v in expected), sum(v < -1.e-12 for v in expected)
    assert (row["positive"], row["negative"], row["ties"]) == (pos, neg, len(expected)-pos-neg)
    assert row["sign_changes"] == (neg if base > 1.e-12 else pos if base < -1.e-12 else 0)


def test_prediction_only_class_and_recomputed_omission_denominators():
    arms, scenes = _rare()
    result = analyze(arms, scenes)
    assert result["population"]["present_classes"]["live_replay"] == 2
    assert result["population"]["present_classes"]["live_exchange"] == 3
    assert result["miou_pct"]["live_replay"] == pytest.approx(100/3)
    assert result["miou_pct"]["live_exchange"] == 50.
    live = result["contrasts"][LIVE]
    assert live["delta_pp"] == pytest.approx(-100/6)
    assert live["composition"]["positive_pp"] == pytest.approx(100/6)
    assert live["composition"]["negative_pp"] == pytest.approx(-100/3)
    assert live["composition"]["ties"] == 148
    # Dropping classes 0, 1, 2 and any of the 147 absent classes.
    _check_range(live["leave_one_class"], [-50., 125/3, -125/3] + [-100/6]*147, -100/6)
    assert live["leave_one_class"]["sign_changes"] == 1
    # Initial-label advantage is deliberately reversed. Frozen head is perfect.
    assert result["contrasts"]["interaction"]["delta_pp"] == pytest.approx(-100/3)
    assert result["contrasts"]["live_replay-frozen"]["delta_pp"] == pytest.approx(-200/3)


def test_repeated_rows_omitted_together_and_every_representative_checked():
    arms, scenes = _rare()
    result = analyze(arms, scenes)
    pop = result["population"]
    assert (pop["images"], pop["scenes"], pop["linked_images"], pop["linked_scenes"]) == (3, 2, 2, 1)
    live = result["contrasts"][LIVE]
    _check_range(live["leave_one_scene"], [-100., 75.], -100/6)
    _check_range(live["one_per_scene"], [-75., -25/3], -100/6)
    assert live["drop_linked"]["delta_pp"] == -100.
    assert live["drop_linked"]["change_pp"] == pytest.approx(-500/6)
    assert live["drop_linked"]["sign_change"] is False


def test_every_deletion_and_stratum_against_direct_recalculation():
    arms, scenes = _random_panel()
    out = analyze(arms, scenes)
    assert set(out["contrasts"]) == set(WEIGHTS)
    rows = np.arange(len(scenes))
    groups = [[i for i, scene in enumerate(scenes) if scene == k] for k in sorted(set(scenes))]
    support = sum(a["union"].sum(0) for a in arms.values()) / 8.
    order = sorted(range(150), key=lambda c: (support[c], c))
    assert len(out["support"]) == 5
    for name, weights in WEIGHTS.items():
        result = out["contrasts"][name]
        full = _direct(arms, weights, rows)
        assert result["delta_pp"] == pytest.approx(full, abs=1.e-12)
        by_class = [_direct(arms, weights, rows, c) for c in range(150)]
        by_scene = [_direct(arms, weights, np.setdiff1d(rows, g)) for g in groups]
        one_each = [_direct(arms, weights, list(idx)) for idx in product(*groups)]
        _check_range(result["leave_one_class"], by_class, full)
        _check_range(result["leave_one_scene"], by_scene, full)
        _check_range(result["one_per_scene"], one_each, full)
        singletons = _direct(arms, weights, [g[0] for g in groups if len(g) == 1])
        assert result["drop_linked"]["delta_pp"] == pytest.approx(singletons, abs=1e-12)
        assert result["drop_linked"]["change_pp"] == pytest.approx(singletons-full, abs=1e-12)
        # When all unions are positive, omission reconstructs each class contribution.
        parts = full - np.array(by_class) * (149/150)
        for i, (band, row) in enumerate(zip(out["support"], result["strata"], strict=True)):
            cols = order[30*i:30*(i+1)]
            assert band["classes"] == len(row["class_pp"]) == 30
            assert row["quintile"] == band["quintile"] == i+1
            assert (band["min_mean_union"], band["max_mean_union"]) == (support[cols[0]], support[cols[-1]])
            np.testing.assert_allclose(row["class_pp"], sorted(parts[cols]), rtol=0, atol=1e-12)
            assert row["delta_pp"] == pytest.approx(sum(parts[cols]), abs=1e-11)
        assert sum(x["delta_pp"] for x in result["strata"]) == pytest.approx(full, abs=1e-12)


def test_private_fields_ignored_order_invariant_strict_json():
    arms, scenes = _rare()
    arms["control"]["sites"] = object()
    original = analyze(arms, scenes)
    order = [2, 0, 1]
    other = {k: {f: v[order] for f, v in arm.items() if f != "sites"} for k, arm in reversed(arms.items())}
    assert original == analyze(other, [scenes[i] for i in order])
    payload = json.dumps(original, allow_nan=False)
    assert not any(x in payload for x in (*scenes, "sites", "intersection", "class_id", "scene_id"))


def test_ties_undefined_cases_and_zero_union_classes():
    a = _arm(np.zeros((4, 1), int), np.zeros((4, 1), int))
    panel = dict.fromkeys(NAMES, a)
    out = analyze(panel, ["a", "a", "b", "b"])
    json.dumps(out, allow_nan=False)
    for row in out["contrasts"].values():
        assert row["composition"]["ties"] == 150
        assert row["leave_one_class"]["undefined"] == 1
        assert row["leave_one_class"]["ties"] == 149
        assert row["leave_one_scene"]["sign_changes"] == 0
        assert row["drop_linked"] == dict(delta_pp=None, change_pp=None, sign_change=None)
        assert row["one_per_scene"]["ties"] == 4
    unique = analyze(panel, ["a", "b", "c", "d"])
    assert unique["population"]["one_per_scene_choices"] == 1
    assert unique["contrasts"][LIVE]["drop_linked"]["change_pp"] == 0.


def test_full_population_nine_pairs_all_choices_bounded():
    # Simulate the largest number of representative selections possible in PR55.
    scenes = [str(i) for i in range(2010)] + [str(i) for i in range(9)]
    truth = (np.arange(2019) % 150)[:, None]
    pred = truth.copy()
    pred[-9:] += 1
    arms = dict.fromkeys(NAMES, _arm(truth, truth))
    arms["live_replay"] = _arm(truth, pred)
    out = analyze(arms, scenes)
    assert out["population"]["repeat_images"] == 9
    assert out["population"]["one_per_scene_choices"] == 512
    live = out["contrasts"][LIVE]
    assert live["leave_one_scene"]["evaluated"] == 2010
    assert live["one_per_scene"]["evaluated"] == 512
    assert live["one_per_scene"]["ties"] == 1
    assert live["one_per_scene"]["sign_changes"] == 0
    assert live["one_per_scene"]["max_pp"] == 0.
    assert live["one_per_scene"]["min_pp"] < 0
    assert live["drop_linked"]["delta_pp"] == 0.


@pytest.mark.parametrize("error", ["missing", "scene", "short", "dtype", "union", "correct", "targets", "hits",
                                   "pixels", "negative", "void", "empty", "over_budget"])
def test_bad_input_rejected(error):
    arms, scenes = _rare()
    a = arms["lookwhere"]
    if error == "missing":
        arms.pop("control")
    elif error == "scene":
        scenes[0] = " "
    elif error == "short":
        scenes.pop()
    elif error == "dtype":
        a["union"] = a["union"].astype(float)
    elif error == "union":
        a["union"][0, 0] = 0
    elif error == "correct":
        a["correct"][0] -= 1
    elif error == "targets":
        a["targets"][0] = 5
    elif error == "hits":
        a["hits"][0] = 2
    elif error == "pixels":
        for k in ("pixels", "correct", "intersection", "union"):
            a[k][0] = 0
    elif error == "negative":
        a["intersection"][0, 0] = -1
    elif error == "void":
        for arm in arms.values():
            for k in ("pixels", "correct", "intersection", "union"):
                arm[k].fill(0)
    elif error == "empty":
        scenes = ["s"]*3
    elif error == "over_budget":
        scenes = [str(i//2) for i in range(20)]
        truth = np.zeros((20, 1), int)
        arms = dict.fromkeys(NAMES, _arm(truth, truth))
    with pytest.raises(ValueError):
        analyze(arms, scenes)
