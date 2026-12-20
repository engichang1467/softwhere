"""Synthetic checks with row expansion and explicit insertion orders."""

from itertools import permutations
import json

import numpy as np
import pytest

import density_intervals as di


PAIRS = dict(live=("live_replay", "live_exchange"), frozen=("replay", "exchange"),
             initial=("live_replay", "frozen"), task=("live_replay", "control"),
             grid=("live_replay", "grid"), d2=("live_replay", "lookwhere"))


def _arm(truth, preds, targets, classes=5):
    # Build the counts from synthetic valid pixels, including prediction-only
    # and absent classes, independently of the production pooling code.
    i = np.zeros((len(truth), classes), dtype=np.int32)
    u = np.zeros_like(i)
    for r, (actual, predicted) in enumerate(zip(truth, preds, strict=True)):
        for a, b in zip(actual, predicted, strict=True):
            u[r, a] += 1
            if a == b:
                i[r, a] += 1
            else:
                u[r, b] += 1
    return dict(intersection=i, union=u, pixels=np.array(list(map(len, truth))),
                correct=i.sum(axis=1), targets=np.array(targets, dtype=np.int16),
                hits=np.zeros(len(truth), dtype=np.int16))


def _panel():
    # b spans the 2/3 boundary, z spans groups 0 and 2, and both rows of
    # scene t are crowded. Row order is deliberately noncanonical.
    scenes = ["z", "b", "b", "a", "z", "t", "t"]
    targets = [0, 2, 3, 5, 6, 12, 8]
    truth = [[0, 0, 1, 0], [1], [2, 2, 2, 0, 0], [2, 1, 1],
             [1, 0, 2, 1], [2, 0], [1, 1, 2, 0, 0, 0, 1]]
    rng = np.random.default_rng(626)
    arms = {}
    for j, name in enumerate(dict.fromkeys(n for pair in PAIRS.values() for n in pair)):
        pred = [np.where(rng.random(len(y)) < .18 + j*.06, rng.integers(3, size=len(y)), y)
                for y in truth]
        if name == "live_replay":
            pred[2][0] = 3
        arms[name] = _arm(truth, pred, targets)
    return arms, scenes


def _manual(a, b, rows):
    """Mix actual rows, pool each class, and average six explicit paths."""
    values = []
    for mask in range(8):
        counts = []
        for i in rows:
            n = int(a["targets"][i])
            bit = 1 if n <= 2 else 2 if n <= 5 else 4
            arm = a if mask & bit else b
            counts.append((arm["intersection"][i], arm["union"][i]))
        intersection, union = np.sum(counts, axis=0)
        valid = [float(x)/float(y) for x, y in zip(intersection, union) if y > 0]
        values.append(100*sum(valid)/len(valid))
    effects = np.zeros(3)
    for path in permutations([0, 1, 2]):
        s = 0
        for g in path:
            next_mask = s + 2**g
            effects[g] += (values[next_mask]-values[s])/6
            s = next_mask
    return np.array(values), np.r_[values[-1]-values[0], effects]


def _reference(arms, rows):
    data = {name: _manual(arms[a], arms[b], rows) for name, (a, b) in PAIRS.items()}
    data["interaction"] = tuple(l-f for l, f in zip(data["live"], data["frozen"]))
    return data


def test_paired_resampling_original_rows_and_independent_insertion_paths():
    arms, scenes = _panel()
    draws = 283
    out = di.infer(arms, scenes, PAIRS, draws=draws)
    assert set(out) == set(PAIRS) | {"interaction"}
    groups = sorted(set(scenes))
    picks = np.random.Generator(np.random.PCG64(42)).integers(len(groups), size=(draws, len(groups)))
    point = _reference(arms, range(len(scenes)))
    # Expand each scene draw into repeated rows. Cache identical multisets
    # solely to keep this slow, independent reference small.
    cache, samples = {}, []
    for draw in picks:
        rows = tuple(sorted(i for j in draw for i, s in enumerate(scenes) if s == groups[j]))
        if rows not in cache:
            cache[rows] = _reference(arms, rows)
        samples.append(cache[rows])
    for name, record in out.items():
        v, ref = point[name]
        np.testing.assert_allclose(record["values"], v, atol=1e-12, rtol=0)
        checks = [record["gap"], *record["effects"]]
        assert len(checks) == 4
        limits = np.percentile([row[name][1] for row in samples], [2.5, 97.5, .625, 99.375], axis=0)
        for j, interval in enumerate(checks):
            assert interval["estimate"] == pytest.approx(ref[j], abs=1e-12)
            np.testing.assert_allclose([interval[k] for k in ("low", "high", "adj_low", "adj_high")],
                                       limits[:, j], rtol=0, atol=1e-11)
        # Equal-subset marginal means differ from the six-path averages.
        marginal = [sum(v[m+bit]-v[m] for m in range(8) if not m & bit)/4 for bit in (1, 2, 4)]
        np.testing.assert_allclose(record["mean_marginal"], marginal, rtol=0, atol=1e-12)
        assert record["cancellation_pp"] == pytest.approx((abs(ref[1:]).sum()-abs(ref[0]))/2, abs=1e-12)
    assert not np.allclose(out["live"]["mean_marginal"], point["live"][1][1:])
    # An interaction interval must come from the joint draws.
    assert not np.isclose(out["interaction"]["gap"]["low"],
                          out["live"]["gap"]["low"]-out["frozen"]["gap"]["low"])
    assert json.loads(json.dumps(out, allow_nan=False)) == out


def test_mask_specific_class_support_unequal_sizes_and_empty_group():
    # B alone predicts class 1 once, which contributes zero but counts in
    # the denominator. At A the entire class vanishes. Class 2 never appears.
    truth = [[0]*9, [0]]
    a = _arm(truth, truth, [2, 6], classes=3)
    b = _arm(truth, [[0]*9, [1]], [2, 6], classes=3)
    arms = dict(live_replay=a, live_exchange=b, replay=b, exchange=b)
    pairs = {k: PAIRS[k] for k in ("live", "frozen")}
    result = di.infer(arms, ["shared", "shared"], pairs, draws=3)
    assert result["live"]["values"] == [45.]*4 + [100.]*4
    assert result["live"]["gap"]["estimate"] == 55.
    assert [e["estimate"] for e in result["live"]["effects"]] == [0., 0., 55.]
    assert result["interaction"]["values"] == [0.]*4 + [55.]*4
    assert result["frozen"]["gap"]["adj_low"] == result["frozen"]["gap"]["adj_high"] == 0.
    assert all(e["estimate"] == 0 for e in result["frozen"]["effects"])


def test_signed_cancellation_even_with_zero_total_gap():
    a = _arm([[0], [0]], [[0], [1]], [0, 8])
    b = _arm([[0], [0]], [[1], [0]], [0, 8])
    arms = dict(live_replay=a, live_exchange=b, replay=b, exchange=a)
    out = di.infer(arms, ["s", "s"], {k: PAIRS[k] for k in ("live", "frozen")}, draws=2)
    assert out["live"]["gap"]["estimate"] == 0.
    assert [x["estimate"] for x in out["live"]["effects"]] == [50., 0., -50.]
    assert out["live"]["cancellation_pp"] == 50.
    assert out["interaction"]["cancellation_pp"] == 100.


def test_reversal_symmetry_order_invariance_and_ignored_extra_fields():
    arms, scenes = _panel()
    pairs = dict(PAIRS, reverse=PAIRS["live"][::-1], identical=("grid", "grid"))
    arms["unused"] = object()
    arms["grid"]["sites"] = object()
    out = di.infer(arms, scenes, pairs, draws=131, seed=9)
    flip = out["reverse"]
    forward = out["live"]
    np.testing.assert_allclose(flip["values"], forward["values"][::-1])
    assert flip["cancellation_pp"] == pytest.approx(forward["cancellation_pp"])
    for x, y in zip([forward["gap"], *forward["effects"]], [flip["gap"], *flip["effects"]]):
        for k, t in (("estimate", "estimate"), ("low", "high"), ("high", "low"),
                     ("adj_low", "adj_high"), ("adj_high", "adj_low")):
            assert x[k] == pytest.approx(-y[t], abs=1.e-12)
    for z in [out["identical"]["gap"], *out["identical"]["effects"]]:
        assert set(z.values()) == {0.}
    order = [1, 6, 5, 3, 0, 4, 2]
    permuted = {k: {f: x[order] for f, x in v.items() if f != "sites"}
                for k, v in arms.items() if k != "unused"}
    assert di.infer(permuted, [scenes[i] for i in order], dict(reversed(pairs.items())),
                    draws=131, seed=9) == out


def test_singleton_extents_zero_support_and_one_class():
    one = _arm([[0]], [[0]], [6], classes=1)
    arms = dict.fromkeys(("live_replay", "live_exchange", "replay", "exchange"), one)
    pairs = {k: PAIRS[k] for k in ("live", "frozen")}
    out = di.infer(arms, ["x"], pairs, draws=1)
    assert out["live"]["values"] == [100.]*8
    assert out["interaction"]["values"] == [0.]*8
    void = _arm([[]], [[]], [0], classes=1)
    with pytest.raises(ValueError, match="Undefined"):
        di.infer(dict.fromkeys(arms, void), ["x"], pairs, draws=2)
    mixed = _arm([[0], []], [[0], []], [0, 8], classes=1)
    with pytest.raises(ValueError, match="Undefined"):
        di.infer(dict.fromkeys(arms, mixed), ["x", "z"], pairs, draws=128)


def test_synthetic_calibration_dimensions_and_mixed_scene():
    n, c = 2019, 150
    scenes = [str(i % 2010) for i in range(n)]
    targets = np.repeat([2, 5, 6], [663, 546, 810])
    rows = np.arange(n)
    truth = rows % c
    arms = {}
    for j, name in enumerate(dict.fromkeys(a for pair in PAIRS.values() for a in pair)):
        wrong = (rows+j) % 11 == 0
        union = np.zeros((n, c), np.uint8)
        union[rows, truth] = 1
        i = union.copy()
        i[wrong] = 0
        union[rows[wrong], (truth[wrong]+1) % c] = 1
        arms[name] = dict(intersection=i, union=union, pixels=np.ones(n, int),
                          correct=(~wrong).astype(int), targets=targets, hits=np.zeros(n, int))
    result = di.infer(arms, scenes, PAIRS)
    for key, (a, b) in PAIRS.items():
        def score(k):
            return 100*np.mean(arms[k]["intersection"].sum(0)/arms[k]["union"].sum(0))
        assert result[key]["gap"]["estimate"] == pytest.approx(score(a)-score(b), abs=1e-11)


@pytest.mark.parametrize("case", [
    "mismatch", "unknown", "missing", "reversed", "duplicate", "shapes", "empty", "bad_gain",
    "few", "targets", "type", "negative", "correct", "pixels", "hits", "draws", "seed", "blank", "masked", "unpaired",
])
def test_invalid_inputs(case):
    arms, scenes = _panel()
    pairs = PAIRS.copy()
    arm = arms["grid"]
    kw = dict(draws=3)
    if case == "mismatch":
        arm["union"][0, 4] += 1
    elif case == "masked":
        arm["targets"] = np.ma.masked_array(arm["targets"], mask=[True]+[False]*6)
    elif case == "unpaired":
        for key in ("intersection", "union", "correct", "pixels"):
            arm[key][0] = 0
    elif case == "unknown":
        pairs["x"] = ("other", "grid")
    elif case == "missing":
        pairs.pop("live")
    elif case == "reversed":
        pairs["frozen"] = PAIRS["frozen"][::-1]
    elif case == "duplicate":
        pairs["interaction"] = PAIRS["live"]
    elif case == "shapes":
        arm["union"] = arm["union"].T
    elif case == "empty":
        arm["intersection"] = np.empty((7, 0), np.int64)
    elif case == "bad_gain":
        arm["intersection"][0, 4] = 1
    elif case == "few":
        scenes.pop()
    elif case == "targets":
        arm["targets"][0] = 3
    elif case == "type":
        arm["union"] = arm["union"].astype(float)
    elif case == "negative":
        arm["targets"][0] = -1
    elif case == "correct":
        arm["correct"][0] += 1
    elif case == "pixels":
        arm["pixels"][0] += 1
    elif case == "hits":
        arm["hits"][0] = 10
    elif case == "draws":
        kw["draws"] = 0
    elif case == "seed":
        kw["seed"] = True
    elif case == "blank":
        scenes[0] = ""
    with pytest.raises(ValueError):
        di.infer(arms, scenes, pairs, **kw)


def test_reject_broken_endpoint_even_if_gap_reconciles(monkeypatch):
    arms, scenes = _panel()
    actual = di.allocate
    def wrong(x, y):
        game = actual(x, y)
        game["values"] += .1
        return game
    monkeypatch.setattr(di, "allocate", wrong)
    with pytest.raises(ArithmeticError, match="endpoints"):
        di.infer(arms, scenes, PAIRS, draws=2)
