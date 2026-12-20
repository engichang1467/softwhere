"""Synthetic PR55 replacement games, independent of stored panels and predictions."""

from itertools import permutations
import json

import numpy as np
import pytest

import attribution as at


def _empty(n=1, count=20):
    return (np.zeros((n, 24, 16, 2), dtype=np.int64),
            np.full(n, count, dtype=np.int64), np.arange(n, dtype=np.int64))


def _check(row, gain, loss, targets):
    assert row["gain"] == pytest.approx(gain)
    assert row["loss"] == pytest.approx(loss)
    assert row["net"] == pytest.approx(gain-loss)
    assert row["gain_pp"] == pytest.approx(100*gain/targets)
    assert row["loss_pp"] == pytest.approx(100*loss/targets)
    assert row["net_pp"]["estimate"] == pytest.approx(100*(gain-loss)/targets)


def test_identity_uses_bit_not_execution_slot():
    y, targets, scene = _empty()
    effects = [(1, 2), (2, 0), (4, 0), (8, 1)]
    for s in range(16):
        for bit, effect in zip((1, 2, 4, 8), effects, strict=True):
            if bit & s:
                y[:, :, s] += effect
    out = at.analyze(y, targets, scene, n_scenes=1, draws=5)
    assert set(out["maps"]) == {"0", "1", "2", "3"}
    for m, (gain, loss) in enumerate(effects):
        row = out["maps"][str(m)]
        for view in ("native", "average"):
            _check(row[view], gain, loss, 20)
        _check(row["native_minus_average"], 0, 0, 20)
        assert set(row["by_position"]) == {"1", "2", "3", "4"}
        for r in row["by_position"].values():
            _check(r, gain, loss, 20)
    _check(out["gap"]["native"], 15, 3, 20)
    assert out["gap"]["average"]["net_pp"] == dict(estimate=60., low=60., high=60.)


def test_nonadditive_gain_and_reversal_of_loss():
    # Maps 0 and 2 jointly gain three. All four jointly gain another one.
    # Map 1 loses two only without map 2, so map 2 has negative loss.
    y, targets, scene = _empty()
    for s in range(16):
        y[:, :, s, 0] = 3 * ((s & 5) == 5) + (s == 15)
        y[:, :, s, 1] = 2 * ((s & 6) == 2) + 2 * bool(s & 8)
    out = at.analyze(y, targets, scene, n_scenes=1, draws=3)
    for m, (gain, loss) in enumerate(((1.75, 0), (.25, 1), (1.75, -1), (.25, 2))):
        row = out["maps"][str(m)]
        _check(row["native"], gain, loss, 20)
        for value in row["by_position"].values():
            _check(value, gain, loss, 20)
    _check(out["gap"]["average"], 4, 2, 20)


def test_execution_permutation_independent_of_insertion_order():
    y, targets, scene = _empty()
    # Lexicographic execution 13 is (2,0,3,1). A three-way effect confined
    # to that order must split equally, including the first map to execute.
    y[0, 13, [13, 15], :] = [3, 6]
    out = at.analyze(y, targets, scene, n_scenes=1, draws=3)
    _check(out["gap"]["native"], 0, 0, 20)
    _check(out["gap"]["average"], 3/24, 6/24, 20)
    _check(out["gap"]["native_minus_average"], -3/24, -6/24, 20)
    for m, position in enumerate([2, None, 1, 3]):
        r = out["maps"][str(m)]
        expected = int(position is not None)
        _check(r["average"], expected/24, 2*expected/24, 20)
        _check(r["native_minus_average"], -expected/24, -2*expected/24, 20)
        for j in range(1, 5):
            _check(r["by_position"][str(j)], (j == position)/6, (j == position)/3, 20)


def test_all_games_against_dividends_and_both_conservation_checks(monkeypatch):
    # Every nonempty subset is the required coalition in one synthetic image.
    y, _, _ = _empty(15)
    truth = np.zeros((15, 24, 4, 2), dtype=np.int64)
    for coalition in range(1, 16):
        amount = coalition.bit_count()
        for mask in range(16):
            if mask & coalition == coalition:
                y[coalition-1, :, mask, :] = [amount, 2*amount]
        for m in range(4):
            if coalition & (1 << m):
                truth[coalition-1, :, m] = [24, 48]
    np.testing.assert_array_equal(at._shapley24(y), truth)
    # Errors of opposite sign can disappear after pooling. The check is per image.
    monkeypatch.setattr(at, "_FACTORS", (6, 3, 2, 6))
    with pytest.raises(ArithmeticError, match="insertion"):
        at._shapley24(y)


def test_whole_scene_draws_include_empty_scene_and_paired_difference():
    # Scene 1 has zero crowded images. Scene 7 has two distinct recipients.
    # A joint game on identities 1 and 3 splits every (order, image) outcome.
    y, _, scene = _empty(8)
    scene[:] = [0, 2, 3, 4, 5, 6, 7, 7]
    targets = np.array([7, 11, 10, 21, 8, 7, 8, 15], np.int64)
    i, p = np.indices((8, 24))
    gain = (3*i + p*p + 1) % 5
    loss = (i*i + p) % 4
    for mask in (10, 11, 14, 15):
        y[:, :, mask, 0] = gain
        y[:, :, mask, 1] = loss
    out = at.analyze(y, targets, scene, n_scenes=8, draws=301)
    # Draw scene indices directly, independent of the chunked weights code.
    picks = np.random.Generator(np.random.PCG64(42)).integers(8, size=(301, 8))
    mult = (picks[:, :, None] == scene[None, None, :]).sum(axis=1)
    den = (mult * targets).sum(axis=1)
    assert den.min() > 0 and np.array_equal(mult[:, -1], mult[:, -2])
    assert (mult.sum(1) != 8).any()

    def check(row, g, l):
        _check(row, g.sum(), l.sum(), targets.sum())
        draws = 100 * (mult * (g-l)).sum(axis=1) / den
        lo, hi = np.percentile(draws, [2.5, 97.5])
        assert row["net_pp"]["low"] == pytest.approx(lo, abs=1.e-12)
        assert row["net_pp"]["high"] == pytest.approx(hi, abs=1.e-12)

    for m in (None, 0, 1, 2, 3):
        row = out["gap"] if m is None else out["maps"][str(m)]
        factor = 1 if m is None else .5 if m in (1, 3) else 0
        g, l = gain*factor, loss*factor
        check(row["native"], g[:, 0], l[:, 0])
        check(row["average"], g.mean(axis=1), l.mean(axis=1))
        check(row["native_minus_average"], g[:, 0]-g.mean(axis=1), l[:, 0]-l.mean(axis=1))
        if m is not None:
            for j in range(4):
                selected = [order.index(m) == j for order in permutations(range(4))]
                check(row["by_position"][str(j+1)], g[:, selected].mean(1), l[:, selected].mean(1))
    changed = np.array([7, 1, 3, 6, 5, 4, 0, 2])
    assert at.analyze(y[changed], targets[changed], scene[changed], n_scenes=8, draws=301) == out


def test_real_shapes_synthetic_values_json_and_no_observations():
    y, targets, scene = _empty(810, 10)
    targets[:389] += 1
    scene[-9:] = scene[:9]
    scene[100] = 2009
    y[:, :, 8:, 0] = 1
    out = at.analyze(y, targets, scene, draws=7)
    assert (out["images"], out["targets"], out["n_scenes"], out["bootstrap_seed"]) == (810, 8489, 2010, 42)
    _check(out["gap"]["average"], 810, 0, 8489)
    _check(out["maps"]["3"]["native"], 810, 0, 8489)
    assert json.loads(json.dumps(out, allow_nan=False)) == out

    def scalars_only(value):
        if isinstance(value, dict):
            for k, v in value.items():
                assert type(k) is str
                scalars_only(v)
        else:
            assert type(value) in (float, int)
    scalars_only(out)
    targets[0] -= 1
    with pytest.raises(ValueError, match="population"):
        at.analyze(y, targets, scene, draws=1)


@pytest.mark.parametrize("case", [
    "dtype", "scene-type", "order", "axis", "few", "range", "negative", "scene", "targets",
    "noncrowded", "base", "reference", "k72", "bad_draws", "bad_scenes", "population", "void",
])
def test_rejects_malformed_or_incompatible_games(case):
    y, targets, scene = _empty()
    opts = dict(n_scenes=1, draws=5)
    if case == "dtype":
        y = y.astype(float)
    elif case == "scene-type":
        scene = scene.astype(np.uint64)
    elif case == "order":
        y = y[:, :23]
    elif case == "axis":
        y = y.transpose(0, 2, 1, 3)
    elif case == "few":
        y, targets, scene = _empty(0)
    elif case == "range":
        y[0, 0, 1, 0] = 73
    elif case == "negative":
        y[0, 0, 1, 1] = -1
    elif case == "scene":
        scene[0] = -1
    elif case == "targets":
        targets = targets[:, None]
    elif case == "noncrowded":
        targets[0] = 5
    elif case == "base":
        y[0, 1, 0, 1] = 1
    elif case == "reference":
        y[0, 2, 1, 0], y[0, 2, 2, 1] = 14, 7
    elif case == "k72":
        targets[0] = 120
        y[0, 1, 1, 0], y[0, 1, 2, 1] = 70, 4
    elif case == "bad_draws":
        opts["draws"] = 0
    elif case == "bad_scenes":
        opts["n_scenes"] = True
    elif case == "population":
        opts["n_scenes"] = 2010
    elif case == "void":
        opts.update(n_scenes=4, draws=100)
    with pytest.raises(ValueError):
        at.analyze(y, targets, scene, **opts)
