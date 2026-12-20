"""Synthetic checks for expected-count neutralization on linked images."""

from fractions import Fraction as F
import json

import numpy as np
import pytest

import blind_bootstrap as blind


RULES = ("retain", "medoid", "spread")


def _panel():
    # Mixed scene sizes, noncontiguous rows, and a zero-target image that
    # still contributes pixels and a choice in each of two linked scenes.
    unit = np.array([2, 0, 3, 1, 2, 0, 2])
    targets = np.array([0, 6, 9, 8, 7, 0, 6])
    row, arm = np.indices((len(unit), 5))
    x, y = (2*row+3*arm) % 7, (row+2*arm) % 5
    # Class 2 is present only in scene 3, plus predictions on image 0
    # for arm 4. Its observed and resampled support depends on the rule.
    rare = (unit[row] == 3).astype(np.int64)
    spill = 2*((row == 0) & (arm == 4))
    i = np.stack((11+row-x-spill, 9+row-y, rare), axis=2)
    u = np.stack((11+row+y, 9+row+x, rare+spill), axis=2)
    hits = (3*row+2*arm) % (targets[:, None]+1)
    batch = dict(I=i, U=u, hits=hits, targets=targets, unit=np.arange(len(unit)))
    routes = dict(retain=np.array([0, 4, 1, 1, 4, 3, 0]),
                  medoid=np.array([4, 0, 2, 0, 2, 3, 0]),
                  spread=np.array([3, 0, 2, 1, 2, 3, 2]))
    return batch, routes, unit


def _slow_one(batch, route, rows):
    # Expand each image copy and average over every available arm token
    # for its marginal neutral assignment. No scene or arm weight matrices.
    tokens = [int(route[r]) for r in rows]

    def totals(values):
        chosen = sum(int(values[r, j]) for r, j in zip(rows, tokens, strict=True))
        expected = F(sum(int(values[r, j]) for r in rows for j in tokens), len(rows))
        return chosen, expected

    differences = []
    for k in range(batch["I"].shape[2]):
        i, ei = totals(batch["I"][:, :, k])
        u, eu = totals(batch["U"][:, :, k])
        if u and eu:
            differences.append(F(i, u)-ei/eu)
    h, eh = totals(batch["hits"])
    targets = sum(int(batch["targets"][r]) for r in rows)
    return 100*sum(differences)/len(differences), 100*(h-eh)/targets, len(differences)


def _quantile(values, q):
    data = sorted(values)
    p = q * (len(data)-1)
    j = int(p)
    return float(data[j] + (p-j)*(data[min(j+1, len(data)-1)] - data[j]))


@pytest.mark.parametrize("seed", [42, 0])
def test_exact_expanded_scene_oracle_all_rules_quantiles_and_support(seed):
    batch, routes, unit = _panel()
    draws = 263  # includes two chunk boundaries and a partial last chunk
    result = blind.bootstrap(batch, routes, unit, draws=draws, seed=seed)
    assert set(result) == set(RULES)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    members = [np.flatnonzero(unit == j).tolist() for j in range(int(unit.max())+1)]
    rng = np.random.Generator(np.random.PCG64(seed))
    ids = rng.integers(0, len(members), (draws, len(members)))
    rows = [[r for j in draw for r in members[j]] for draw in ids]
    assert len(set(map(len, rows))) > 1
    for name, z in routes.items():
        point = _slow_one(batch, z, list(range(len(unit))))
        values = [_slow_one(batch, z, sample) for sample in rows]
        out = result[name]
        assert set(out) == {"support_classes", "incomplete_support_draws", "delta_miou",
                            "delta_crowded", "ci_miou", "ci_crowded", "adj_miou", "adj_crowded"}
        assert out["support_classes"] == point[2] == 3
        assert out["incomplete_support_draws"] == sum(v[2] < 3 for v in values)
        for i, metric in enumerate(("miou", "crowded")):
            assert out["delta_"+metric] == pytest.approx(float(point[i]), abs=1e-12)
            for key, q in (("ci_", F(1, 40)), ("adj_", F(1, 480))):
                samples = [v[i] for v in values]
                expect = [_quantile(samples, p) for p in (q, 1-q)]
                assert out[key+metric] == pytest.approx(expect, abs=1e-12)
    assert result["retain"]["incomplete_support_draws"] > result["medoid"]["incomplete_support_draws"] > 0


def _pair():
    errors = np.array([[0, 2, 1, 1, 2], [3, 0, 2, 3, 1]])
    e = np.repeat(errors[:, :, None], 2, axis=2)
    batch = dict(I=4-e, U=4+e, hits=np.array([[6, 0, 4, 3, 1], [2, 8, 5, 0, 2]]),
                 targets=np.array([6, 8]))
    routes = dict(retain=np.array([0, 1]), medoid=np.array([1, 0]), spread=np.array([3, 3]))
    return batch, routes, np.array([0, 0])


def test_neutral_uses_ratio_of_expected_counts_and_preserves_one_scene():
    batch, routes, unit = _pair()
    result = blind.bootstrap(batch, routes, unit)
    # For the two permutations the pooled (I,U) pairs are (8,8), (3,13).
    # E[I]/E[U] = 11/21, whereas averaging the ratios gives 8/13.
    a, b = result["retain"], result["medoid"]
    assert a["delta_miou"] == pytest.approx(100*(1-11/21))
    assert b["delta_miou"] == pytest.approx(100*(3/13-11/21))
    assert a["delta_crowded"] == pytest.approx(100*6/14)
    assert b["delta_crowded"] == pytest.approx(-100*6/14)
    for out in result.values():
        for k in ("miou", "crowded"):
            assert out["ci_"+k] == out["adj_"+k] == [out["delta_"+k]]*2
            assert result["spread"]["delta_"+k] == 0


def test_repeated_copies_recompute_frequencies_and_include_noncrowded_choices():
    batch, routes, _ = _pair()
    # Draws with two copies of the same image have only one chosen arm.
    out = blind.bootstrap(batch, routes, np.array([0, 1]), draws=101)
    for k in ("miou", "crowded"):
        assert out["retain"]["ci_"+k] == [0, out["retain"]["delta_"+k]]
        assert out["medoid"]["ci_"+k] == [out["medoid"]["delta_"+k], 0]
    batch["targets"][1] = 0
    batch["hits"][1] = 0
    out = blind.bootstrap(batch, routes, np.array([0, 0]), draws=3)
    assert out["retain"]["delta_crowded"] == 50
    assert out["medoid"]["delta_crowded"] == -50


def test_paired_common_support_including_neutral_only_predictions():
    batch, routes, unit = _pair()
    i = np.zeros_like(batch["I"])
    i[:, :, 0] = 4
    u = i.copy()
    i[0, 1, 0], u[0, 1, 1] = 2, 2
    out = blind.bootstrap(dict(batch, I=i, U=u), routes, unit, draws=17)
    assert out["retain"]["support_classes"] == 1
    assert out["retain"]["delta_miou"] == 12.5
    assert out["retain"]["incomplete_support_draws"] == 17
    assert out["medoid"]["support_classes"] == 2
    assert out["medoid"]["delta_miou"] == -6.25
    assert out["medoid"]["incomplete_support_draws"] == 0


def test_order_equivariance_chunking_and_readonly_inputs(monkeypatch):
    batch, routes, unit = _panel()
    for x in (*batch.values(), *routes.values(), unit):
        x.setflags(write=False)
    expected = blind.bootstrap(batch, routes, unit, draws=149)
    monkeypatch.setattr(blind, "_CHUNK", 13)
    perm = np.array([6, 0, 3, 5, 4, 1, 2])
    shuffled = {k: v[perm] for k, v in batch.items() if k != "unit"}
    z = {k: routes[k][perm] for k in reversed(RULES)}
    assert blind.bootstrap(shuffled, z, unit[perm], draws=149) == expected
    assert blind.bootstrap(batch, routes, unit, draws=149, seed=43) != expected


def test_full_shape_population_with_closed_form_neutral_scores():
    n, classes = 2019, 150
    unit = np.arange(n) % 2010
    targets = np.zeros(n, dtype=np.int64)
    targets[:389], targets[389:810] = 11, 10
    route = np.arange(n) % 5
    match = route[:, None] == np.arange(5)
    errors = 25*(~match)
    shape = (n, 5, classes)
    batch = dict(I=np.broadcast_to((100-errors)[:, :, None], shape),
                 U=np.broadcast_to((100+errors)[:, :, None], shape),
                 hits=targets[:, None]*match, targets=targets, unit=np.arange(n))
    routes = dict(retain=route, medoid=(route+1) % 5, spread=np.zeros_like(route))
    out = blind.bootstrap(batch, routes, unit, draws=5)
    # A match occurs for sum_a n_a^2 of the n^2 possible image/token pairs.
    counts = np.bincount(route)
    pairs = int(counts @ counts)
    neutral = F(75*n*n + 25*pairs, 125*n*n - 25*pairs)
    covered = int(targets @ counts[route])
    assert targets.sum() == 8489
    assert out["retain"]["delta_miou"] == pytest.approx(float(100*(1-neutral)), abs=1e-12)
    assert out["retain"]["delta_crowded"] == pytest.approx(float(100*(1-F(covered, n*8489))), abs=1e-12)
    assert out["spread"]["delta_miou"] == out["spread"]["delta_crowded"] == 0
    assert all(row["support_classes"] == classes and row["incomplete_support_draws"] == 0
               for row in out.values())


@pytest.mark.parametrize("empty", ["crowded", "support"])
@pytest.mark.parametrize("all_rows", [False, True])
def test_reject_empty_point_or_individual_draw_without_skipping(empty, all_rows):
    batch, routes, _ = _pair()
    for key in (("hits", "targets") if empty == "crowded" else ("I", "U")):
        batch[key][:2 if all_rows else 1] = 0
    with pytest.raises(ValueError, match=empty):
        blind.bootstrap(batch, routes, np.array([0, 1]), draws=64)


@pytest.mark.parametrize("bad", ["rule", "extra", "negative", "shift", "float", "masked", "unsigned",
                                 "scene", "gap", "grouped", "arm", "class", "pixel", "hits", "targets"])
def test_invalid_inputs(bad):
    batch, routes, unit = _panel()
    if bad == "rule":
        del routes["spread"]
    elif bad == "extra":
        routes["best"] = routes["retain"]
    elif bad == "negative":
        routes["medoid"][3] = -1
    elif bad == "shift":
        routes["spread"] = routes["spread"][:-1]
    elif bad == "float":
        routes["retain"] = routes["retain"].astype(float)
    elif bad == "masked":
        routes["medoid"] = np.ma.array(routes["medoid"], mask=True)
    elif bad == "unsigned":
        routes["spread"] = np.full(len(unit), 2**64-1, dtype=np.uint64)
    elif bad == "scene":
        unit = unit.astype(float)
    elif bad == "gap":
        unit[unit == 1] = 2
    elif bad == "grouped":
        batch["unit"] = unit
    elif bad == "arm":
        batch["I"] = batch["I"][:, :4]
    elif bad == "class":
        batch["U"] = batch["U"][:, :, :2]
    elif bad == "pixel":
        batch["I"][1, 1, 1] = 100
    elif bad == "hits":
        batch["hits"][0, 0] = 1
    elif bad == "targets":
        batch["targets"][0] = 5
    with pytest.raises(ValueError):
        blind.bootstrap(batch, routes, unit, draws=3)


@pytest.mark.parametrize("draws,seed", [(0, 42), (False, 42), (1.5, 42), (3, -1), (3, True)])
def test_invalid_resampling_arguments(draws, seed):
    with pytest.raises(ValueError):
        blind.bootstrap(*_pair(), draws=draws, seed=seed)
