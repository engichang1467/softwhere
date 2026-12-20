"""Synthetic complete-arm oracles for the two-seed PR55 envelope."""

from fractions import Fraction as F
from itertools import product
import json
import math

import numpy as np
import pytest

from joint_value import envelope
from routing_bound import construct
from routing_cohorts import cohort


def _batch(errors, hits=None, *, truth=(3, 4), scenes=None, targets=None):
    # Two-class confusion counts. errors[..., k] is the number of true k
    # pixels assigned to the other class. No predictions or files required.
    e = np.array(errors, dtype=np.int64)
    n, a, _ = e.shape
    truth = np.broadcast_to(np.array(truth, dtype=np.int64), (n, 2))
    hits = np.zeros((n, a), dtype=np.int64) if hits is None else np.array(hits, dtype=np.int64)
    targets = np.full(n, 6) if targets is None else np.array(targets, dtype=np.int64)
    arms = {}
    for j in range(a):
        i, u = truth-e[:, j], truth+e[:, j, ::-1]
        arms[j] = dict(intersection=i, union=u, correct=i.sum(1), pixels=truth.sum(1),
                       hits=hits[:, j], targets=targets)
    return cohort(arms, tuple(arms), range(n) if scenes is None else scenes)


def _cert(batch):
    return construct(batch["I"], batch["U"])


def _oracle(batch, routes):
    """Enumerate every complete route and reconstruct costs from exact ratios."""
    i, u, hits = (batch[k].tolist() for k in ("I", "U", "hits"))
    n, a, classes = batch["I"].shape

    def sums(x, z):
        return [sum(x[r][j][k] for r, j in enumerate(z)) for k in range(classes)]

    totals = {z: (sums(i, z), sums(u, z)) for z in routes}
    ratios = {z: [F(x, y) for x, y in zip(ii, uu, strict=True)] for z, (ii, uu) in totals.items()}
    maxima = [max(row[k] for row in ratios.values()) for k in range(classes)]
    high = [max(uu[k] for _, uu in totals.values()) for k in range(classes)]
    table = [[0]*a for _ in range(n)]
    for r in range(n):
        for k in range(classes):
            residuals = [i[r][j][k] - maxima[k]*u[r][j][k] for j in range(a)]
            for j, x in enumerate(residuals):
                table[r][j] += (max(residuals)-x)*10**12 // high[k]
    by_route = {z: (100*sum(ratios[z])/classes, sum(hits[r][j] for r, j in enumerate(z)),
                    sum(table[r][j] for r, j in enumerate(z))) for z in routes}
    return 100*sum(maxima)/classes, by_route


def _check(b0, b1):
    n, a, classes = b0["I"].shape
    routes = list(product(range(a), repeat=n))
    u0, v0 = _oracle(b0, routes)
    u1, v1 = _oracle(b1, routes)
    out = envelope(b0, b1, _cert(b0), _cert(b1))
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert set(out) == {"evaluations", "upper", "witness", "best_key"}

    def combined(z):
        return tuple(x+y for x, y in zip(v0[z], v1[z], strict=True))

    choices = {name: min(routes, key=lambda z: (val(z)[2], -val(z)[1], z))
               for name, val in (("joint", combined), ("first", v0.get), ("second", v1.get))}
    choices.update({f"constant_{k}": (k,)*n for k in range(a)})
    assert set(out["evaluations"]) == set(choices)
    for name, z in choices.items():
        assert out["evaluations"][name] == dict(miou0=float(v0[z][0]), miou1=float(v1[z][0]),
                                               hits0=v0[z][1], hits1=v1[z][1],
                                               avg=float(combined(z)[0]/2))
    key = min(choices, key=lambda k: (-combined(choices[k])[0], -combined(choices[k])[1], choices[k]))
    assert out["best_key"] == key
    lower = combined(choices[key])[0]/2
    upper = (u0+u1)/2 - F(100*min(combined(z)[2] for z in routes), 2*classes*10**12)
    optimum = max(combined(z)[0] for z in routes)/2
    assert lower <= optimum <= upper
    assert F(str(out["upper"])) == F(math.ceil(upper*10**8), 10**8)
    assert F(str(out["witness"])) == F(math.floor(lower*10**8), 10**8)
    return out


def test_all_two_unit_two_arm_pairs_of_binary_error_panels():
    panels = []
    for x in product(range(2), repeat=4):
        errors = np.repeat(np.array(x).reshape(2, 2, 1), 2, axis=2)
        panels.append(_batch(errors, [[1, 4], [6, 3]]))
    for first, second in product(panels, repeat=2):
        _check(first, second)


def test_conflicting_seed_ceilings_are_not_simultaneously_achievable():
    b0 = _batch([[[0, 0], [1, 1]]], [[6, 2]], truth=(2, 2))
    b1 = _batch([[[1, 1], [0, 0]]], [[1, 6]], truth=(2, 2))
    assert _cert(b0)["upper"] == _cert(b1)["upper"] == 100
    out = _check(b0, b1)
    assert (out["witness"], out["upper"]) == (66.66666666, 66.66666667)
    ev = out["evaluations"]
    assert ev["first"] == ev["constant_0"]
    assert ev["second"] == ev["joint"] == ev["constant_1"]
    assert ev["joint"]["avg"] == float(F(200, 3))  # pooling pixels across seeds would give 60
    swapped = _check(b1, b0)
    assert swapped["upper"] == out["upper"]
    assert swapped["evaluations"]["first"]["hits1"] == ev["second"]["hits0"]


def test_best_achieved_miou_can_beat_joint_minimum_cost():
    # The poor extra arms raise the maximum union on seed zero only.
    b0 = _batch([[[0, 0], [4, 4], [12, 12], [12, 12], [12, 12]]], truth=(12, 12))
    b1 = _batch([[[3, 3], [0, 0], [3, 3], [3, 3], [3, 3]]], truth=(12, 12))
    out = _check(b0, b1)
    assert out["evaluations"]["joint"]["avg"] == 75
    assert out["witness"] == 80 and out["best_key"] == "first"
    assert out["upper"] == 83.33333334


def test_equal_cost_uses_corresponding_hits_then_lowest_arm():
    errors = np.zeros((1, 5, 2), dtype=int)
    b0 = _batch(errors, [[1, 5, 5, 4, 3]])
    b1 = _batch(errors, [[6, 0, 3, 4, 5]])
    out = _check(b0, b1)
    ev = out["evaluations"]
    assert ev["joint"] == ev["constant_2"]
    assert ev["first"] == ev["constant_1"]
    assert ev["second"] == ev["constant_0"]
    assert out["upper"] == out["witness"] == 100 and out["best_key"] == "joint"


def test_linked_noncontiguous_rows_void_and_non_crowded_images():
    i, j = np.indices((4, 5))
    errors = np.stack(((i+j) % 3, (2*i+j) % 4), axis=2)
    errors[3] = 0
    meta = dict(truth=[(4, 3), (6, 7), (3, 4), (0, 0)], targets=[6, 3, 7, 0])
    hits = np.array([[1, 3, 5, 4, 6], [3, 1, 2, 1, 2], [6, 4, 3, 7, 1], [0]*5])
    def panels(scenes):
        return (_batch(errors, hits, scenes=scenes, **meta),
                _batch(errors[:, ::-1], hits[:, ::-1], scenes=scenes, **meta))
    linked = _check(*panels([0, 1, 0, 2]))
    image = _check(*panels(range(4)))
    assert linked["evaluations"]["constant_0"]["hits0"] == 7
    assert linked["evaluations"]["constant_0"] == image["evaluations"]["constant_0"]


def test_full_class_count_readonly_batches_and_144_hits_per_linked_unit():
    row, k = np.indices((3, 150))
    truth = 1600 + k % 61
    truth[2, ::3] = 0
    batches = []
    for seed in (0, 1):
        arms = {}
        for j in (0, 1):
            # Every wrong pixel moves to the next class, including wraparound.
            out = np.minimum(truth, (k*(row+1) + 7*j + 3*seed) % 109)
            i, u = truth-out, truth+np.roll(out, 1, axis=1)
            arms[j] = dict(intersection=i, union=u, correct=i.sum(1), pixels=truth.sum(1),
                           hits=np.array([72-j, 72-j, 6-seed]), targets=np.array([72, 72, 6]))
        batch = cohort(arms, (0, 1), [0, 0, 1])
        for array in batch.values():
            array.setflags(write=False)
        batches.append(batch)
    assert batches[0]["hits"][0, 0] == 144
    out = _check(*batches)
    assert out["evaluations"]["constant_0"]["hits0"] == 150
    assert out["evaluations"]["constant_0"]["hits1"] == 149


@pytest.mark.parametrize("case", ["units", "targets", "pixels", "arms", "three", "truth", "negative",
                                  "unsigned", "masked", "float", "high", "sum", "wrong_cert",
                                  "upper", "cost", "shape", "missing"])
def test_malformed_or_incompatible(case):
    errors = np.zeros((3, 2, 2), dtype=np.int64)
    b0 = _batch(errors, scenes=[0, 1, 0])
    b1 = _batch(errors+1, scenes=[0, 1, 0])
    if case == "units":
        b1 = _batch(errors+1, scenes=[0, 0, 1])
    elif case == "targets":
        b1["targets"][0] += 1
    elif case == "pixels":
        b1 = _batch(errors, truth=(4, 4), scenes=[0, 1, 0])
    elif case == "arms":
        b1 = _batch(np.zeros((3, 5, 2)), scenes=[0, 1, 0])
    elif case == "three":
        b0 = b1 = _batch(np.zeros((3, 3, 2)))
    elif case == "truth":
        b1 = _batch(errors, truth=(2, 5), scenes=[0, 1, 0])
    elif case == "negative":
        b1["hits"][0, 0] = -1
    elif case == "unsigned":
        b1["hits"] = np.full((2, 2), 2**64-1, dtype=np.uint64)
    elif case == "masked":
        b1["hits"] = np.ma.array(b1["hits"], mask=True)
    elif case == "float":
        b1["hits"] = b1["hits"].astype(float)
    elif case == "high":
        b0 = b1 = _batch(errors, np.full((3, 2), 50), targets=[50]*3, scenes=[0]*3)
    elif case == "sum":
        h = np.array([72]*138 + [64])
        b0 = b1 = _batch(np.zeros((139, 2, 2)), np.column_stack((h, h)), targets=h)
    c0, c1 = _cert(b0), _cert(b1)
    if case == "wrong_cert":
        c0, c1 = c1, c0
    elif case == "upper":
        c1["upper"] += F(1, 10**20)
    elif case == "cost":
        c0["cost"][0, 1] += 1
    elif case == "shape":
        c0["cost"] = c0["cost"][:, :1]
    elif case == "missing":
        del c1["independent"]
    with pytest.raises(ValueError):
        envelope(b0, b1, c0, c1)
