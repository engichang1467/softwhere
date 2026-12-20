"""Exact synthetic two-seed witnesses, including a complete small routing oracle."""

from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from cap_score import score
from routing_bound import construct
from routing_cohorts import cohort


def _batch(errors, hits=None, targets=None, scenes=None, truth=(2400, 3200)):
    # Two-class confusion counts. A mistake moves to the other class.
    errors = np.array(errors, dtype=np.int64)
    n, arms, _ = errors.shape
    hits = np.zeros((n, arms), dtype=np.int64) if hits is None else np.asarray(hits)
    targets = np.full(n, 72) if targets is None else np.asarray(targets)
    data = {}
    for j in range(arms):
        inter = truth-errors[:, j]
        union = truth+errors[:, j, ::-1]
        data[j] = dict(intersection=inter, union=union, correct=inter.sum(1),
                       pixels=np.full(n, sum(truth)), hits=hits[:, j], targets=targets)
    return cohort(data, tuple(data), range(n) if scenes is None else scenes)


def _cert(b):
    return construct(b["I"], b["U"])


def _enumerate(b, cert):
    n, a, c = b["I"].shape
    row = np.arange(n)
    options = {}
    for z in product(range(a), repeat=n):
        ix = row, list(z)
        i, u = (b[k][ix].sum(0).tolist() for k in ("I", "U"))
        ratios = tuple(F(x, y) for x, y in zip(i, u, strict=True))
        options[z] = (100*sum(ratios)/c, int(b["hits"][ix].sum()),
                      sum(cert["cost"][ix].tolist()), ratios)
    # Independent class maxima admit a different complete route per class.
    independent = sum(max(v[3][k] for v in options.values()) for k in range(c))*100/c
    return independent, max(v[1] for v in options.values()), options


@pytest.mark.parametrize("arms", [2, 3, 4, 5])
def test_eight_parts_all_nine_weights_against_exhaustive_assignments(arms):
    h0 = np.array([[65, 0, 18, 35, 51], [60, 20, 1, 9, 28], [70, 10, 57, 67, 46]])
    h1 = np.array([[40, 49, 35, 46, 30], [46, 53, 51, 40, 39], [54, 37, 42, 45, 50]])
    i, j = np.indices((3, arms))
    b0 = _batch(np.stack((300*((i+2*j)%8), 270*((5*i+j)%10)), 2), h0[:, :arms])
    b1 = _batch(np.stack((250*((i+5*j+2)%9), 310*((i+3*j+1)%10)), 2), h1[:, :arms])
    c0, c1 = _cert(b0), _cert(b1)
    r0, r1 = F(139, 3), F(193, 4)
    u0, high0, a = _enumerate(b0, c0)
    u1, high1, b = _enumerate(b1, c1)
    feasible = [z for z in a if high0-a[z][1] <= 99 and high1-b[z][1] <= 19]
    assert 0 < len(feasible) < len(a)
    for w in range(9):
        cost, z = min((w*a[k][2] + (8-w)*b[k][2], k) for k in feasible)
        out = score(b0, b1, c0, c1, w, cost, np.array(z), (r0, r1))
        ceiling = (w*(u0-r0) + (8-w)*(u1-r1) - F(100*cost, 2*10**12))/8
        assert out == dict(miou0=a[z][0], miou1=b[z][0], hits0=a[z][1], hits1=b[z][1],
                           attained=min(a[z][0]-r0, b[z][0]-r1), ceiling=ceiling)
        assert all(type(out[k]) is F for k in ("miou0", "miou1", "attained", "ceiling"))
        assert type(out["hits0"]) is type(out["hits1"]) is int
        best_min = max(min(a[k][0]-r0, b[k][0]-r1) for k in feasible)
        best_weighted = max((w*(a[k][0]-r0)+(8-w)*(b[k][0]-r1))/8 for k in feasible)
        assert out["attained"] <= best_min <= best_weighted <= ceiling


def test_zero_weight_still_counts_the_other_actual_margin_and_grid_is_subtracted():
    a = _batch([[[0, 0], [1, 1]]], truth=(2, 2), targets=[0])
    b = _batch([[[1, 1], [0, 0]]], truth=(2, 2), targets=[0])
    ca, cb = _cert(a), _cert(b)
    refs = F(60), F(90)
    left = score(a, b, ca, cb, 8, 0, [0], refs)
    right = score(a, b, ca, cb, 0, 0, (1,), refs)
    assert (left["ceiling"], left["attained"]) == (40, F(-170, 3))
    assert (right["ceiling"], right["attained"]) == (10, F(-80, 3))
    cost = np.int64(4*cb["cost"][0, 0])
    mid = score(a, b, ca, cb, np.uint64(4), cost, np.array([0], np.uint64), refs)
    assert mid["attained"] < mid["ceiling"] < 0
    assert mid["miou0"] - refs[0] > mid["ceiling"]  # no separate-seed bound
    tiny = F(np.int64(1), np.int64(10**18))
    out = score(a, b, ca, cb, 8, 0, [0], (tiny, F(0)))
    assert out["ceiling"] == F(100) - F(1, 10**18)


def _floor_panels():
    # Synthetic counts with exactly the two supplied maxima. Arm one has
    # perfect dense counts and spends both budgets down to the last hit.
    n = 73
    targets = np.full(n, 116)
    targets[0] += 21
    assert targets.sum() == 8489
    errors = np.full((n, 5, 2), 100)
    errors[:, 1] = 0
    h0 = np.tile(np.array([72]*72+[9])[:, None], (1, 5))
    h1 = np.tile(np.array([72]*70+[60, 0, 0])[:, None], (1, 5))
    h0[:2, 1] -= [60, 39]
    h1[0, 1] -= 19
    return _batch(errors, h0, targets), _batch(errors, h1, targets)


def test_full_denominator_equality_and_off_by_one_in_zero_weight_seed():
    a, b = _floor_panels()
    ca, cb = _cert(a), _cert(b)
    route = np.ones(73, dtype=np.int64)
    refs = F(99), F(98)
    assert score(a, b, ca, cb, 3, 0, route, refs) == dict(
        miou0=100, miou1=100, hits0=5094, hits1=5081, attained=1, ceiling=F(13, 8))
    for batch, w in ((a, 0), (b, 8)):
        batch["hits"][0, 1] -= 1
        with pytest.raises(ValueError, match="hit constraint"):
            score(a, b, ca, cb, w, 0, route, refs)
        batch["hits"][0, 1] += 1
    a["hits"][-1, :] += 1  # move the maximum and selected count together
    with pytest.raises(ValueError, match="floors"):
        score(a, b, ca, cb, 4, 0, route, refs)


def test_full_150_class_weighted_cost_cap_and_negative_margins():
    # A cyclic class permutation has no correct pixels. Only this arm
    # meets the second seed's hit constraint, at the largest row cost.
    data = {}
    for j in range(5):
        i = np.full((1, 150), 0 if j == 4 else 8)
        data[j] = dict(intersection=i, union=16-i, correct=i.sum(1), pixels=np.array([1200]),
                       hits=np.array([72 if j == 4 else 0]), targets=np.array([72]))
    b = cohort(data, tuple(data), [0])
    c = _cert(b)
    cost = 1_200_000_000_000_000
    assert 8*int(c["cost"][0, 4]) == cost
    out = score(b, b, c, c, 4, cost, [4], (F(100), F(50)))
    assert out == dict(miou0=0, miou1=0, hits0=72, hits1=72, attained=-100, ceiling=-75)


def test_one_choice_per_linked_scene_and_integer_hits():
    e = np.array([[[1, 2], [0, 0]], [[0, 0], [2, 1]], [[3, 3], [0, 0]]])
    b = _batch(e, [[0, 72], [5, 1], [0, 72]], targets=[72, 5, 72], scenes=[0, 1, 0])
    c = _cert(b)
    for array in b.values():
        array.setflags(write=False)
    out = score(b, b, c, c, 4, 0, [1, 0], (F(100), F(100)))
    assert out["hits0"] == out["hits1"] == 144
    assert out["attained"] == out["ceiling"] == 0
    with pytest.raises(ValueError):
        score(b, b, c, c, 4, 0, [1, 0, 1], (F(100), F(100)))


@pytest.mark.parametrize("key,bad", [
    ("w", -1), ("w", 9), ("w", True), ("w", 4.0),
    ("minimum_cost", 1), ("minimum_cost", -1), ("minimum_cost", 0.0),
    ("minimum_cost", np.uint64(2**64-1)), ("minimum_cost", False),
    ("route", [False]), ("route", [2]), ("route", [-1]), ("route", [0, 1]),
    ("route", np.array([0.0])), ("route", np.array([[0]])),
    ("route", np.array([2**64-1], dtype=np.uint64)), ("route", np.ma.array([0], mask=True)),
    ("refs", (F(1),)), ("refs", (F(2), 1.0)), ("refs", (F(0), F(101))),
    ("refs", (F(-1), F(0))), ("refs", [F(0), F(0)])])
def test_invalid_arguments(key, bad):
    b = _batch([[[0, 0], [1, 2]]])
    c = _cert(b)
    kwargs = dict(w=4, minimum_cost=0, route=[0], refs=(F(1), F(2)))
    kwargs[key] = bad
    with pytest.raises(ValueError):
        score(b, b, c, c, **kwargs)


@pytest.mark.parametrize("case", ["stale", "large", "upper", "targets", "units", "hits", "n"])
def test_wrong_batch_or_invalid_certificate(case):
    e = np.zeros((3, 2, 2), dtype=np.int64)
    a, b = (_batch(e, scenes=[0, 1, 0]) for _ in range(2))
    ca, cb = _cert(a), _cert(b)
    if case == "stale":
        cb = _cert(_batch(e+1, scenes=[0, 1, 0]))
    elif case == "large":
        cb["cost"][0, 0] = np.iinfo(np.int64).max
    elif case == "upper":
        cb["upper"] -= F(1, 10**20)
    elif case == "targets":
        b["targets"][0] += 1
    elif case == "units":
        b = _batch(e, scenes=[0, 0, 1])
    elif case == "hits":
        b["hits"][0, 1] = -1
    elif case == "n":
        a = b = _batch(np.zeros((2020, 2, 2), dtype=np.int64))
        ca = cb = _cert(a)
    with pytest.raises(ValueError):
        score(a, b, ca, cb, 4, 0, np.zeros(len(a["I"]), dtype=int), (F(0), F(0)))
