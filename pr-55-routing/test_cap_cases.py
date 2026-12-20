"""Pure synthetic, exhaustive checks independent of any routing solver."""

from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from cap_cases import case, exact_grid


def _batch(seed, a=3):
    truth = np.array([[4, 5, 6], [7, 8, 6], [6, 4, 4]], np.int64)
    # Synthetic errors move each wrong pixel to the next class cyclically.
    errors = np.array([[[(3*r+2*j+seed+k*j+k) % 4 for k in range(3)]
                        for j in range(a)] for r in range(3)], np.int64)
    i = truth[:, None, :] - errors
    u = truth[:, None, :] + np.roll(errors, 1, axis=2)
    hits = ([[6, 4, 5, 3, 4], [5, 7, 6, 5, 6], [5, 8, 7, 8, 6]] if seed == 0 else
            [[4, 6, 5, 3, 3], [7, 4, 5, 6, 5], [9, 6, 7, 5, 8]])
    return dict(I=i, U=u, hits=np.array(hits, np.int64)[:, :a],
                targets=np.array([6, 7, 9], np.int64), correct=i.sum(2),
                pixels=np.repeat(truth.sum(1)[:, None], a, 1), unit=np.array([0, 1, 0, 2]))


def _total(x, z):
    return sum(int(x[r, j]) for r, j in enumerate(z))


def _cert(batch):
    """Construct each class optimum by enumeration and Python integer arithmetic."""
    i, u = batch["I"], batch["U"]
    n, a, c = i.shape
    routes = list(product(range(a), repeat=n))
    classes, xs, ys = [], [], []
    costs = np.zeros((n, a), np.int64)
    lower = np.zeros_like(costs)
    independent = F()
    for k in range(c):
        ix, ux = i[:, :, k].tolist(), u[:, :, k].tolist()
        totals = [(sum(ix[r][j] for r, j in enumerate(z)), sum(ux[r][j] for r, j in enumerate(z)))
                  for z in routes]
        best = max(range(len(routes)), key=lambda j: F(*totals[j]))
        x, y = totals[best]
        xs.append(x)
        ys.append(y)
        classes.append(routes[best])
        independent += F(100*x, c*y)
        for table, bound in ((costs, max), (lower, min)):
            denom = y*sum(bound(v) for v in ux)
            for r in range(n):
                values = [y*ia-x*ua for ia, ua in zip(ix[r], ux[r], strict=True)]
                for j, v in enumerate(values):
                    table[r, j] += ((max(values)-v)*10**12)//denom
    penalty = F(100*min(_total(costs, z) for z in routes), c*10**12)
    return dict(A=np.array(xs, np.int64), B=np.array(ys, np.int64),
                classes=np.array(classes, np.int64).T, cost=costs, lower_cost=lower,
                independent=independent, upper=independent-penalty)


def _actual(batch, z):
    c = batch["I"].shape[2]
    return F(100, c)*sum(F(_total(batch["I"][:, :, k], z), _total(batch["U"][:, :, k], z))
                        for k in range(c))


@pytest.mark.parametrize("a", [2, 3, 4, 5])
def test_all_routes_both_floors_and_exact_upper_at_all_weights(a):
    b0, b1 = _batch(0, a), _batch(1, a)
    c0, c1 = _cert(b0), _cert(b1)
    assert np.any(c1["lower_cost"] != c1["cost"])
    for d in (b0, b1, c0, c1):
        for value in d.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
    routes = list(product(range(a), repeat=3))
    counts = [(_total(b0["hits"], z), _total(b1["hits"], z)) for z in routes]
    achieved = [(_actual(b0, z), _actual(b1, z)) for z in routes]
    high0, high1 = map(max, zip(*counts))
    for f0, f1 in ((0, 0), (high0, high1), (high0-3, high1-5), (high0+1, high1-1)):
        feasible = [j for j, (x, y) in enumerate(counts) if x >= f0 and y >= f1]
        if f0 == high0 and f1 == high1:
            assert not feasible
        for weight in range(9):
            d0, d1, cost, cap0, cap1 = case(b0, b1, c0, c1, f0, f1, weight)
            assert all(x.shape == (3, a) and x.dtype == np.int64 for x in (d0, d1, cost))
            assert type(cap0) is type(cap1) is int
            assert (cap0, cap1) == (high0-f0, high1-f1)
            seen = []
            for j, z in enumerate(routes):
                x, y = counts[j]
                assert _total(d0, z) == high0-x
                assert _total(d1, z) == high1-y
                assert _total(cost, z) == (weight*_total(c0["cost"], z)
                                           + (8-weight)*_total(c1["cost"], z))
                if _total(d0, z) <= cap0 and _total(d1, z) <= cap1:
                    seen.append(j)
            assert seen == feasible
            if feasible:
                best = min(feasible, key=lambda j: _total(cost, routes[j]))
                penalty = F(100*_total(cost, routes[best]), 3*10**12)
                upper = (weight*c0["independent"] + (8-weight)*c1["independent"] - penalty)/8
                scores = [(weight*x+(8-weight)*y)/8 for x, y in achieved]
                assert scores[best] <= max(scores[j] for j in feasible) <= upper <= 100


def _extreme(c, size):
    x = np.full((1, c), size, np.int64)
    return dict(I=np.stack((x, 0*x), 1), U=np.stack((x, 2*x), 1), hits=np.array([[144, 44]]),
                targets=np.array([144]), correct=np.array([[size*c, 0]]),
                pixels=np.full((1, 2), size*c, np.int64), unit=np.array([0, 0]))


@pytest.mark.parametrize("c, size", [(2, 125000), (150, 1700)])
def test_scaled_product_beyond_int64_and_maximum_weighted_cost(c, size):
    batch = _extreme(c, size)
    cert = _cert(batch)
    unsigned = {k: v.astype(np.uint64) for k, v in batch.items()}
    d0, d1, cost, l0, l1 = case(batch, unsigned, cert, cert, np.uint64(44), 145, np.int32(3))
    assert (l0, l1) == (100, -1)
    assert d0.tolist() == d1.tolist() == [[0, 100]]
    assert cost.tolist() == [[0, 8*c*10**12]]
    assert cost.dtype == d0.dtype == d1.dtype == np.int64
    with pytest.raises(ValueError, match="solver domain"):
        case(batch, unsigned, cert, cert, 43, 44, 4)


def test_no_crowded_support_and_tied_arms():
    b = _batch(0, 2)
    b["targets"][:] = 0
    b["hits"][:] = 0
    for k in ("I", "U", "correct"):
        b[k][:, 1] = b[k][:, 0]
    cert = _cert(b)
    d0, d1, cost, l0, l1 = case(b, b, cert, cert, 0, 1, 4)
    assert (l0, l1) == (0, -1)
    assert not any(x.any() for x in (d0, d1, cost))



@pytest.mark.parametrize("wrong", ["A", "B", "classes", "picks", "cost", "negative", "lower", "shape",
                                   "dtype", "mask", "uint", "independent", "upper", "other_seed"])
def test_reject_crossed_or_malformed_certificates_even_at_zero_weight(wrong):
    a, b = _batch(0), _batch(1)
    ca, cb = _cert(a), _cert(b)
    if wrong == "A":
        ca["A"][0] += 1
    elif wrong == "B":
        ca["B"][0] = 0
    elif wrong == "classes":
        ca["classes"][0, 0] = 3
    elif wrong == "picks":
        ca["classes"][:] = (ca["classes"]+1) % 3
    elif wrong == "cost":
        # Change a nonminimal charge, keeping the published bound identical.
        row = next(r for r in range(3) if np.ptp(ca["cost"][r]) > 1)
        ca["cost"][row, ca["cost"][row].argmax()] -= 1
    elif wrong == "negative":
        ca["cost"][1, 1] = -1
    elif wrong == "lower":
        ca["lower_cost"][0, 1] = -1
    elif wrong == "shape":
        ca["cost"] = ca["cost"][:, :1]
    elif wrong == "dtype":
        ca["A"] = ca["A"].astype(float)
    elif wrong == "mask":
        ca["B"] = np.ma.array(ca["B"])
    elif wrong == "uint":
        ca["cost"] = ca["cost"].astype(np.uint64)
    elif wrong == "independent":
        ca["independent"] = float(ca["independent"])
    elif wrong == "upper":
        ca["upper"] += F(1, 10**15)
    elif wrong == "other_seed":
        ca = cb
    with pytest.raises(ValueError):
        case(a, b, ca, cb, 0, 0, 0)


@pytest.mark.parametrize("bad", ["unit", "targets", "pixels", "wrong_class", "overhit", "arm_count",
                                 "missing", "overflow", "unsupported", "labels", "hit_max", "hit_total"])
def test_check_domains_support_and_partition(bad):
    a, b = _batch(0), _batch(1)
    ca, cb = _cert(a), _cert(b)
    if bad == "unit":
        b["unit"][:] = [0, 1, 2, 0]
    elif bad == "targets":
        b["targets"][0] += 1
    elif bad == "pixels":
        b["I"][0, :, 0] += 1
        b["U"][0, :, 0] += 1
        b["pixels"][0, :] += 1
        b["correct"][0, :] += 1
        cb = _cert(b)
    elif bad == "wrong_class":
        for k in ("I", "U"):
            b[k] = np.concatenate((b[k][:, :, :1], b[k][:, :, 1:].sum(2, keepdims=True)), axis=2)
    elif bad == "overhit":
        b["hits"][0, 0] = 7
    elif bad == "arm_count":
        b = _batch(1, 5)
        cb = _cert(b)
    elif bad == "missing":
        del b["pixels"]
    elif bad == "overflow":
        b["hits"] = b["hits"].astype(np.uint64)
        b["hits"][0, 0] = 2**64-1
    elif bad == "unsupported":
        for k in ("I", "U"):
            b[k] = np.pad(b[k], ((0, 0), (0, 0), (0, 1)))
    elif bad == "labels":
        a, b = _extreme(2, 20), _extreme(2, 20)
        b["I"][0, 0] = [21, 19]
        b["U"][0, 0] = [21, 19]
        ca, cb = _cert(a), _cert(b)
    elif bad == "hit_max":
        a, b = _extreme(2, 20), _extreme(2, 20)
        for r in (a, b):
            r["unit"] = np.array([0, 0, 0])
            r["targets"][0] = 145
        b["hits"][0, 0] = 145
        ca, cb = _cert(a), _cert(b)
    elif bad == "hit_total":
        a, b = _extreme(2, 20), _extreme(2, 20)
        for r in (a, b):
            for k in r:
                r[k] = np.repeat(r[k], 70, axis=0)
            r["unit"] = np.repeat(np.arange(70), 2)
    with pytest.raises(ValueError):
        case(a, b, ca, cb, 10_000 if bad == "hit_total" else 50, 10_000 if bad == "hit_total" else 50, 8)


@pytest.mark.parametrize("f0, f1, w", [(0, 0, -1), (0, 0, 9), (0, 0, 4.), (0, 0, True),
                                      (-1, 0, 0), (True, 0, 0), (0, 1., 4), (0, 2**64, 4)])
def test_reject_bad_scalars(f0, f1, w):
    b = _batch(0)
    c = _cert(b)
    with pytest.raises(ValueError):
        case(b, b, c, c, f0, f1, w)


def _grid():
    return SimpleNamespace(arms={"grid": dict(
        intersection=np.array([[1, 0, 0], [0, 2, 0], [2, 1, 0]], np.uint8),
        union=np.array([[1, 0, 0], [1, 4, 1], [3, 3, 1]], np.uint64))})


def test_exact_grid_pools_before_division_retaining_positive_union_zero_iou():
    grid = _grid()
    value = exact_grid(grid)
    assert type(value) is F
    assert value == F(100, 3)*(F(3, 5)+F(3, 7))
    grid.arms["grid"]["intersection"] = np.full((10, 1), 200, np.uint8)
    grid.arms["grid"]["union"] = np.full((10, 1), 255, np.uint8)
    assert exact_grid(grid) == F(100*200, 255)


@pytest.mark.parametrize("bad", ["missing", "unsupported", "mask", "width", "height", "empty",
                                 "bool", "float", "excess", "overflow", "signed", "order"])
def test_reject_malformed_grid(bad):
    panel = _grid()
    grid = panel.arms["grid"]
    if bad == "missing":
        del panel.arms["grid"]
    elif bad == "unsupported":
        grid["union"][:, 2] = 0
    elif bad == "mask":
        grid["intersection"] = np.ma.array(grid["intersection"])
    elif bad == "width":
        grid["union"] = grid["union"][:, :2]
    elif bad == "height":
        grid["intersection"] = np.zeros((2020, 3), np.int64)
    elif bad == "empty":
        grid["intersection"] = np.zeros((0, 3), np.int64)
    elif bad == "bool":
        grid["intersection"] = grid["intersection"].astype(bool)
    elif bad == "float":
        grid["union"] = grid["union"].astype(np.float64)
    elif bad == "excess":
        grid["union"][:] = 200_000_000
    elif bad == "overflow":
        grid["union"][0, 1] = np.iinfo(np.uint64).max
    elif bad == "signed":
        grid["intersection"] = grid["intersection"].astype(np.int64)
        grid["intersection"][1, 0] = -1
    elif bad == "order":
        grid["intersection"][0, 0] = 2
    with pytest.raises(ValueError):
        exact_grid(panel)


def test_five_arm_row_ceiling_and_budget_endpoints():
    def make(n):
        p = np.ones((n, 5), np.int64)
        batch = dict(I=p[:, :, None], U=p[:, :, None], hits=np.zeros_like(p),
                     pixels=p, correct=p, targets=np.full(n, 6, np.int64),
                     unit=np.arange(n, dtype=np.int64))
        cert = dict(A=np.array([n], np.int64), B=np.array([n], np.int64),
                    classes=np.zeros((n, 1), np.int64), cost=np.zeros_like(p),
                    lower_cost=np.zeros_like(p), upper=F(100), independent=F(100))
        return batch, cert

    left, c0 = make(2019)
    right, c1 = make(2019)
    left["hits"][0:128, 1] = 6
    right["hits"][-200:, 3] = 6
    d0, d1, cost, l0, l1 = case(left, right, c0, c1, 6*128-99, 6*200-19, 3)
    assert (l0, l1) == (99, 19) and cost.shape == (2019, 5) and not cost.any()
    assert np.all(d0[:128, 1] == 0) and np.all(d1[-200:, 3] == 0)
    assert int(d0.max(1).sum()) == 6*128 and int(d1.max(1).sum()) == 6*200
    over, cert = make(2020)
    with pytest.raises(ValueError, match="dimensions"):
        case(over, over, cert, cert, 0, 0, 0)
