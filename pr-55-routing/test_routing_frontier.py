"""Exhaustive small synthetic witnesses and exact dual checks. No saved inputs."""

from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest

from routing_frontier import constrained, frontier


def _all_routes(cost, hits):
    # Independent oracle over complete assignments, never local hulls.
    n, a = cost.shape
    return [(sum(int(cost[i, j]) for i, j in enumerate(z)),
             sum(int(hits[i, j]) for i, j in enumerate(z)), z)
            for z in product(range(a), repeat=n)]


def _check_exhaustive(cost, hits):
    choices = _all_routes(cost, hits)
    prices = {Fraction(0)}
    for (c, h, _), (d, k, _) in combinations(choices, 2):
        if h != k and (d-c)*(k-h) > 0:
            prices.add(Fraction(d-c, k-h))
    endpoints, prices = [], sorted(prices)
    for p in prices:
        c, h, z = min(choices, key=lambda row: (row[0]*p.denominator - row[1]*p.numerator,
                                                -row[1], row[2]))
        if not endpoints or endpoints[-1][1] != z:
            endpoints.append(((p.numerator, p.denominator), z))
    out = frontier(cost, hits)
    assert set(out) == {"routes", "penalties"}
    assert list(zip(out["penalties"], map(tuple, out["routes"]), strict=True)) == endpoints
    maximum = max(h for _, h, _ in choices)
    for m in range(maximum + 2):
        actual = constrained(cost, hits, m)
        feasible = [c for c, h, _ in choices if h >= m]
        if not feasible:
            assert actual is None
            continue
        # Evaluate the lower envelope directly at every pairwise intersection.
        values = [Fraction(min(c*p.denominator + p.numerator*(m-h) for c, h, _ in choices),
                           p.denominator) for p in prices]
        best = max(values)
        assert actual == (best, prices[values.index(best)])
        assert all(type(v) is Fraction for v in actual)
        assert best <= min(feasible)


def test_every_two_unit_two_arm_panel_with_counts_and_costs_through_two():
    for values in product(range(3), repeat=8):
        cost, hits = np.array(values, dtype=np.int64).reshape(2, 2, 2)
        _check_exhaustive(cost, hits)


def test_all_assignments_for_more_arms_with_duplicates_and_nonzero_minima():
    for n, a in ((1, 5), (2, 5), (3, 4), (4, 3)):
        i, j = np.indices((n, a))
        _check_exhaustive(3 + (5*i + j*j + i*j) % 11, (j*7 + i*i + 2*i*j) % 8)


def test_simultaneous_and_collinear_switches_ties_and_snapshot_ownership():
    cost = np.array([[0, 2, 4, 4, 9], [2, 0, 9, 5, 2], [6, 6, 7, 6, 12], [4, 3, 10, 3, 14]])
    hits = np.array([[0, 1, 2, 2, 4], [1, 0, 3, 2, 1], [1, 4, 4, 4, 4], [0, 0, 0, 0, 0]])
    cost.setflags(write=False)
    hits.setflags(write=False)
    out = frontier(cost, hits)
    assert out["penalties"] == [(0, 1), (2, 1), (5, 2), (3, 1), (4, 1)]
    assert all(type(x) is int for p in out["penalties"] for x in p)
    assert all(z.dtype == np.int64 and z.shape == (4,) for z in out["routes"])
    assert [z.tolist() for z in out["routes"]] == [
        [0, 1, 1, 1], [2, 0, 1, 1], [4, 0, 1, 1], [4, 3, 1, 1], [4, 2, 1, 1]]
    assert not any(np.shares_memory(x, y) for x, y in combinations(out["routes"], 2))
    assert constrained(cost, hits, 4) == (9, 0)
    assert constrained(cost, hits, 7) == (15, 2)
    assert constrained(cost, hits, np.int64(8)) == (Fraction(35, 2), Fraction(5, 2))
    assert constrained(cost, hits, 11) == (27, 4)
    assert constrained(cost, hits, 12) is None


def test_unsupported_pareto_point_is_feasible_but_dual_has_strict_gap():
    cost, hits = np.array([[0, 3, 4]]), np.array([[0, 1, 2]])
    assert [z.item() for z in frontier(cost, hits)["routes"]] == [0, 2]
    assert constrained(cost, hits, 1) == (2, 2)
    assert min(c for c, h, _ in _all_routes(cost, hits) if h >= 1) == 3
    assert constrained(cost, hits, Fraction(3, 2)) == (3, 2)


def test_exact_near_coincident_prices_and_unsigned_decreasing_columns():
    scale = 10**12
    cost = np.array([[143*scale+1, 0], [144*scale+1, 0]], dtype=np.uint64)
    hits = np.array([[143, 0], [144, 0]], dtype=np.uint64)
    out = frontier(cost, hits)
    assert out["penalties"] == [(0, 1), (144*scale+1, 144), (143*scale+1, 143)]
    assert [r.tolist() for r in out["routes"]] == [[1, 1], [1, 0], [0, 0]]
    assert constrained(cost, hits, np.uint64(144)) == (144*scale+1, Fraction(144*scale+1, 144))
    assert constrained(cost, hits, np.uint64(2**64-1)) is None
    small = Fraction(np.int64(1), np.int64(10**18))
    assert constrained(cost, hits, small) == (Fraction(144*scale+1, 144*10**18),
                                              Fraction(144*scale+1, 144))


def test_maximum_shape_cross_products_exceed_int64_but_exact_dual_is_safe():
    unit = 150*10**12
    cost = np.tile([unit, unit-1, unit, unit, unit], (2500, 1))
    hits = np.tile([144, 0, 144, 0, 0], (2500, 1))
    out = frontier(cost, hits)
    assert out["penalties"] == [(0, 1), (1, 144)]
    assert (out["routes"][0] == 1).all() and (out["routes"][1] == 0).all()
    assert constrained(cost, hits, 359999) == (2500*unit-Fraction(1, 144), Fraction(1, 144))


def test_subtracting_dual_from_independent_iou_ceilings_is_optimistic():
    # Each row is a pair of complete arms. Compute the independent class
    # ceilings by exhaustive enumeration and use the given floor convention.
    inter = (((4, 1), (0, 4)), ((2, 2), (1, 3)))
    union = (((5, 2), (3, 5)), ((3, 4), (2, 4)))
    hits = np.array([[0, 1], [1, 3]])
    choices = list(product(range(2), repeat=2))

    def totals(z, k):
        return tuple(sum(table[i][j][k] for i, j in enumerate(z)) for table in (inter, union))

    cost = np.zeros_like(hits)
    ceiling = Fraction(0)
    for k in range(2):
        options = [totals(z, k) for z in choices]
        a, b = max(options, key=lambda pair: Fraction(*pair))
        ceiling += Fraction(a, b)
        high = max(u for _, u in options)
        for i in range(2):
            scores = [b*inter[i][j][k] - a*union[i][j][k] for j in range(2)]
            for j in range(2):
                cost[i, j] += 10**12 * (max(scores)-scores[j]) // (b*high)
    # Class optima 6/8 and 7/9 favor opposite arms on both units.
    assert ceiling == Fraction(3, 4) + Fraction(7, 9)
    assert cost.tolist() == [[74_074_074_074, 312_500_000_000], [111_111_111_111, 31_250_000_000]]
    for threshold in range(5):
        bound, _ = constrained(cost, hits, threshold)
        best = max(sum(Fraction(*totals(z, k)) for k in range(2))
                   for _, h, z in _all_routes(cost, hits) if h >= threshold)
        assert 50*best <= 50*(ceiling-bound/10**12) <= 50*ceiling
        assert bound == (105_324_074_074 if threshold <= 3 else 343_750_000_000)


@pytest.mark.parametrize("shape", [(0, 2), (2501, 2), (3, 1), (1, 6), (2,), (2, 3, 1)])
def test_invalid_shapes(shape):
    raw = np.zeros(shape, dtype=np.int64)
    with pytest.raises(ValueError):
        frontier(raw, raw)


@pytest.mark.parametrize("bad", [
    np.array([[1.0, 2.0]]), np.array([[True, False]]), np.array([[-1, 0]]),
    np.array([[2**64-1, 1]], dtype=np.uint64), np.zeros((2, 2), dtype=int),
    np.ma.array([[3, 4]], mask=[[False, True]]),
])
def test_invalid_or_unaligned_inputs(bad):
    valid = np.array([[0, 1]])
    with pytest.raises(ValueError):
        frontier(bad, valid)
    with pytest.raises(ValueError):
        constrained(valid, bad, 1)


def test_domain_endpoints_and_invalid_threshold_types():
    valid = np.array([[0, 1]])
    with pytest.raises(ValueError):
        frontier(np.array([[0, 150*10**12+1]]), valid)
    with pytest.raises(ValueError):
        constrained(valid, np.array([[0, 145]]), 0)
    for m in (True, np.bool_(False), 1.0, None, "1"):
        with pytest.raises(ValueError):
            constrained(valid, valid, m)
