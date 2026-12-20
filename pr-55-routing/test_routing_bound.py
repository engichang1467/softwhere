"""Exact synthetic routing checks by exhaustive enumeration, no fitted data."""

from fractions import Fraction
from itertools import product
from math import floor

import numpy as np
import pytest

from routing_bound import construct


def _enumerate(i, u):
    """Enumerate feasible complete routes and their exact per-class results."""
    n, arms, c = i.shape
    totals, ratios = {}, {}
    for z in product(range(arms), repeat=n):
        a, b = [[sum(int(x[row, arm, k]) for row, arm in enumerate(z)) for k in range(c)]
                for x in (i, u)]
        totals[z] = (a, b)
        ratios[z] = [Fraction(x, y) for x, y in zip(a, b)]
    return totals, ratios


def _check(i, u):
    n, arms, c = i.shape
    totals, ratios = _enumerate(i, u)
    # First maximizing tuple in lexicographic order, even if totals differ.
    winners = [max(ratios, key=lambda z: ratios[z][k]) for k in range(c)]
    best = [ratios[z][k] for k, z in enumerate(winners)]
    hi = [max(b[k] for _, b in totals.values()) for k in range(c)]
    lo = [min(b[k] for _, b in totals.values()) for k in range(c)]
    got = construct(i, u)
    assert set(got) == {"A", "B", "classes", "cost", "lower_cost", "upper", "independent"}
    for name in ("A", "B", "classes", "cost", "lower_cost"):
        assert got[name].dtype == np.int64
    for name in ("independent", "upper"):
        assert type(got[name]) is Fraction
    assert got["independent"] == 100*sum(best)/c
    np.testing.assert_array_equal(got["classes"], np.array(winners).T)
    for key, index in (("A", 0), ("B", 1)):
        np.testing.assert_array_equal(got[key], [totals[z][index][k] for k, z in enumerate(winners)])

    # Recover loss/B independently from changing ONE action in each
    # optimal complete route and measuring its exact drop times new union.
    regret = {}
    for row, arm, k in product(range(n), range(arms), range(c)):
        z = list(winners[k])
        z[row] = arm
        changed = tuple(z)
        regret[row, arm, k] = (best[k] - ratios[changed][k]) * totals[changed][1][k]
    for name, den in (("cost", hi), ("lower_cost", lo)):
        table = [[sum(floor(10**12*regret[row, arm, k]/den[k]) for k in range(c))
                  for arm in range(arms)] for row in range(n)]
        np.testing.assert_array_equal(got[name], table)
    for z, r in ratios.items():
        for k in range(c):
            drop = sum(regret[row, arm, k] for row, arm in enumerate(z))
            assert best[k] - r[k] == drop/totals[z][1][k]
    # Independently minimize the penalty over whole routes.
    penalty = min(sum(int(got["cost"][row, arm]) for row, arm in enumerate(z)) for z in ratios)
    assert got["upper"] == 100*(sum(best) - Fraction(penalty, 10**12))/c
    optimum = max(100*sum(r)/c for r in ratios.values())
    assert optimum <= got["upper"] <= got["independent"] <= 100
    for key in ("lower_cost", "cost"):
        z = tuple(got[key].argmin(axis=1))
        assert 0 <= 100*sum(ratios[z])/c <= optimum
    return got, optimum


@pytest.mark.parametrize("n,arms,c", [(1, 2, 1), (2, 5, 4), (3, 4, 6), (4, 3, 3), (6, 2, 7)])
def test_every_route_mixed_unions_and_noncontiguous_inputs(n, arms, c):
    x, y, k = np.indices((n, arms, c))
    u = (7*x*y + 5*x + 3*y + k*k + 2*k*y) % 11
    u[0] += 1
    i = (2*y + k + 5*x + 3*x*k + 7*y*k) % (u+1)
    i = i.astype(np.uint32)[..., ::-1]
    u = u.astype(np.int32)[..., ::-1]
    i.flags.writeable = u.flags.writeable = False
    _check(i, u)


def test_independent_maxima_incompatible_but_joint_bound_tight():
    i = np.array([[[4, 0], [0, 4]]])
    u = np.full_like(i, 4)
    got, optimum = _check(i, u)
    assert got["independent"] == 100
    assert got["upper"] == optimum == 50
    np.testing.assert_array_equal(got["cost"], [[10**12, 10**12]])
    assert got["lower_cost"].argmin(axis=1).item() == 0


def test_per_class_floor_first_and_no_final_rounding():
    i = np.array([[[2, 0], [0, 2], [0, 0]]])
    got, optimum = _check(i, np.full_like(i, 3))
    assert got["cost"][0, 2] == 2*(2*10**12 // 3) < 4*10**12 // 3
    assert got["upper"] - optimum == Fraction(1, 30_000_000_000)
    assert optimum == Fraction(100, 3)


def test_ratio_ties_replace_earlier_higher_numerator_with_first_arm():
    got, optimum = _check(np.array([[[1], [3], [2]]]), np.array([[[2], [6], [4]]]))
    assert got["upper"] == optimum == 50
    assert got["A"].item() == 1 and got["B"].item() == 2
    assert got["classes"].item() == 0 and not got["cost"].any()


@pytest.mark.parametrize("numerator", [0, 2, 7])
def test_identical_arms_and_empty_units_retained(numerator):
    u = np.full((3, 3, 4), 7, np.uint16)
    i = np.full_like(u, numerator)
    u[1] = i[1] = 0
    got, optimum = _check(i, u)
    assert got["upper"] == got["independent"] == optimum == Fraction(100*numerator, 7)
    assert not got["classes"].any()
    assert not got["lower_cost"].any()


def test_different_denominators_and_tiny_residual_near_cap():
    # Neighboring rational ratios separated by exactly one in cross product.
    # The larger numerator is optimal here. Reverse the arms to expose
    # accidental ties in an FP64 comparison.
    m = 1_200_000_000
    i = np.array([[[m-2], [m-1], [0]]], np.uint64)
    u = np.array([[[m-1], [m], [m]]], np.uint64)
    got, optimum = _check(i, u)
    assert got["classes"].item() == 1
    assert got["upper"] == optimum == Fraction(100*(m-1), m)
    assert got["cost"][0, 0] == 0
    assert got["cost"][0, 2] == 10**12*(m-1)//m


def test_different_actions_at_the_same_ratio_and_zero_per_unit_union():
    u = np.array([[[0, 4], [1, 4]], [[2, 0], [2, 3]], [[1, 0], [7, 2]]])
    i = np.array([[[0, 1], [0, 2]], [[2, 0], [0, 3]], [[1, 0], [0, 1]]])
    got, _ = _check(i, u)
    assert (got["cost"] < got["lower_cost"]).any()


def test_large_representable_entries_even_if_total_exceeds_int64():
    i = np.array([[[1], [0]], [[0], [0]]])
    u = np.array([[[1], [9_200_000]], [[0], [9_200_000]]])
    got, _ = _check(i, u)
    assert got["lower_cost"][:, 1].tolist() == [9_200_000*10**12]*2


def test_unrepresentable_lower_cost_entry_fails_closed():
    # Both inputs satisfy the overall union cap but L=1.
    i = np.array([[[1], [0]]])
    u = np.array([[[1], [1_200_000_000]]])
    with pytest.raises(OverflowError, match="lower_cost"):
        construct(i, u)
    # Each term fits separately. Their sum for a single action does not.
    with pytest.raises(OverflowError, match="lower_cost"):
        construct(np.array([[[1, 1], [0, 0]]]), np.array([[[1, 1], [5_000_000, 5_000_000]]]))


def test_full_synthetic_dimensions_known_complete_route_value():
    # Each arm wins exactly 30 independent classes on each unit with equal
    # union. Every complete routing therefore achieves exactly 20 percent.
    n, arms, c = 2010, 5, 150
    unit = np.arange(n)[:, None, None]
    arm = np.arange(arms)[None, :, None]
    cls = np.arange(c)[None, None, :]
    winner = (unit + cls) % arms
    i = 3000*(winner == arm)
    got = construct(i, np.full_like(i, 3000))
    fixed = 120*(10**12 // n)
    np.testing.assert_array_equal(got["classes"], winner[:, 0, :])
    np.testing.assert_array_equal(got["cost"], fixed)
    np.testing.assert_array_equal(got["lower_cost"], fixed)
    assert got["independent"] == 100
    assert got["upper"] == 100 - Fraction(100*n*fixed, c*10**12)
    assert 20 <= got["upper"] < 20 + Fraction(1, 10**6)


@pytest.mark.parametrize("shape", [(0, 2, 1), (2501, 2, 1), (2, 1, 1), (1, 6, 1),
                                    (2, 2, 0), (1, 2, 151), (1, 2), (1, 2, 1, 1)])
def test_invalid_dimensions(shape):
    x = np.ones(shape, np.int64)
    with pytest.raises(ValueError):
        construct(x, x)


def test_reject_incompatible_and_out_of_range_counts_before_casting():
    x = np.ones((2, 2, 2), np.int64)
    for bad in (x.tolist(), np.ma.array(x), x.astype(bool), x.astype(float), x.astype(object),
                x.astype(np.float32), -x, x[:1], np.full(x.shape, 2**64-1, np.uint64)):
        for args in ((bad, x), (x, bad)):
            with pytest.raises(ValueError):
                construct(*args)
    with pytest.raises(ValueError, match="intersection"):
        construct(x*2, x)
    with pytest.raises(ValueError, match="support"):
        construct(x*0, np.array([[[1, 0], [1, 3]], [[1, 7], [1, 0]]]))
    with pytest.raises(ValueError, match="union"):
        construct(x, x*300_000_001)


def test_union_relaxation_can_be_loose_even_with_exact_scaled_costs():
    i = np.array([[[10, 0], [0, 10]]])
    u = np.array([[[10, 1], [1, 10]]])
    got, optimum = _check(i, u)
    assert optimum == 50 and got["upper"] == 95 and got["independent"] == 100
    np.testing.assert_array_equal(got["cost"], [[10**11, 10**11]])
    np.testing.assert_array_equal(got["lower_cost"], [[10**12, 10**12]])


def test_two_feasible_witnesses_can_differ_use_pooled_counts():
    i = np.array([[[3, 0], [0, 2]]])
    u = np.array([[[5, 2], [10, 2]]])
    got, optimum = _check(i, u)
    assert got["lower_cost"].argmin(axis=1).item() == 0
    assert got["cost"].argmin(axis=1).item() == 1
    _, ratios = _enumerate(i, u)
    assert 50*sum(ratios[(0,)]) == 30
    assert 50*sum(ratios[(1,)]) == optimum == got["upper"] == 50
