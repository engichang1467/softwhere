"""Small independent PR55 routing oracles and synthetic arithmetic checks."""

from itertools import product

import numpy as np
import pytest

from cap_verify import verify


MAX_COST = 1_200_000_000_000_000


def all_routes(d0, d1, cost):
    n, a = cost.shape
    # Enumerate full joint routes, using Python integers and no DP.
    tables = [m.tolist() for m in (d0, d1, cost)]
    for route in product(range(a), repeat=n):
        totals = tuple(sum(m[i][arm] for i, arm in enumerate(route)) for m in tables)
        yield (*totals, route)


def best(routes, b0, b1):
    choice = min(((cost, route) for x, y, cost, route in routes if x <= b0 and y <= b1),
                 default=None)
    if choice is None:
        return None
    return choice[0], np.array(choice[1], np.int64)


def test_exhaust_all_two_unit_two_arm_binary_inputs_and_budgets():
    cases = feasible = 0
    for values in product(range(2), repeat=12):
        d0, d1, cost = np.array(values, np.int64).reshape(3, 2, 2)
        routes = list(all_routes(d0, d1, cost))
        for b0, b1 in product(range(3), repeat=2):
            result = best(routes, b0, b1)
            assert verify(d0, d1, cost, b0, b1, result) is None
            cases += 1
            feasible += result is not None
    assert cases == 36_864 and 0 < feasible < cases


@pytest.mark.parametrize("arms", [2, 3, 4, 5])
def test_enumerate_larger_action_sets_and_swap_budgets(arms):
    d0 = np.array([[0, 4, 1, 1, 3], [1, 0, 3, 1, 1],
                   [0, 2, 1, 1, 4], [2, 0, 4, 3, 2]], np.int64)[:, :arms]
    d1 = np.array([[3, 0, 3, 2, 1], [0, 3, 0, 2, 3],
                   [1, 0, 3, 2, 0], [0, 5, 1, 0, 1]], np.int64)[:, :arms]
    cost = np.array([[1, 0, 3, 0, 1], [8, 4, 3, 4, 3],
                     [1, 2, 0, 0, 1], [4, 1, 0, 2, 3]], np.int64)[:, :arms]
    routes = list(all_routes(d0, d1, cost))
    assert len(routes) == arms**4
    for b0, b1 in product((0, 1, 3, 4, 8, 100), repeat=2):
        result = best(routes, b0, b1)
        verify(d0, d1, cost, b0, b1, result)
        verify(d1, d0, cost, b1, b0, result)


def test_all_tied_minimizers_accepted_but_same_cost_infeasible_rejected():
    d0 = np.array([[0, 1, 1], [0, 1, 1]], np.int64)
    d1 = np.array([[1, 0, 1], [1, 0, 1]], np.int64)
    cost = np.array([[3, 3, 0], [7, 7, 0]], np.int64)
    for route in ([0, 1], [1, 0]):
        verify(d0, d1, cost, 1, 1, (10, np.array(route, np.int64)))
    for route in ([0, 0], [1, 1]):
        with pytest.raises(ValueError, match="budget"):
            verify(d0, d1, cost, 1, 1, (10, np.array(route, np.int64)))
    with pytest.raises(ValueError, match="budget"):
        verify(d0, d1, cost, 1, 1, (0, np.array([2, 2], np.int64)))


def test_mandatory_choice_no_combining_two_different_arms_across_seeds():
    d0 = np.array([[0, 2]], np.int64)
    d1 = np.array([[2, 0]], np.int64)
    cost = np.zeros_like(d0)
    verify(d0, d1, cost, 1, 1, None)
    with pytest.raises(ValueError):
        verify(d0, d1, cost, 1, 1, (0, np.array([0], np.int64)))
    verify(d0, d1, cost, 2, 0, (0, np.array([1], np.int64)))
    with pytest.raises(ValueError, match="infeasibility"):
        verify(d0, d1, cost, 2, 0, None)


def test_free_and_nonfree_units_interleaved_including_unused_budget():
    d0 = np.array([[0, 0], [2, 0], [0, 0], [0, 3]], np.int64)
    d1 = np.array([[0, 0], [0, 2], [0, 0], [3, 0]], np.int64)
    cost = np.array([[7, 9], [2, 1], [12, 5], [1, 4]], np.int64)
    # Unit minima 7 + 1 + 5 + 1 use only five units of seed-one capacity.
    chosen = np.array([0, 1, 1, 0], np.int64)
    verify(d0, d1, cost, 7, 8, (14, chosen))
    with pytest.raises(ValueError, match="optimum"):
        verify(d0, d1, cost, 7, 8, (16, np.array([1, 1, 1, 0], np.int64)))
    with pytest.raises(ValueError, match="disagrees"):
        verify(d0, d1, cost, 7, 8, (13, chosen))
    # Each nonfree row fits in isolation but the sum needs five units of capacity.
    verify(d0, d1, cost, 1, 3, None)


def test_zero_capacity_equal_nonzero_increments_and_unaffordable_actions():
    d0 = np.array([[0, 0, 0], [0, 144, 1]], np.int64)
    d1 = np.array([[0, 0, 0], [1, 0, 0]], np.int64)
    cost = np.array([[2, 2, 2], [5, 0, 4]], np.int64)
    verify(d0, d1, cost, 0, 0, None)
    verify(d0, d1, cost, 100, 100, (6, np.array([1, 2], np.int64)))
    d0[0] = 1
    verify(d0, d1, cost, 0, 100, None)
    d0[1] = [100, 144, 100]
    verify(d0, d1, cost, 100, 100, None)


def test_maximum_size_exact_int64_totals_and_single_cost_unit():
    n = 2019
    d0 = np.tile(np.array([0, 1, 0, 1, 2], np.int64), (n, 1))
    d1 = np.tile(np.array([0, 0, 1, 1, 2], np.int64), (n, 1))
    cost = MAX_COST - 3*d0 - 5*d1
    route = np.zeros(n, np.int64)
    route[:100] = 3
    # All savings equal 3*d0+5*d1, so saturating both constraints is optimal.
    objective = n*MAX_COST - 800
    assert objective > 2**61
    with np.errstate(over="raise"):
        verify(d0, d1, cost, 100, 100, (objective, route))
    # All-free rows exercise the large constant, with a one-unit difference
    # that would disappear if the arithmetic were ever converted to float.
    d0.fill(0)
    d1.fill(0)
    cost.fill(MAX_COST)
    cost[0, 2] -= 1
    route.fill(0)
    with pytest.raises(ValueError, match="optimum"):
        verify(d0, d1, cost, 0, 0, (n*MAX_COST, route))
    route[0] = 2
    verify(d0, d1, cost, 0, 0, (n*MAX_COST - 1, route))


def test_readonly_strides_and_unequal_caps():
    d0 = np.array([[0, 100, 1], [0, 0, 0], [99, 20, 0]], np.int64)[:, ::-1]
    d1 = np.array([[20, 4, 0], [0, 0, 0], [0, 0, 19]], np.int64)[:, ::-1]
    cost = np.array([[2, 0, 1], [4, 3, 2], [3, 4, 2]], np.int64)[:, ::-1]
    result = best(list(all_routes(d0, d1, cost)), 99, 19)
    arrays = (d0, d1, cost, result[1])
    before = [x.copy() for x in arrays]
    for x in arrays:
        x.flags.writeable = False
    verify(d0, d1, cost, 99, 19, result)
    for arr, original in zip(arrays, before, strict=True):
        np.testing.assert_array_equal(arr, original)


@pytest.mark.parametrize("bad", [-1, 101, 1.0, True, False, None, np.int64(2)])
def test_invalid_caps(bad):
    x = np.zeros((1, 2), dtype=np.int64)
    for b0, b1 in [(bad, 1), (1, bad)]:
        with pytest.raises(ValueError, match="Budgets"):
            verify(x, x, x, b0, b1, None)


@pytest.mark.parametrize("shape", [(0, 2), (2020, 2), (2, 0), (2, 1), (1, 6), (1,), (1, 3, 1)])
def test_dimensions(shape):
    x = np.zeros(shape, np.int64)
    with pytest.raises(ValueError, match="dimensions"):
        verify(x, x, x, 1, 1, None)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_malformed_arrays_before_indexing_or_arithmetic(index):
    x = np.zeros((2, 2), np.int64)
    high = 145 if index < 2 else MAX_COST + 1
    for bad in (x.astype(bool), x.astype(float), x.astype(np.int32), x.astype(np.uint64),
                np.ma.array(x), x[:1], None, x.tolist(), x - 1, x + high,
                np.full_like(x, np.iinfo(np.int64).max),
                np.full_like(x, np.iinfo(np.int64).min)):
        arrays = [x, x, x]
        arrays[index] = bad
        with np.errstate(over="raise"):
            with pytest.raises(ValueError):
                verify(*arrays, 0, 0, None)


def test_malformed_results_negative_wrapped_or_fabricated_routes():
    x = np.zeros((2, 2), np.int64)
    route = np.array([0, 1], np.int64)
    verify(x, x, x, 0, 0, (0, route))
    for bad in (None, 0, (), (0,), (0, route, 0), [0, route], (False, route),
                (0., route), (np.int64(0), route), (-1, route), (2**64, route),
                (0, route.tolist()), (0, route[:, None]), (0, route[1:]),
                (0, route.astype(float)), (0, route.astype(bool)), (0, route.astype(np.int32)),
                (0, route.astype(np.uint64)), (0, np.ma.array(route)), (0, route - 1),
                (0, route + 1), (0, np.full_like(route, np.iinfo(np.int64).max))):
        with pytest.raises(ValueError):
            verify(x, x, x, 0, 0, bad)
