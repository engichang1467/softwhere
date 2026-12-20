"""Synthetic exhaustive comparisons with a whole-route Python integer oracle."""

from itertools import product

import numpy as np
import pytest

from cap_solve import solve


_MAX = 1_200_000_000_000_000


def _brute(d0, d1, cost, b0, b1):
    n, arms = cost.shape
    best = None
    for route in product(range(arms), repeat=n):
        x, y, c = (sum(int(table[i, a]) for i, a in enumerate(route))
                   for table in (d0, d1, cost))
        key = (c, x, y, route)
        if x <= b0 and y <= b1 and (best is None or key < best):
            best = key
    return best


def _check(d0, d1, cost, b0, b1):
    expected = _brute(d0, d1, cost, b0, b1)
    result = solve(d0, d1, cost, b0, b1)
    if expected is None:
        assert result is None
        return
    assert isinstance(result, tuple) and len(result) == 2
    value, route = result
    assert type(value) is int and value == expected[0]
    assert route.dtype == np.int64 and route.shape == (len(cost),)
    np.testing.assert_array_equal(route, expected[3])


def test_exhaust_all_binary_tables_two_units_two_arms():
    for entries in product((0, 1), repeat=12):
        d0, d1, cost = np.array(entries, np.int64).reshape(3, 2, 2)
        _check(d0, d1, cost, 1, 1)


@pytest.mark.parametrize("n,arms", [(6, 2), (5, 3), (4, 4), (4, 5)])
def test_exhaust_routes_for_uneven_caps_noncontiguous_read_only(n, arms):
    i, a = np.indices((n, arms), dtype=np.int64)
    d0 = (3*i + a + 2*i*a) % 4
    d1 = (i*i + 3*a + 1) % 5
    cost = (i + a*a + i*a) % 7
    arrays = [m[::-1, ::-1] for m in (d0, d1, cost)]
    for m in arrays:
        m.flags.writeable = False
    for b0, b1 in product((0, 1, 4, 7, 19), (0, 2, 6, 10)):
        _check(*arrays, b0, b1)


def test_cost_then_sum_d0_then_sum_d1_then_lowest_arm():
    d0 = np.array([[0, 2, 1, 1, 1]], np.int64)
    d1 = np.array([[0, 0, 2, 1, 1]], np.int64)
    cost = np.array([[1, 0, 0, 0, 0]], np.int64)
    for x, y, expected in ((d0, d1, 3), (d1, d0, 1)):
        value, route = solve(x, y, cost, 2, 2)
        assert (value, route.tolist()) == (0, [expected])
        _check(x, y, cost, 2, 2)


def test_lexicographic_priority_is_at_earliest_unit():
    d0 = np.array([[1, 0], [1, 0], [1, 0]], np.int64)
    d1 = 1 - d0
    cost = np.array([[6, 4], [3, 1], [4, 2]], np.int64)
    # All positions for the sole arm 1 give the same cost and deficits.
    value, route = solve(d0, d1, cost, 2, 1)
    assert (value, route.tolist()) == (11, [0, 0, 1])
    assert solve(d0, d1, cost, 1, 1) is None


def test_zero_caps_duplicate_arms_and_empty_feasible_set():
    d0 = np.array([[0, 144, 0], [1, 0, 0]], np.int64)
    d1 = np.array([[0, 0, 0], [0, 144, 0]], np.int64)
    cost = np.array([[7, 0, 7], [0, 0, 2]], np.int64)
    value, route = solve(d0, d1, cost, 0, 0)
    assert (value, route.tolist()) == (9, [0, 2])
    d0[1, 2] = 1
    assert solve(d0, d1, cost, 0, 0) is None
    assert solve(d0, d1, cost, 0, 100) is None


def test_infeasible_despite_each_seed_separately_having_zero_deficit():
    d0 = np.array([[0, 100], [0, 1]], np.int64)
    d1 = np.array([[100, 0], [1, 0]], np.int64)
    cost = np.full_like(d0, _MAX)
    assert solve(d0, d1, cost, 99, 99) is None
    _check(d0, d1, cost, 100, 1)
    _check(d0, d1, cost, 1, 100)


def test_full_synthetic_size_joint_caps_and_one_unit_savings_at_high_cost():
    # Reaching both caps saves 137 from a baseline above 2**61. Using just
    # 98 first-seed units saves one less, which float64 cannot distinguish.
    n = 2010
    d0 = np.tile(np.array([0, 1, 0, 1, 0], np.int64), (n, 1))
    d1 = np.tile(np.array([0, 0, 1, 1, 0], np.int64), (n, 1))
    cost = _MAX - d0 - 2*d1
    value, route = solve(d0, d1, cost, 99, 19)
    assert type(value) is int and value == n*_MAX - 137
    # Delay all nonzero arms, then prefer arm 1 until every remaining
    # row must spend one unit of each deficit.
    np.testing.assert_array_equal(route, [0]*(n-99) + [1]*80 + [3]*19)


def test_maximum_sum_full_dimensions_and_unreachable_states():
    d0 = np.tile(np.array([144, 100, 99, 0, 0], np.int64), (2019, 1))
    d1 = d0[:, ::-1]
    # Columns 1 and 3 consume a full cap and all rows require a deficit.
    assert solve(d0, d1, np.full_like(d0, _MAX), 100, 100) is None
    d1 = d1.copy()
    d1[:, 4] = 0
    value, route = solve(d0, d1, np.full_like(d0, _MAX), 100, 100)
    assert value == 2019*_MAX
    np.testing.assert_array_equal(route, 4)


@pytest.mark.parametrize("bad", [-1, 101, True, False, 1., np.int64(1), "1", None])
def test_caps_are_plain_bounded_integers(bad):
    x = np.zeros((1, 2), np.int64)
    for caps in ((bad, 0), (0, bad)):
        with pytest.raises(ValueError):
            solve(x, x, x, *caps)


@pytest.mark.parametrize("shape", [(0, 2), (2020, 2), (1, 1), (1, 6), (2,), (1, 2, 1)])
def test_invalid_dimensions(shape):
    x = np.zeros(shape, np.int64)
    with pytest.raises(ValueError):
        solve(x, x, x, 0, 0)


def test_malformed_matrices_fail_before_any_arithmetic():
    x = np.zeros((3, 3), np.int64)
    for j, limit in enumerate((144, 144, _MAX)):
        for bad in (x[:1], x[:, :2], x.tolist(), x.astype(np.uint64), x.astype(bool),
                    x.astype(float), x.astype(np.int32), np.ma.array(x), x-1,
                    x+limit+1, np.full_like(x, np.iinfo(np.int64).max)):
            args = [x, x, x]
            args[j] = bad
            with pytest.raises(ValueError):
                solve(*args, 99, 19)


def test_all_nine_integer_weights_on_same_feasible_set():
    d0 = np.tile(np.array([0, 1, 0, 1, 3], np.int64), (5, 1))
    d1 = np.tile(np.array([1, 0, 0, 1, 2], np.int64), (5, 1))
    unit = np.arange(5, dtype=np.int64)[:, None]
    c0 = _MAX//8 - (unit+1)*np.array([20, 0, 8, 14, 22])
    c1 = _MAX//8 - (5-unit)*np.array([0, 20, 8, 14, 22])
    routes = set()
    for w in range(9):
        cost = w*c0 + (8-w)*c1
        _check(d0, d1, cost, 2, 2)
        routes.add(tuple(solve(d0, d1, cost, 2, 2)[1]))
    assert len(routes) >= 3
