"""Synthetic verification only. No input files or other frontier implementations."""

from itertools import product

import numpy as np
import pytest

from joint_check import verify


def oracle(h0, h1):
    """Enumerate complete routes, then compare each distinct pair to every other."""
    n, a = h0.shape
    totals = set()
    for choices in product(range(a), repeat=n):
        totals.add(tuple(sum(int(h[i, j]) for i, j in enumerate(choices)) for h in (h0, h1)))
    keep = [(x, y) for x, y in totals if not any(
        u >= x and v >= y and (u > x or v > y) for u, v in totals)]
    return np.array(sorted(keep), dtype=np.int64)


def test_all_ternary_two_unit_two_arm_panels():
    for values in product(range(3), repeat=8):
        h0, h1 = np.array(values, np.int64).reshape(2, 2, 2)
        assert verify(h0, h1, oracle(h0, h1)) is None


def test_all_binary_single_unit_five_arm_panels():
    for values in product(range(2), repeat=10):
        h0, h1 = np.array(values, np.int64).reshape(2, 1, 5)
        verify(h0, h1, oracle(h0, h1))


def test_unsupported_point_is_required_even_if_never_weight_optimal():
    # For any nonnegative weighting with sum one, at least one endpoint
    # scores >= 3, while the attainable interior point scores exactly 1.
    h0 = np.array([[0, 1, 6, 0, 1]], np.int64)
    h1 = np.array([[6, 1, 0, 1, 1]], np.int64)
    truth = np.array([[0, 6], [1, 1], [6, 0]], np.int64)
    verify(h0, h1, truth)
    for bad in (truth[[0, 2]], truth[1:], truth[:2],
                [[0, 6], [2, 1], [6, 0]],  # Strictly sorted but unattainable.
                [[0, 6], [1, 2], [6, 0]],
                [[0, 6], [1, 4], [4, 1], [6, 0]],
                [[0, 6], [1, 1], [1, 1], [6, 0]],
                [[0, 6], [0, 1], [1, 1], [6, 0]],
                [[0, 6], [1, 1], [2, 1], [6, 0]],
                truth[::-1], truth[[1, 0, 2]], [[6, 6]]):
        with pytest.raises(ValueError):
            verify(h0, h1, np.array(bad, dtype=np.int64))


def test_independent_seed_maxima_need_not_be_jointly_achievable():
    h0 = np.array([[7, 0], [2, 3]], np.int64)
    h1 = np.array([[1, 5], [6, 0]], np.int64)
    expected = oracle(h0, h1)
    verify(h0, h1, expected)
    with pytest.raises(ValueError):
        verify(h0, h1, np.array([[10, 11]], np.int64))
    # A second endpoint paired with a different arm order is a different game.
    with pytest.raises(ValueError):
        verify(h0, h1[:, ::-1], expected)


def test_permutations_transposition_and_readonly_noncontiguous_arrays():
    h0 = np.array([[0, 1, 3, 6, 7], [1, 0, 4, 5, 6],
                   [3, 2, 5, 4, 0], [3, 1, 3, 2, 1]], np.int64)[:, ::-1]
    h1 = np.array([[7, 5, 3, 2, 0], [7, 5, 2, 1, 0],
                   [6, 4, 0, 2, 7], [4, 3, 4, 3, 4]], np.int64)[:, ::-1]
    pairs = np.asfortranarray(oracle(h0, h1))
    before = [a.copy() for a in (h0, h1, pairs)]
    for a in (h0, h1, pairs):
        a.flags.writeable = False
    verify(h0, h1, pairs)
    verify(h1, h0, pairs[::-1, ::-1])
    verify(h0[::-1], h1[::-1], pairs)
    perm = np.array([[3, 1, 2, 4, 0], [2, 0, 4, 3, 1], [4, 1, 2, 0, 3], [4, 3, 2, 1, 0]])
    verify(np.take_along_axis(h0, perm, 1), np.take_along_axis(h1, perm, 1), pairs)
    for actual, original in zip((h0, h1, pairs), before, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_no_carry_at_exact_second_maximum_and_many_dominated_actions():
    # A stride of hi1 rather than hi1+1 would alias the first two outcomes.
    h0 = np.array([[0, 1, 0, 1, 0]], np.int64)
    h1 = np.array([[144, 0, 4, 0, 0]], np.int64)
    verify(h0, h1, np.array([[0, 144], [1, 0]], np.int64))
    high = np.repeat(np.array([144]*69 + [63], np.int64)[:, None], 5, axis=1)
    zero = np.zeros_like(high)
    for a, b, pair in ((high, high, [9999, 9999]), (zero, zero, [0, 0]),
                       (high, zero, [9999, 0]), (zero, high, [0, 9999])):
        verify(a, b, np.asarray([pair], dtype=np.int64))
    high[-1, 0] += 1
    with pytest.raises(ValueError):
        verify(zero, high, np.array([[0, 10000]], np.int64))
    with pytest.raises(ValueError):
        verify(high, zero, np.array([[10000, 0]], np.int64))


@pytest.mark.parametrize("n,period", [(2010, 4), (2019, 4), (2010, 1)])
def test_panel_size_with_repeated_units_and_dense_exact_frontier(n, period):
    # All fixed units contribute the same amount on each axis. The other
    # units admit every split of four counts. For period one this gives
    # 8041 distinct nondominated totals, including every interior integer.
    base = np.arange(n, dtype=np.int64) % 5
    h0 = np.repeat(base[:, None], 5, axis=1)
    h1 = h0.copy()
    h0[::period] = np.arange(5)
    h1[::period] = 4 - h0[::period]
    fixed = int(base.sum() - base[::period].sum())
    first = np.arange(4 * len(base[::period]) + 1, dtype=np.int64)
    expected = np.column_stack((first, first[::-1])) + fixed
    assert verify(h0, h1, expected) is None


@pytest.mark.parametrize("shape", [(0, 2), (2020, 5), (2, 0), (1, 1), (2, 3),
                                   (1, 4), (1, 6), (1,), (1, 2, 1)])
def test_bad_panel_shape(shape):
    h = np.zeros(shape, np.int64)
    with pytest.raises(ValueError):
        verify(h, h, np.zeros((1, 2), np.int64))


@pytest.mark.parametrize("kind", [np.bool_, np.int32, np.uint64, np.float64, object])
def test_strict_integer_types(kind):
    h = np.zeros((1, 2), np.int64)
    bad = h.astype(kind)
    for args in ((bad, h, h), (h, bad, h), (h, h, bad)):
        with pytest.raises(ValueError):
            verify(*args)


@pytest.mark.parametrize("value", [-1, 145, np.iinfo(np.int64).max, np.iinfo(np.int64).min])
def test_domain_checked_before_arithmetic(value):
    good = np.zeros((1, 2), np.int64)
    bad = np.array([[value, 0]], np.int64)
    with np.errstate(over="raise"):
        for args in ((bad, good, good), (good, bad, good), (good, good, bad)):
            with pytest.raises(ValueError):
                verify(*args)


def test_mismatched_panels_and_bad_frontier_schema():
    h = np.zeros((2, 2), np.int64)
    truth = np.zeros((1, 2), np.int64)
    for bad in (None, h.tolist(), h[:1], np.zeros((2, 5), np.int64), np.ma.array(h)):
        with pytest.raises(ValueError):
            verify(h, bad, truth)
        with pytest.raises(ValueError):
            verify(bad, h, truth)
    for bad in (None, [], [[0, 0]], truth[:0], truth.T, truth.ravel(), truth[None],
                np.zeros((1, 3), np.int64), np.ma.array(truth), np.vstack([truth, truth])):
        with pytest.raises(ValueError):
            verify(h, h, bad)
