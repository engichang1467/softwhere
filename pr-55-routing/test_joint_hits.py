"""Independent exhaustive checks using only synthetic hit matrices."""

from itertools import product

import numpy as np
import pytest

from joint_hits import frontier


def _brute(h0, h1):
    # Enumerate complete choices and apply pairwise dominance directly.
    n, arms = h0.shape
    points = set()
    for route in product(range(arms), repeat=n):
        points.add(tuple(sum(int(h[i, a]) for i, a in enumerate(route)) for h in (h0, h1)))
    keep = [(x, y) for x, y in points if not any(
        u >= x and v >= y and (u > x or v > y) for u, v in points)]
    return np.array(sorted(keep), dtype=np.int64)


def _check(h0, h1):
    result = frontier(h0, h1)
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, _brute(h0, h1))
    assert (np.diff(result[:, 0]) > 0).all()
    assert (np.diff(result[:, 1]) < 0).all()
    return result


@pytest.mark.parametrize("arms", [2, 5])
def test_empty_zero_and_constant_inputs(arms):
    for n in (0, 1, 4):
        h = np.zeros((n, arms), np.int64)
        np.testing.assert_array_equal(_check(h, h), [[0, 0]])
        np.testing.assert_array_equal(_check(h+3, h+7), [[3*n, 7*n]])


def test_nonconvex_point_required_for_simultaneous_target():
    # (2,2) is below the line joining the extreme points, but is the only
    # way to reach two hits in both seeds. (1,2) is dominated.
    h0 = np.array([[6, 0, 2, 1, 2]], np.int64)
    h1 = np.array([[0, 6, 2, 2, 2]], np.int64)
    result = _check(h0, h1)
    np.testing.assert_array_equal(result, [[0, 6], [2, 2], [6, 0]])
    assert ((result >= 2).all(axis=1)).sum() == 1
    assert not (result >= 3).all(axis=1).any()


def test_tied_maxima_and_fixed_rows_translate_the_entire_frontier():
    h0 = np.array([[1, 0], [7, 7], [0, 9], [2, 2], [0, 0]], np.int64)
    h1 = np.array([[0, 4], [3, 2], [1, 8], [5, 5], [0, 0]], np.int64)
    np.testing.assert_array_equal(_check(h0, h1), [[18, 20], [19, 16]])
    np.testing.assert_array_equal(_check(h0, h0), [[19, 19]])


def test_no_phantoms_across_sparse_unreachable_totals():
    h0 = np.array([[144, 0], [0, 20], [0, 1]], np.int64)
    h1 = np.array([[0, 144], [20, 0], [1, 0]], np.int64)
    result = _check(h0, h1)
    np.testing.assert_array_equal(result[:, 0], [0, 1, 20, 21, 144, 145, 164, 165])
    np.testing.assert_array_equal(result.sum(axis=1), 165)


def test_all_binary_hit_matrices_three_units_two_arms():
    for entries in product((0, 1), repeat=12):
        h0, h1 = np.asarray(entries, dtype=np.int64).reshape(2, 3, 2)
        result = frontier(h0, h1)
        assert np.array_equal(result, _brute(h0, h1))


@pytest.mark.parametrize("n,arms", [(8, 2), (3, 5), (5, 5)])
def test_complete_routes_and_symmetries(n, arms):
    unit, arm = np.indices((n, arms), dtype=np.int64)
    h0 = (5*unit + 3*arm + unit*arm) % 13
    h1 = (7*unit - 2*arm + unit*arm**2) % 17
    h0.flags.writeable = h1.flags.writeable = False
    result = _check(h0, h1)
    np.testing.assert_array_equal(frontier(h1, h0), result[::-1, ::-1])
    np.testing.assert_array_equal(frontier(h0[::-1, ::-1], h1[::-1, ::-1]), result)
    # A shared relabeling can even vary from row to row.
    perm = (unit + arm) % arms
    np.testing.assert_array_equal(frontier(h0[unit, perm], h1[unit, perm]), result)


@pytest.mark.parametrize("n", [2010, 2019])
def test_full_size_all_ten_thousand_nondominated_pairs(n):
    # Opposed choices sum to the same number in both coordinates combined.
    # The many ordinary rows can fill every gap left by the heavier rows.
    h0 = np.tile(np.arange(5, dtype=np.int64), (n, 1))
    heavy, rest = divmod(9999 - 4*n, 140)
    h0[:heavy, -1] = 144
    h0[heavy, -1] += rest
    h1 = h0[:, -1:] - h0
    counts = np.arange(10000, dtype=np.int64)
    np.testing.assert_array_equal(frontier(h0, h1), np.column_stack((counts, counts[::-1])))


@pytest.mark.parametrize("shape", [(2,), (3, 0), (0, 0), (1, 1), (3, 3), (2, 4), (2, 6), (2, 2, 1)])
def test_reject_malformed_dimensions(shape):
    h = np.zeros(shape, dtype=np.int64)
    with pytest.raises(ValueError):
        frontier(h, h)


def test_reject_unpaired_counts_and_wrong_types():
    h = np.ones((3, 2), np.int64)
    for bad in (h[:1], np.zeros((3, 5), np.int64), h.tolist(), None, np.ma.array(h),
                h.astype(float), h.astype(bool), h.astype(object), h.astype(np.int32),
                h.astype(np.uint64), np.full_like(h, -1), np.full_like(h, 145),
                np.full_like(h, np.iinfo(np.int64).max)):
        for args in ((bad, h), (h, bad)):
            with pytest.raises(ValueError):
                frontier(*args)


def test_total_limit_applies_to_each_seed_before_dominance_filter():
    h = np.full((100, 2), 100, np.int64)
    other = np.zeros_like(h)
    for args in ((h, other), (other, h)):
        with pytest.raises(ValueError, match="maxima"):
            frontier(*args)
    h[0, :] -= 1
    np.testing.assert_array_equal(frontier(h, h), [[9999, 9999]])
