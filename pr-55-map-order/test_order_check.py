"""Synthetic-only tests with an independent choose-and-erase greedy oracle."""

from itertools import permutations

import numpy as np
import pytest

from order_check import verify


# The first 72 of these well-separated sites are the all-ties solution.
SPACED = np.array([37 * y + x for y in range(0, 37, 2)
                   for x in range(0, 37, 2)], dtype=np.int64)


def flat():
    scores = np.zeros((4, 1369), dtype=np.float32)
    return scores, scores.copy(), np.broadcast_to(SPACED[:72], (24, 16, 72)).copy()


def oracle(e, r):
    """Explicit independent argmax at every slot, clipping the erased rectangle."""
    result = np.empty((24, 16, 72), dtype=np.int64)
    for p, perm in enumerate(permutations((0, 1, 2, 3))):
        for mask in range(16):
            board = np.stack([r[m] if mask & (1 << m) else e[m] for m in perm])
            grid = board.reshape(4, 37, 37)
            for step in range(72):
                site = board[step // 18].argmax()
                result[p, mask, step] = site
                y, x = divmod(int(site), 37)
                grid[:, max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = -np.inf
    return result


def planted():
    # Independent owners with disjoint preferred sites. Every quota can be
    # swapped intact without creating a geometric violation.
    e, r, _ = flat()
    groups = SPACED[:144].reshape(2, 4, 18)
    for source, scores in enumerate((e, r)):
        for m in range(4):
            scores[m, groups[source, m]] = np.arange(18, 0, -1)
    layouts = np.empty((24, 16, 72), np.int32)
    for p, perm in enumerate(permutations((0, 1, 2, 3))):
        for mask in range(16):
            layouts[p, mask] = np.concatenate(
                [groups[int(bool(mask & (1 << m))), m] for m in perm])
    return e, r, layouts


@pytest.mark.parametrize("ties", [False, True])
def test_against_explicit_27648_argmaxes_without_mutation(ties):
    rng = np.random.default_rng(553)
    scores = (rng.integers(-3, 4, size=(2, 4, 1369)).astype(np.float32)
              if ties else rng.standard_normal((2, 4, 1369), dtype=np.float32))
    e, r = scores[:, :, ::-1]
    sites = np.asfortranarray(oracle(e, r))
    original = [a.copy() for a in (e, r, sites)]
    for a in (e, r, sites):
        a.flags.writeable = False
    assert verify(e, r, sites) is None
    for a, prior in zip((e, r, sites), original, strict=True):
        np.testing.assert_array_equal(a, prior)


def test_all_ties_signed_zeros_cross_quota_and_one_slot_tamper():
    e, r, sites = flat()
    e[:, ::2] = -0.
    r[:, 1::2] = -0.
    assert sites[0, 0, 17:20].tolist() == [34, 36, 74]
    assert verify(e, r, sites) is None
    # Legal spacing, correct unordered set. Lower flat ID must win the tie.
    sites[23, 15, -2:] = sites[23, 15, -2:][::-1].copy()
    with pytest.raises(ValueError, match="outranks"):
        verify(e, r, sites)


def test_edges_distance_two_and_cross_map_suppression():
    e, r, _ = flat()
    # Adjacent in flat space across a row break is legal. A diagonal near
    # any edge is suppressed, and a previous owner's picks still suppress.
    e[0, [0, 38, 2, 36, 37, 74, 1332, 1368, 1330]] = [12, 11, 10, 9, 8, 7, 6, 5, 4]
    e[1, [1, 35, 1331, 1367, 700]] = [20, 19, 18, 17, 16]
    r[3, [36, 37, 73, 1332, 1368]] = [10, 9, 8, 7, 6]
    sites = oracle(e, r)
    assert sites[0, 0, :6].tolist() == [0, 2, 36, 74, 1332, 1368]
    assert sites[0, 0, 18] == 700
    assert sites[23, 8, :4].tolist() == [36, 37, 1332, 1368]
    assert verify(e, r, sites) is None


def test_one_ulp_finite_extrema_and_later_blocker_cannot_hide_better_pick():
    e, r, _ = flat()
    e[0, 0] = 1.
    e[0, 1] = np.nextafter(np.float32(1), np.float32(2))
    r[3].fill(np.finfo(np.float32).min)
    r[3, -1] = np.finfo(np.float32).max
    sites = oracle(e, r)
    assert sites[0, 0, 0] == 1 and sites[23, 8, 0] == 1368
    assert verify(e, r, sites) is None
    # Site zero would suppress the true maximum at that same slot.
    sites[0, 0, 0] = 0
    with pytest.raises(ValueError, match="outranks"):
        verify(e, r, sites)


@pytest.mark.parametrize("order,mask,bad_order,bad_mask", [
    (0, 0, 0, 1), (23, 15, 23, 14), (23, 1, 23, 8),
    (7, 6, 7, 9), (4, 12, 3, 12), (22, 11, 23, 11),
])
def test_each_map_source_and_execution_order_matters(order, mask, bad_order, bad_mask):
    e, r, sites = planted()
    assert verify(e, r, sites) is None
    sites[order, mask] = sites[bad_order, bad_mask]
    with pytest.raises(ValueError, match="outranks"):
        verify(e, r, sites)


@pytest.mark.parametrize("slot,replace", [(17, 18), (18, 17), (35, 36), (53, 54), (71, None)])
def test_legal_spacing_wrong_quota_or_last_pick(slot, replace):
    e, r, sites = planted()
    path = sites[23, 15]
    if replace is None:
        path[slot] = SPACED[-1]
    else:
        path[slot], path[replace] = path[replace], path[slot]
    with pytest.raises(ValueError, match="outranks"):
        verify(e, r, sites)


@pytest.mark.parametrize("slot,site", [(1, 0), (18, 1), (36, 37), (54, 38), (71, 0)])
def test_d2_conflicts_across_quotas(slot, site):
    e, r, sites = flat()
    sites[13, 4, slot] = site
    with pytest.raises(ValueError, match="distance-two"):
        verify(e, r, sites)


@pytest.mark.parametrize("value", [-1, 1369, 2**32, 2**63 - 1])
def test_range_checked_before_any_index_or_narrowing(value):
    e, r, sites = flat()
    sites[0, 0, 0] = value
    with pytest.raises(ValueError, match="range"):
        verify(e, r, sites)


@pytest.mark.parametrize("dtype", [np.int16, np.uint32, np.uint64, np.float32, np.bool_])
def test_site_type(dtype):
    e, r, sites = flat()
    with pytest.raises(ValueError):
        verify(e, r, sites.astype(dtype))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_even_when_unselected(bad):
    for endpoint in (0, 1):
        values = flat()
        values[endpoint][3, -1] = bad
        with pytest.raises(ValueError):
            verify(*values)


def test_wrong_shapes_types_and_masks():
    e, r, sites = flat()
    for wrong in (e[None], e[:, :-1], e.T, e.astype(np.float64), e.astype(np.float16),
                  np.ma.array(e, mask=True), e.tolist(), None):
        with pytest.raises(ValueError):
            verify(wrong, r, sites)
        with pytest.raises(ValueError):
            verify(e, wrong, sites)
    for wrong in (sites[0], sites[:, :-1], sites[:, :, :-1], sites.transpose(1, 0, 2),
                  sites.reshape(384, 72), np.ma.array(sites), None):
        with pytest.raises(ValueError):
            verify(e, r, wrong)
