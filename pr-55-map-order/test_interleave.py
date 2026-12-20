"""CPU-only synthetic checks for every PR55 order and source assignment."""

from itertools import permutations

import numpy as np
import pytest

import interleave
from lookwhere.dense_disruption import require_d2
from lookwhere.dense_hybrid import _ordered_d2


ORDERS = tuple(permutations(range(4)))


@pytest.mark.parametrize("ties", [False, True])
def test_every_hybrid_matches_registered_selection(ties):
    rng = np.random.default_rng(139)
    scores = rng.standard_normal((2, 4, 1369), dtype=np.float32)
    if ties:
        # Different maps compete for the same high-ranked sites.
        scores = np.rint(scores).astype(np.float32)
        scores[:, :, :12] = 8.
    e, r = scores[:, :, ::-1]
    saved = scores.copy()
    e.flags.writeable = r.flags.writeable = False
    actual = interleave.layouts(e, r)
    assert actual.dtype == np.int64 and actual.shape == (24, 16, 72)
    np.testing.assert_array_equal(scores, saved)
    require_d2(actual)
    for i, order in enumerate(ORDERS):
        for mask in range(16):
            rows = np.stack([r[m] if mask & (1 << m) else e[m] for m in order])
            np.testing.assert_array_equal(actual[i, mask], _ordered_d2(rows, 72))
    np.testing.assert_array_equal(actual[0, 0], _ordered_d2(e, 72))
    np.testing.assert_array_equal(actual[0, 15], _ordered_d2(r, 72))


def test_map_bits_follow_identity_under_every_order():
    # A disjoint, D2-safe top quota for each of the eight input rows.
    free = [37*y+x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    winners = np.array(free[:8*18]).reshape(2, 4, 18)
    scores = np.full((2, 4, 1369), -10, dtype=np.float32)
    np.put_along_axis(scores, winners, np.arange(18, 0, -1, dtype=np.float32), axis=2)
    actual = interleave.layouts(*scores)
    for i, order in enumerate(ORDERS):
        for mask in range(16):
            expected = np.concatenate([winners[int(bool(mask & (1 << m))), m] for m in order])
            np.testing.assert_array_equal(actual[i, mask], expected)


def test_all_ties_first_flat_id_and_shared_suppression():
    ties = np.zeros((4, 1369), dtype=np.float32)
    ties[:, ::2] = -0.
    result = interleave.layouts(ties, ties)
    expected = [37*y+x for y in range(0, 37, 2) for x in range(0, 37, 2)][:72]
    assert np.all(result == expected)
    # Map 2 cannot restart selection with an empty suppression history.
    assert result[0, 0, 18] == 36


def test_corners_diagonals_row_boundary_and_one_ulp():
    e = np.full((4, 1369), -8., dtype=np.float32)
    e[:, [36, 37]] = -1.
    e[:, 36] = np.nextafter(np.float32(-1.), np.float32(0.))
    e[:, [0, 1, 35, 38, 72, 73, 74, 75]] = -2.
    e[:, [1332, 1368]] = -3.
    r = e.copy()
    r[:, 37] = np.nextafter(e[0, 36], np.float32(0.))
    result = interleave.layouts(e, r)
    # 36 and 37 straddle a row boundary. Diagonal neighbors 72 and 75
    # are excluded. The bottom corners remain eligible and tied.
    assert np.all(result[:, 0, :4] == [36, 37, 1332, 1368])
    assert np.all(result[:, 15, :4] == [37, 36, 1332, 1368])
    require_d2(result)


def test_exactly_640th_priority_may_be_required():
    # 71 disjoint 3x3 neighborhoods each precede the next chosen center.
    centers = [37*y+x for y in range(1, 36, 3) for x in range(1, 36, 3)][:72]
    ids = [c+d for c in centers[:-1] for d in (0, -38, -37, -36, -1, 1, 36, 37, 38)]
    ids.append(centers[-1])
    assert len(set(ids)) == len(ids) == 640
    e = np.zeros((4, 1369), dtype=np.float32)
    e[:, ids] = np.arange(640, 0, -1)
    assert np.all(interleave.layouts(e, e) == centers)
    with pytest.raises(ValueError, match="exhausted"):
        interleave._quota([0, 1, 37], 0)


def test_interchangeable_map_and_complement_symmetry():
    rng = np.random.default_rng(317)
    e, r = rng.standard_normal((2, 4, 1369), dtype=np.float32)
    r[2] = e[2]
    result = interleave.layouts(e, r)
    np.testing.assert_array_equal(result, interleave.layouts(r, e)[:, ::-1])
    np.testing.assert_array_equal(result, result[:, np.arange(16) ^ (1 << 2)])
    # Every mask becomes identical when E and R agree. Orders may still differ.
    same = interleave.layouts(e, e)
    assert np.all(same == same[:, :1])
    assert not np.array_equal(same[0], same[-1])


def test_one_full_sort_per_row_and_one_quota_per_distinct_prefix(monkeypatch):
    rng = np.random.default_rng(451)
    e, r = rng.standard_normal((2, 4, 1369), dtype=np.float32)
    sort = np.argsort
    quota = interleave._quota
    sorts, visits = [], []

    def observed_sort(x, *args, **kwargs):
        sorts.append((x.shape, x.dtype, kwargs["axis"], kwargs["kind"]))
        return sort(x, *args, **kwargs)

    def observed_quota(priority, blocked):
        visits.append(len(priority))
        return quota(priority, blocked)

    with monkeypatch.context() as patch:
        patch.setattr(interleave.np, "argsort", observed_sort)
        patch.setattr(interleave, "_quota", observed_quota)
        result = interleave.layouts(e, r)
    assert sorts == [((8, 1369), np.float32, 1, "stable")]
    assert len(visits) == 8 + 48 + 192 + 384
    # Mutating the returned array cannot change the reused prefix plan.
    result.fill(-1)
    np.testing.assert_array_equal(interleave.layouts(e, r)[0, 0], _ordered_d2(e, 72))


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("fault", ["shape", "width", "dtype", "list", "mask", "nan", "inf", "negative_inf"])
def test_invalid_input_is_rejected_before_selection(side, fault):
    pair = [np.zeros((4, 1369), dtype=np.float32) for _ in range(2)]
    x = pair[side]
    if fault == "shape":
        pair[side] = x[None]
    elif fault == "width":
        pair[side] = x[:, :-1]
    elif fault == "dtype":
        pair[side] = x.astype(np.float64)
    elif fault == "list":
        pair[side] = x.tolist()
    elif fault == "mask":
        pair[side] = np.ma.array(x, mask=True)
    else:
        x[-1, -1] = dict(nan=np.nan, inf=np.inf, negative_inf=-np.inf)[fault]
    with pytest.raises(ValueError, match="finite FP32"):
        interleave.layouts(*pair)


def test_check_catches_corruption_in_last_hybrid():
    x = np.zeros((4, 1369), dtype=np.float32)
    layouts = interleave.layouts(x, x)
    for invalid, message in ((-1, "range"), (1369, "range"), (0, "Repeated"), (38, "D2")):
        layouts[-1, -1, -1] = invalid
        with pytest.raises(ValueError, match=message):
            interleave._check(layouts)
    with pytest.raises(ValueError, match="shape"):
        interleave._check(layouts[:, :, :-1])
