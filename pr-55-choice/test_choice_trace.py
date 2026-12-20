"""Synthetic saved-score examples. No model, archive, or data access."""

import numpy as np
import pytest

from choice_trace import compute


def _neighbors(site):
    y, x = divmod(site, 37)
    return {37*r + c for r in range(max(y-1, 0), min(y+2, 37))
            for c in range(max(x-1, 0), min(x+2, 37))}


_NEAR = [_neighbors(i) for i in range(1369)]


def _panel(steps, x=684, y=685):
    t = np.asarray(steps, dtype=np.int64)
    pool = [r*37+c for r in range(0, 37, 3) for c in range(0, 37, 3)
            if r*37+c not in _NEAR[x] | _NEAR[y]][:71]
    orig = np.array([pool[:j] + [x] + pool[j:] for j in t], dtype=np.int64).reshape(len(t), 72)
    return dict(step=t, orig=orig, alt=np.full(len(t), y, dtype=np.int64),
                prefer=t % 2 == 0, crowd=t % 3 == 0)


def _order(scores):
    # Independent scalar ordering, including ascending flat-ID tie resolution.
    return [sorted(range(1369), key=lambda i: (-float(row[i]), i)) for row in scores]


def _available(order, prefix):
    blocked = set()
    for p in prefix:
        blocked.update(_NEAR[p])
    return [p for p in order if p not in blocked]


def _finish(orders, prefix=()):
    result = list(prefix)
    blocked = set()
    for p in result:
        assert p not in blocked
        blocked.update(_NEAR[p])
    for m, order in enumerate(orders):
        for p in order:
            if len(result) >= (m+1)*18:
                break
            if p not in blocked:
                result.append(p)
                blocked.update(_NEAR[p])
    assert len(result) == 72
    return result


def _oracle(d, scores):
    n = len(scores)
    actual = np.empty((n, 72), np.int64)
    rank = np.zeros((n, 2), np.int64)
    oldrank = np.zeros_like(rank)
    first = np.full_like(rank, -1)
    forced = np.full((n, 2, 72), -1, np.int64)
    pref = np.empty(n, np.int64)
    for i, t in enumerate(d["step"]):
        orders = _order(scores[i])
        a = _finish(orders)
        actual[i] = a
        x, y = d["orig"][i, t], d["alt"][i]
        owner = scores[i, t//18]
        pref[i] = int(owner[y] > owner[x]) - int(owner[y] < owner[x])
        old = _available(orders[t//18], d["orig"][i, :t])
        new = _available(orders[t//18], a[:t])
        for k, p in enumerate((x, y)):
            oldrank[i, k] = 1 + old.index(p)
            if p in new:
                rank[i, k] = 1 + new.index(p)
            else:
                first[i, k] = next(j for j, q in enumerate(a[:t]) if p in _NEAR[q])
        if x in new and y in new:
            for k, p in enumerate((x, y)):
                forced[i, k] = _finish(orders, a[:t] + [p])
    return actual, dict(rank=rank, oldrank=oldrank, first=first, pref=pref, forced=forced)


def _check(d, s):
    a, expected = _oracle(d, s)
    for x in (*d.values(), s, a):
        x.flags.writeable = False
    out = compute(d, s, a)
    assert out.keys() == expected.keys()
    for name, value in out.items():
        assert value.dtype == np.int64
        np.testing.assert_array_equal(value, expected[name])
    return out, a


def test_all_slots_randomized_signed_scores_and_ties():
    d = _panel(range(72))
    rng = np.random.default_rng(55)
    scores = rng.integers(-5, 6, (72, 4, 1369)).astype(np.float32)
    scores[1::2] = rng.standard_normal((36, 4, 1369)).astype(np.float32)
    out, a = _check(d, scores[:, :, ::-1])
    assert (out["rank"] == 0).any() and (out["oldrank"] > 0).all()
    assert (out["rank"] != out["oldrank"]).any()
    assert (out["forced"][:, :, -1] >= 0).any()
    other = dict(d, prefer=~d["prefer"], crowd=~d["crowd"])
    for key, val in compute(other, scores[:, :, ::-1], a).items():
        np.testing.assert_array_equal(val, out[key])


@pytest.mark.parametrize("x,y", [(1368, 1330), (36, 35), (1332, 1333), (0, 38)])
def test_corner_ties_absolute_ranks_and_lowest_flat_id(x, y):
    d = _panel([0], x, y)
    s = np.zeros((1, 4, 1369), dtype=np.float32)
    s[0, 0, x] = -0.
    out, a = _check(d, s)
    assert a[0, 0] == 0 and out["pref"][0] == 0
    np.testing.assert_array_equal(out["rank"], [[x+1, y+1]])
    np.testing.assert_array_equal(out["oldrank"], out["rank"])
    np.testing.assert_array_equal(out["forced"][0, :, 0], [x, y])
    assert (out["first"] == -1).all()


def test_first_blocker_self_shared_multiple_and_only_one_free():
    x, y = 684, 685
    prefix = [(x-1, 0, 1368), (0, y+1, 1368), (x-1, 0, y+1),
              (0, x, 1368), (0, 1368, y), (x-37, 0, x+37), (0, 300, 1368)]
    d = _panel([3]*len(prefix), x, y)
    s = np.zeros((len(prefix), 4, 1369), np.float32)
    s[:, 0, [x, y]] = [2, 3]
    for i, sites in enumerate(prefix):
        s[i, 0, list(sites)] = [90, 80, 70]
    out, a = _check(d, s)
    np.testing.assert_array_equal(a[:, :3], prefix)
    np.testing.assert_array_equal(out["first"], [[0, -1], [-1, 1], [0, 2],
                                                [1, 1], [2, 2], [0, 0], [-1, -1]])
    np.testing.assert_array_equal(out["rank"][:2], [[0, 1], [1, 0]])
    np.testing.assert_array_equal(out["pref"], [1, 1, 1, -1, 1, 1, 1])
    assert (out["forced"][:-1] == -1).all()
    np.testing.assert_array_equal(out["forced"][-1, 1], a[-1])


def test_owner_boundaries_earlier_owner_block_and_exact_last_slot():
    steps = [0, 17, 18, 35, 36, 53, 54, 71]
    d = _panel(steps)
    s = np.zeros((len(steps), 4, 1369), np.float32)
    for i in range(len(steps)):
        for m in range(4):
            s[i, m, d["orig"][i, 18*m:18*(m+1)]] = np.arange(100, 82, -1)
    out, a = _check(d, s)
    np.testing.assert_array_equal(a, d["orig"])
    np.testing.assert_array_equal(out["rank"], out["oldrank"])
    np.testing.assert_array_equal(out["forced"][:, 0], a)
    assert (out["pref"] == -1).all()
    assert out["forced"][-1, 1, 71] == d["alt"][-1]
    np.testing.assert_array_equal(out["forced"][-1, 1, :71], a[-1, :71])

    # A previous map takes Y. The next owner prefers X, now unavailable.
    d = _panel([18])
    s = np.zeros((1, 4, 1369), np.float32)
    s[0, 0, d["orig"][0, :17]] = np.arange(100, 83, -1)
    s[0, 0, 685] = 1
    s[0, 1, 684] = 2
    out, _ = _check(d, s)
    np.testing.assert_array_equal(out["first"], [[17, 17]])
    assert out["oldrank"][0, 0] == 1 and out["pref"][0] == -1


def test_tie_larger_original_smaller_alternative_and_no_score_arithmetic():
    d = _panel([0]*4, 685, 684)
    s = np.zeros((4, 4, 1369), np.float32)
    hi = np.finfo(np.float32).max
    up = np.nextafter(np.float32(1), np.float32(2))
    s[:, 0, 685] = [1, hi, -hi, up]
    s[:, 0, 684] = [1, -hi, hi, 1]
    with np.errstate(all="raise"):
        out, a = _check(d, s)
    np.testing.assert_array_equal(out["pref"], [0, -1, 1, -1])
    np.testing.assert_array_equal(a[:, 0], [684, 685, 684, 685])
    np.testing.assert_array_equal(out["rank"][0], [2, 1])


def test_full_order_check_rejects_tie_swaps_even_after_blocked_probe():
    d = _panel([1], 0, 1)
    s = np.zeros((1, 4, 1369), np.float32)
    a, _ = _oracle(d, s)
    for j in (0, 17, 35, 53, 70):
        wrong = a.copy()
        wrong[:, [j, j+1]] = wrong[:, [j+1, j]]
        with pytest.raises(ValueError, match="Stored layout"):
            compute(d, s, wrong)
    stale = s.copy()
    stale[0, 3, 1368] = 1
    with pytest.raises(ValueError, match="Stored layout"):
        compute(d, stale, a)


def test_last_pick_can_require_inspecting_priority_640():
    # The first 71 centers block disjoint 3x3 squares. All 639 blocked sites
    # outrank the final natural winner on the last owner's score map.
    centers = [37*r+c for r in range(1, 36, 3) for c in range(1, 36, 3)][:72]
    d = _panel([0], centers[0], centers[0]+1)
    d["orig"][0] = centers
    blocked = set().union(*(_NEAR[p] for p in centers[:-1]))
    assert len(blocked) == 639
    s = np.zeros((1, 4, 1369), np.float32)
    s[0, 3, list(blocked)] = 2
    for j, p in enumerate(centers[:-1]):
        s[0, j//18, p] = 100-j
    s[0, 3, centers[-1]] = 1
    out, a = _check(d, s)
    np.testing.assert_array_equal(a[0], centers)
    np.testing.assert_array_equal(out["forced"][0, 0], centers)


@pytest.mark.parametrize("x,y", [(36, 37), (37, 36), (0, 0), (0, 2), (1368, 0)])
def test_reject_row_wrap_identity_and_non_neighbors(x, y):
    d = _panel([3], x, y)
    with pytest.raises(ValueError, match="adjacent"):
        compute(d, np.zeros((1, 4, 1369), np.float32), d["orig"])


@pytest.mark.parametrize("j", [0, 71])
def test_check_direct_exchange_against_full_original_even_after_step(j):
    d = _panel([3])
    d["orig"][0, j] = 686  # Two from X but one from Y.
    with pytest.raises(ValueError, match="prefix or suffix"):
        compute(d, np.zeros((1, 4, 1369), np.float32), d["orig"])


@pytest.mark.parametrize("offset", [0, 1, 37, 38])
def test_conflict_elsewhere_in_original(offset):
    d = _panel([5])
    d["orig"][0, 68] = d["orig"][0, 0] + offset
    with pytest.raises(ValueError, match="D2"):
        compute(d, np.zeros((1, 4, 1369), np.float32), d["orig"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_reject_nonfinite_scores_in_other_maps(bad):
    d = _panel([0])
    s = np.zeros((1, 4, 1369), np.float32)
    s[0, 3, 1368] = bad
    with pytest.raises(ValueError, match="Nonfinite"):
        compute(d, s, d["orig"])


def test_bad_metadata_shapes_types_and_bounds():
    d = _panel([3])
    s = np.zeros((1, 4, 1369), np.float32)
    a, _ = _oracle(d, s)
    for k in d:
        with pytest.raises(ValueError):
            compute({j: v for j, v in d.items() if j != k}, s, a)
        for wrong in (d[k][:0], d[k].astype(float), np.ma.array(d[k], mask=False)):
            with pytest.raises(ValueError):
                compute({**d, k: wrong}, s, a)
    for k, value in (("step", -1), ("step", 72), ("alt", -1), ("orig", 1369),
                     ("alt", np.iinfo(np.uint64).max)):
        with pytest.raises(ValueError):
            compute({**d, k: np.full(d[k].shape, value)}, s, a)
    for wrong in (s[0], s[:, :3], s[:, :, :-1], s.astype(np.float64), np.ma.array(s)):
        with pytest.raises(ValueError):
            compute(d, wrong, a)
    for wrong in (a[0], a[:, :71], a.astype(bool), a.astype(float), np.ma.array(a), a+1369):
        with pytest.raises(ValueError):
            compute(d, s, wrong)


def test_unsigned_indices_and_zero_rows():
    d = _panel([0, 18, 71])
    s = np.zeros((3, 4, 1369), np.float32)
    a, expected = _oracle(d, s)
    for k in ("step", "orig", "alt"):
        d[k] = d[k].astype(np.uint16)
    actual = compute(d, s, a.astype(np.uint16))
    empty = compute({k: v[:0] for k, v in d.items()}, s[:0], a[:0])
    for k, v in expected.items():
        np.testing.assert_array_equal(actual[k], v)
        np.testing.assert_array_equal(empty[k], v[:0])


def test_prefix_can_change_rank_without_blocking_either_candidate():
    d = _panel([1, 1])
    assert (d["orig"][:, 0] == 0).all()
    s = np.zeros((2, 4, 1369), np.float32)
    s[:, 0, [1368, 1367, 684, 685]] = [9, 8, 7, 6]
    # Another candidate within one cell of X, two from Y. Forcing Y
    # permits the displaced natural winner to return at the following slot.
    s[1, 0, 683] = 7.5
    out, a = _check(d, s)
    np.testing.assert_array_equal(a[:, :2], [[1368, 684], [1368, 683]])
    np.testing.assert_array_equal(out["oldrank"], [[3, 4], [4, 5]])
    np.testing.assert_array_equal(out["rank"], [[1, 2], [2, 3]])
    assert (out["first"] == -1).all()
    assert (out["forced"][:, :, 0] == 1368).all()
    assert out["forced"][1, 1, 2] == 683
    assert 683 not in out["forced"][1, 0]
