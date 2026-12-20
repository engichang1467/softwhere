"""Trace fixed PR53 choices in one PR55 fit from its saved selector scores.

The caller authenticates the confirmed reversal subset and supplies one seed
and fit at a time. All arrays, including the hypothetical layouts, stay in
private memory. These are descriptive fixed-score decisions. They cannot
measure current CE, causal credit or the quality of either forced layout.
"""

from collections.abc import Mapping

import numpy as np


_SIDE, _K, _QUOTA = 37, 72, 18
_SIZE = _SIDE**2
_IDS = np.arange(_SIZE)
_SLOTS = np.arange(_K)
# Repeated edge indices simply set the same boolean again. No row wrap.
_PAD = np.pad(_IDS.reshape(_SIDE, _SIDE), 1, mode="edge")
_NEAR = np.lib.stride_tricks.sliding_window_view(_PAD, (3, 3)).reshape(_SIZE, 9)


def _array(x, shape, dtype):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.shape != shape
            or x.dtype != dtype):
        raise ValueError("Unexpected array shape or dtype")
    return np.asarray(x)


def _indices(x, shape, limit):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.shape != shape
            or x.dtype.kind not in "iu" or (x < 0).any() or (x >= limit).any()):
        raise ValueError("Invalid step or site indices")
    return np.asarray(x, dtype=np.int64)


def _distance(x, y):
    return np.maximum(abs(x // _SIDE - y // _SIDE), abs(x % _SIDE - y % _SIDE))


def _check_layout(layout):
    # Independent D2 check: no 2x2 square can contain two different picks.
    occupied = np.zeros((len(layout), _SIZE), dtype=np.uint8)
    occupied[np.arange(len(layout))[:, None], layout] = 1
    grid = occupied.reshape(len(layout), _SIDE, _SIDE)
    vertical = grid[:, 1:] + grid[:, :-1]
    if (occupied.sum(1) != _K).any() or (vertical[:, :, 1:] + vertical[:, :, :-1] > 1).any():
        raise ValueError("Duplicate or conflicting D2 sites")


def _check_actual(scores, actual):
    """Recompute every unforced winner, independently of the suffix sort."""
    rows = np.arange(len(actual))
    free = np.ones((len(rows), _SIZE), dtype=bool)
    for j, stored in enumerate(actual.T):
        owner = scores[:, j // _QUOTA]
        peak = np.max(owner, axis=1, where=free, initial=-np.inf)
        winner = (free & (owner == peak[:, None])).argmax(axis=1)
        if not np.array_equal(winner, stored):
            raise ValueError("Stored layout disagrees with greedy owner scores or tie order")
        free[rows[:, None], _NEAR[winner]] = False


def _available(layout, before):
    free = np.ones((len(layout), _SIZE), dtype=bool)
    row, slot = np.nonzero(before)
    free[row[:, None], _NEAR[layout[row, slot]]] = False
    return free


def _ranks(free, pair, ahead):
    eligible = np.take_along_axis(free, pair, axis=1)
    better = np.count_nonzero(free[:, None, :] & ahead, axis=2)
    return np.where(eligible, better + 1, 0).astype(np.int64, copy=False)


def _force(scores, actual, step, pair, free, rank):
    forced = np.full((len(step), 2, _K), -1, dtype=np.int64)
    keep = np.flatnonzero((rank > 0).all(axis=1))
    if not keep.size:
        return forced
    # Two independent D2 states per reachable row share one score ordering.
    order = np.argsort(-scores[keep], axis=-1, kind="stable")
    rows = np.arange(2 * len(keep))
    source = rows // 2
    slot = step[keep][source]
    chosen = actual[keep][source]
    remaining = free[keep][source]
    pick = pair[keep].reshape(-1)
    chosen[rows, slot] = pick
    remaining[rows[:, None], _NEAR[pick]] = False
    for j in range(int(slot.min()) + 1, _K):
        active = np.flatnonzero(slot < j)
        # At most 9*j IDs can be blocked by j previous picks.
        priority = order[source[active], j // _QUOTA, :9*j + 1]
        pos = remaining[active[:, None], priority].argmax(axis=1)
        pick = priority[np.arange(len(active)), pos]
        if not remaining[active, pick].all():
            raise ArithmeticError("Unexpected D2 exhaustion")
        chosen[active, j] = pick
        remaining[active[:, None], _NEAR[pick]] = False
    _check_layout(chosen)
    forced[keep] = chosen.reshape(-1, 2, _K)
    row, branch = np.nonzero(rank[keep] == 1)
    if not np.array_equal(forced[keep[row], branch], actual[keep[row]]):
        raise ArithmeticError("Forcing the natural winner changed the layout")
    return forced


def compute(D, S, A) -> dict[str, np.ndarray]:
    """Return only private int64 arrays for aligned, pre-sliced decisions.

    D contains step, orig, alt, prefer and crowd. The last two flags describe
    the original panel and never affect ranking or selection. S is the fitted
    float32 score field [n,4,1369]. A is the fitted ordered layout [n,72].

    Columns are X (original at step) and Y (adjacent alternative). rank and
    oldrank [n,2] use fitted scores and the fitted or original prefix,
    respectively. Eligible ranks start at 1, with lower IDs first on exact
    ties. Blocked rank is 0. first [n,2] is the earliest zero-based blocker
    in the fitted prefix or -1. pref [n] compares raw owner Y versus X,
    +1 higher, -1 lower, 0 tied, even when blocked. forced [n,2,72] holds
    each branch's fitted prefix, forced pick and greedy suffix. Both branches
    are entirely -1 whenever either candidate was blocked.
    """
    if not isinstance(D, Mapping) or not isinstance(S, np.ndarray) or S.ndim != 3:
        raise ValueError("Expected a decision mapping and fitted score tensor")
    n = len(S)
    scores = _array(S, (n, 4, _SIZE), np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite selector score")
    step = _indices(D.get("step"), (n,), _K)
    orig = _indices(D.get("orig"), (n, _K), _SIZE)
    alt = _indices(D.get("alt"), (n,), _SIZE)
    for key in ("prefer", "crowd"):
        _array(D.get(key), (n,), np.bool_)
    actual = _indices(A, (n, _K), _SIZE)
    rows = np.arange(n)
    pair = np.column_stack((orig[rows, step], alt))
    _check_layout(orig)
    if (_distance(*pair.T) != 1).any():
        raise ValueError("Alternative must be an adjacent distinct site")
    if not np.array_equal(_distance(orig, alt[:, None]) < 2, _SLOTS == step[:, None]):
        raise ValueError("Alternative conflicts with the original prefix or suffix")
    _check_actual(scores, actual)

    before = _SLOTS < step[:, None]
    free = _available(actual, before)
    old_free = _available(orig, before)
    owner = scores[rows, step // _QUOTA]
    raw = np.take_along_axis(owner, pair, axis=1)
    x, y = raw.T
    pref = (y > x).astype(np.int64) - (y < x).astype(np.int64)
    ahead = ((owner[:, None, :] > raw[:, :, None])
             | ((owner[:, None, :] == raw[:, :, None]) & (_IDS < pair[:, :, None])))
    rank = _ranks(free, pair, ahead)
    oldrank = _ranks(old_free, pair, ahead)

    # Direct distances also catch earlier picks of the candidate itself.
    blockers = before[:, None, :] & (_distance(actual[:, None, :], pair[:, :, None]) < 2)
    first = np.where(blockers.any(axis=2), blockers.argmax(axis=2), -1).astype(np.int64)
    if ((oldrank == 0).any() or not np.array_equal(rank == 0, first >= 0)
            or not np.array_equal(rank == 1, actual[rows, step, None] == pair)):
        raise ArithmeticError("Inconsistent prefix, rank or blocker")
    forced = _force(scores, actual, step, pair, free, rank)
    return dict(rank=rank, oldrank=oldrank, first=first, pref=pref, forced=forced)
