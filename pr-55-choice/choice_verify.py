"""Independent, in-memory certificate of PR55 choices on saved score fields.

The caller authenticates the fixed robust slice, preference and crowd flags
for one seed and one fit. These flags do not enter the geometric calculation.
No old CE sign or current loss can be inferred from a fitted score ordering.
All returned arrays are private intermediate values. No I/O or model calls.
"""

from collections.abc import Mapping

import numpy as np


_SIDE, _K, _QUOTA = 37, 72, 18
_N = _SIDE ** 2
_IDS = np.arange(_N)
_FIELDS = {"step", "orig", "alt", "prefer", "crowd"}
_OUTPUT = {"rank", "oldrank", "first", "pref", "forced"}


def _array(a, shape, dtype):
    if type(a) is not np.ndarray or a.shape != shape or a.dtype != dtype:
        raise ValueError("Unexpected array shape or dtype")


def _indices(a, shape, limit):
    if (type(a) is not np.ndarray or a.shape != shape or a.dtype.kind not in "iu"
            or (a < 0).any() or (a >= limit).any()):
        raise ValueError("Invalid index array")
    return a.astype(np.intp, copy=False)


def _square(grid, site):
    y, x = divmod(int(site), _SIDE)
    return grid[max(0, y - 1):y + 2, max(0, x - 1):x + 2]


def _cover(layout):
    """First slot suppressing each site, including selection of the site itself."""
    at = np.full((_SIDE, _SIDE), _K, dtype=np.int16)
    for j, site in enumerate(layout):
        if at.flat[site] != _K:
            raise ValueError("Repeated or suppressed site in layout")
        area = _square(at, site)
        np.minimum(area, j, out=area)
    return at.ravel()


def _ranks(scores, eligible, pair):
    """Absolute ranks across every eligible site, independent of map quota."""
    ranks = []
    for site in pair:
        if not eligible[site]:
            ranks.append(0)
        else:
            higher = scores > scores[site]
            earlier_tie = (scores == scores[site]) & (_IDS < site)
            ranks.append(1 + np.count_nonzero(eligible & (higher | earlier_tie)))
    return ranks


def _greedy(orders, force_at=None, target=None):
    """Restart at slot zero. A forced slot consumes no entry from its map stream."""
    free = np.ones((_SIDE, _SIDE), dtype=bool)
    flat = free.ravel()
    picks = np.empty(_K, dtype=np.int64)
    for owner, order in enumerate(orders):
        stream = iter(order)
        for offset in range(_QUOTA):
            j = owner * _QUOTA + offset
            if j == force_at:
                pick = target
            else:
                # Once suppressed, an entry remains suppressed across all maps.
                pick = next((v for v in stream if flat[v]), None)
            if pick is None or not flat[pick]:
                raise ValueError("Unavailable forced site or exhausted map")
            picks[j] = pick
            _square(free, pick)[:] = False
    return picks


def compute(D, S, A) -> dict[str, np.ndarray]:
    """Independent reference for private use on one aligned, nonempty slice.

    D has step[n], orig[n,72], alt[n] and boolean prefer[n], crowd[n].
    S is finite FP32 [n,4,1369]. A contains the fitted ordered picks [n,72].
    Columns/branches are X (old original) and Y (old exchange alternative).
    rank and oldrank are one-based eligible ranks on the fitted owner scores
    under A and orig prefixes respectively, zero if blocked. first gives the
    earliest zero-based A-prefix blocker or -1. pref is sign(score Y - score X)
    before suppression. Exact scores tie at zero irrespective of ID order.

    forced[n,2,72] stays all -1 unless both sites are prefix-eligible. Each
    branch then changes only the specified decision before recomputing every
    later pick. The old prefix affects oldrank only. No fit or seed pooling.
    """
    if (not isinstance(D, Mapping) or set(D) != _FIELDS or type(S) is not np.ndarray
            or S.ndim != 3 or not len(S)):
        raise ValueError("Expected one nonempty aligned decision panel")
    n = len(S)
    _array(S, (n, 4, _N), np.float32)
    if not np.isfinite(S).all():
        raise ValueError("Nonfinite fitted score")
    for key in ("prefer", "crowd"):
        _array(D[key], (n,), np.bool_)
    step = _indices(D["step"], (n,), _K)
    orig = _indices(D["orig"], (n, _K), _N)
    alt = _indices(D["alt"], (n,), _N)
    actual = _indices(A, (n, _K), _N)
    rank = np.empty((n, 2), dtype=np.int64)
    oldrank = np.empty_like(rank)
    first = np.empty_like(rank)
    pref = np.empty(n, dtype=np.int64)
    forced = np.full((n, 2, _K), -1, dtype=np.int64)
    for i in range(n):
        t, y = int(step[i]), int(alt[i])
        x = int(orig[i, t])
        pair = [x, y]
        old = _cover(orig[i])
        # Y must conflict with X alone in the old layout, including its suffix.
        distance = np.maximum(abs(orig[i] // _SIDE - y // _SIDE),
                              abs(orig[i] % _SIDE - y % _SIDE))
        if distance[t] != 1 or np.count_nonzero(distance < 2) != 1:
            raise ValueError("Invalid or illegal old direct exchange")
        at = _cover(actual[i])
        owner = S[i, t // _QUOTA]
        rank[i] = _ranks(owner, at >= t, pair)
        oldrank[i] = _ranks(owner, old >= t, pair)
        first[i] = np.where(at[pair] < t, at[pair], -1)
        # Comparing directly avoids overflow for opposite FP32 extrema.
        pref[i] = int(owner[y] > owner[x]) - int(owner[y] < owner[x])

        # Stable sorting keeps lower flat IDs first on exact score ties.
        orders = np.argsort(-S[i], axis=1, kind="stable").tolist()
        if not np.array_equal(_greedy(orders), actual[i]):
            raise ValueError("Fitted layout differs from independent greedy choices")
        if np.all(rank[i] > 0):
            for k, site in enumerate(pair):
                picks = _greedy(orders, t, site)
                if not np.array_equal(picks[:t], actual[i, :t]) or picks[t] != site:
                    raise ValueError("Forced prefix or selected site changed")
                if site == actual[i, t] and not np.array_equal(picks, actual[i]):
                    raise ValueError("Natural force failed to reproduce fitted suffix")
                forced[i, k] = picks
    return dict(rank=rank, oldrank=oldrank, first=first, pref=pref, forced=forced)


def verify(D, S, A, T) -> None:
    """Return None on exact agreement, else raise ValueError without row details.

    The supplied T must have exactly rank, oldrank, first, pref, forced.
    Integer widths may differ. Comparisons use original values, without
    narrowing, tolerance, sentinels inferred from other columns or mutation.
    """
    if not isinstance(T, Mapping) or set(T) != _OUTPUT:
        raise ValueError("Incorrect choice certificate fields")
    expected = compute(D, S, A)
    for key, reference in expected.items():
        value = T[key]
        if (type(value) is not np.ndarray or value.shape != reference.shape
                or value.dtype.kind not in "iu" or not np.array_equal(value, reference)):
            raise ValueError("Incorrect choice certificate field: " + key)
