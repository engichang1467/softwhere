"""Exact offline certificate for one recipient's PR55 map interventions.

Each path carries its own suppression history across all four quotas.
For each site x let T(x) be the first zero-based slot within Chebyshev
distance one of x, or 72 if none. At slot j, x is eligible iff T(x) >= j.
The chosen site itself must have T(x) == j. Every site ranked ahead of
it by the current map must have T(x) < j. These two conditions certify
the unique greedy decision, including the lowest-ID tie rule, at every
slot by induction. Later choices cannot remove an earlier competitor.

This checks the supplied scores and layouts only. Stored endpoint identity,
coverage and the descriptive attribution are separate caller checks.
"""

from itertools import permutations

import numpy as np


_SIDE, _MAPS, _QUOTA = 37, 4, 18
_N, _K = _SIDE ** 2, _MAPS * _QUOTA
_MASKS = 1 << _MAPS
_ORDERS = tuple(permutations(range(_MAPS)))
# First four score rows are E, second four R. Bits refer to map identity.
_SOURCE = np.array([[m + _MAPS * ((mask >> m) & 1) for m in order]
                    for order in _ORDERS for mask in range(_MASKS)], dtype=np.intp)
_PATH = np.arange(len(_SOURCE))[:, None]
_SLOT = np.arange(_K, dtype=np.int16)
_ID = np.arange(_N, dtype=np.int16)


def _neighborhoods():
    # Border padding goes to a discarded column. No flat-index wraparound.
    board = np.pad(_ID.reshape(_SIDE, _SIDE), 1, constant_values=_N)
    windows = np.lib.stride_tricks.sliding_window_view(board, (3, 3))
    return windows.reshape(_N, 9).copy()


_NEAR = _neighborhoods()


def verify(e: np.ndarray, r: np.ndarray, sites: np.ndarray) -> None:
    """Raise ValueError on invalid scores, layouts, D2 or any non-greedy pick.

    e and r are finite float32 arrays [4, 1369]. sites is signed int32 or
    int64 [24, 16, 72] in lexicographic map order, then ascending subset
    mask. Map m uses r iff bit m is set. Inputs are read only. No path
    records, site IDs or scores are returned or included in errors.
    """
    for scores in (e, r):
        if (not isinstance(scores, np.ndarray) or np.ma.isMaskedArray(scores)
                or scores.shape != (_MAPS, _N) or scores.dtype != np.float32
                or not np.isfinite(scores).all()):
            raise ValueError("Expected four finite FP32 maps per endpoint")
    if (not isinstance(sites, np.ndarray) or np.ma.isMaskedArray(sites)
            or sites.shape != (len(_ORDERS), _MASKS, _K)
            or sites.dtype not in (np.int32, np.int64)
            or sites.min() < 0 or sites.max() >= _N):
        raise ValueError("Invalid layout shape, integer type or site range")
    picks = np.asarray(sites).reshape(len(_SOURCE), _K)

    # A repeated index must receive the earliest suppression, never the last.
    first = np.full((len(_SOURCE), _N + 1), _K, dtype=np.int16)
    np.minimum.at(first, (_PATH[:, :, None], _NEAR[picks]), _SLOT[None, :, None])
    if np.any(first[_PATH, picks] != _SLOT):
        raise ValueError("Repeated site or distance-two exclusion violated")

    both = np.concatenate((np.asarray(e), np.asarray(r)), axis=0)
    order = np.lexsort((np.broadcast_to(_ID, both.shape), -both), axis=1).astype(np.int16)
    rank = np.empty_like(order)
    rank[np.arange(len(order))[:, None], order] = _ID

    # Prefix column k covers exactly the k strictly better sites. Reuse one
    # path-by-site slab for the four episodes, avoiding a path-slot-site cube.
    prefix = np.empty_like(first)
    prefix[:, 0] = -1
    for episode, source in enumerate(_SOURCE.T):
        slots = slice(episode * _QUOTA, (episode + 1) * _QUOTA)
        chosen_rank = rank[source[:, None], picks[:, slots]]
        prefix[:, 1:] = first[_PATH, order[source]]
        np.maximum.accumulate(prefix, axis=1, out=prefix)
        if np.any(prefix[_PATH, chosen_rank] >= _SLOT[slots]):
            raise ValueError("An eligible site outranks a supplied pick")
