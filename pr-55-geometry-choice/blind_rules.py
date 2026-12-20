"""Post hoc PR55 whole-arm rules based only on selected locations.

Process each seed separately. The caller aligns images and arms, resolves
ties and evaluates chosen outputs. These scores require all five layouts
and retain also requires the frozen layout. They establish neither the cost
of a deployable router nor a generalization or quality guarantee.
"""

import numpy as np


_SIDE = 37
_CELLS = _SIDE**2
_ARMS = 5
_K = 72
_CHUNK = 8

# The lookup depends only on grid geometry. Each axis square is <= 1296
# and each entry <= 2592, so int16 is exact. Sum distances in signed int64.
_AXIS = np.arange(_SIDE, dtype=np.int16)
_SQUARE = np.square(_AXIS[:, None] - _AXIS)
_DISTANCE = (_SQUARE[:, None, :, None] + _SQUARE[None, :, None, :]).reshape(_CELLS, _CELLS)
_DISTANCE.flags.writeable = False


def _layouts(x, tail):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.ndim != len(tail) + 1 or x.shape[1:] != tail or x.dtype != np.int64):
        raise ValueError("Expected int64 K72 layouts with the required axes")
    if x.size and (x.min() < 0 or x.max() >= _CELLS):
        raise ValueError("Site outside the 37 by 37 grid")
    return np.asarray(x)


def scores(sites, ref) -> dict[str, np.ndarray]:
    """Return private signed int64 [n,5] scores, higher is better.

    sites [n,5,72] follows control, exchange, replay, live_exchange,
    live_replay. ref [n,72] is the untouched frozen-head selection.
    retain counts shared sites with ref. medoid sums overlaps with the
    other four candidates, counting each other arm separately. spread
    negates the sum over all grid cells of the minimum squared Euclidean
    distance to a selected site. Exact ties are preserved. For the main
    rule argmax(axis=1) selects the lowest arm index on ties.
    """
    sites = _layouts(sites, (_ARMS, _K))
    ref = _layouts(ref, (_K,))
    n = len(sites)
    if len(ref) != n:
        raise ValueError("Candidate and reference row counts differ")
    result = {name: np.empty((n, _ARMS), dtype=np.int64)
              for name in ("retain", "medoid", "spread")}
    for start in range(0, n, _CHUNK):
        block = slice(start, start + _CHUNK)
        picks = sites[block]
        seen = np.zeros((len(picks), _ARMS + 1, _CELLS), dtype=bool)
        arms = seen[:, :_ARMS]
        np.put_along_axis(arms, picks, True, axis=-1)
        np.put_along_axis(seen[:, _ARMS], ref[block], True, axis=-1)
        if (seen.sum(axis=-1) != _K).any():
            raise ValueError("Repeated site within a K72 layout")

        result["retain"][block] = (arms & seen[:, _ARMS:]).sum(axis=-1, dtype=np.int64)
        # Each selected cell contributes one hit per other arm using it.
        frequency = arms.sum(axis=1, keepdims=True, dtype=np.int64)
        result["medoid"][block] = (arms * (frequency - 1)).sum(axis=-1, dtype=np.int64)
        # At most 8 * 5 * 72 * 1369 int16 entries, independent of panel size.
        nearest = _DISTANCE[picks].min(axis=2)
        result["spread"][block] = -nearest.sum(axis=-1, dtype=np.int64)
    return result
