"""Exact PR55 post hoc map replacements on one recipient's stored scores.

E supplies the baseline maps. Set bits replace the corresponding original
map identities with R, independently of the order used for suppression.
Outputs describe a score intervention only. They imply no model evaluation
or dense accuracy for a mixed head. No recipient state survives a call.
"""

from itertools import permutations

import numpy as np


_SIDE = 37
_N = _SIDE**2
_QUOTA = 18
_K = 4 * _QUOTA
_BIT = tuple(1 << j for j in range(_N))


def _square(j):
    y, x = divmod(j, _SIDE)
    return sum(_BIT[r * _SIDE + c]
               for r in range(max(y - 1, 0), min(y + 2, _SIDE))
               for c in range(max(x - 1, 0), min(x + 2, _SIDE)))


_EXCLUDE = tuple(_square(j) for j in range(_N))


def _plan():
    """Share identical ordered prefixes, including each predecessor's source."""
    nodes = {}
    paths = np.empty((24, 16, 4), dtype=np.intp)
    for i, order in enumerate(permutations(range(4))):
        for mask in range(16):
            parent = 0  # Empty suppression history.
            for slot, m in enumerate(order):
                source = m + 4 * ((mask >> m) & 1)
                parent = nodes.setdefault((parent, source), len(nodes) + 1)
                paths[i, mask, slot] = parent - 1
    paths.flags.writeable = False
    # Insertion order is topological. Only this input-independent plan is cached.
    return tuple(nodes), paths


_NODES, _PATHS = _plan()


def _quota(priority, blocked):
    # An immutable integer holds the union of earlier 3x3 exclusions.
    # Updating it leaves the parent history intact for sibling branches.
    chosen = []
    for j in priority:
        if not (blocked & _BIT[j]):
            chosen.append(j)
            blocked |= _EXCLUDE[j]
            if len(chosen) == _QUOTA:
                return chosen, blocked
    raise ValueError("D2 quota exhausted")


def _check(sites):
    """Independent D2 check. Any two neighbors share a 2x2 square."""
    if sites.shape != (24, 16, _K) or sites.min() < 0 or sites.max() >= _N:
        raise ValueError("Unexpected layout shape or range")
    rows = sites.reshape(-1, _K)
    taken = np.zeros((len(rows), _N), dtype=np.uint8)
    taken[np.arange(len(rows))[:, None], rows] = 1
    if not (taken.sum(1) == _K).all():
        raise ValueError("Repeated site")
    grid = taken.reshape(-1, _SIDE, _SIDE)
    adjacent = grid[:, :-1] + grid[:, 1:]
    if (adjacent[:, :, :-1] + adjacent[:, :, 1:]).max() > 1:
        raise ValueError("D2 conflict")


def layouts(e: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Return int64 [24,16,72] ordered D2 selections for finite FP32 [4,1369].

    Axis 0 follows itertools.permutations(range(4)). Mask 0 is pure E and
    15 is pure R. Bit m always controls map m, never its execution position.
    Each consecutive block of 18 follows its map's descending priority with
    lowest flat ID first on exact ties. There is no fallback or panel filtering.
    """
    for scores in (e, r):
        if (not isinstance(scores, np.ndarray) or np.ma.isMaskedArray(scores)
                or scores.shape != (4, _N) or scores.dtype != np.float32
                or not np.isfinite(scores).all()):
            raise ValueError("Expected finite FP32 [4,1369] score arrays")
    # Sort all eight rows once. At most 71 earlier picks can each block nine
    # sites, so the next eligible ID must lie within the first 640 priorities.
    ranked = np.argsort(-np.concatenate((e, r)), axis=1, kind="stable")
    priority = ranked[:, :9 * (_K - 1) + 1].tolist()
    histories = [0]
    blocks = []
    for parent, source in _NODES:
        selected, blocked = _quota(priority[source], histories[parent])
        blocks.append(selected)
        histories.append(blocked)
    sites = np.asarray(blocks, dtype=np.int64)[_PATHS].reshape(24, 16, _K)
    _check(sites)
    return sites
