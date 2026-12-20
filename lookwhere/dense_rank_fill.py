"""Opt-in score-aware completion of the exact eight vacancies used by gap-8."""

from hashlib import blake2b

import numpy as np

from .dense_disruption import GRID, K, require_d2
from .dense_hybrid import N, _BORDER, _D2, vacancies


ARMS = ("rank8", "sham8")
RULE = "rank8-v1"
_Y, _X = divmod(np.arange(N), GRID)
_DEPTH = np.minimum.reduce((_Y, _X, GRID-1-_Y, GRID-1-_X))
_DEPTH.flags.writeable = False


def priorities(key, seed):
    """The two selectors restrict the same priorities to their own initial pools."""
    if not isinstance(key, str) or not key or seed not in (42, 43):
        raise ValueError("Missing rank-fill identity")
    token = blake2b(f"{RULE}:{seed}:{key}".encode(), digest_size=16).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(token, "little"))).permutation(N)


def ring_shuffle(scores, eligible, priority):
    """Permute whole map vectors once. Ineligible peaks cannot enter the control."""
    legal = np.flatnonzero(eligible)
    rings = _DEPTH[legal]
    dst = legal[np.argsort(rings, kind="stable")]
    src = legal[np.lexsort((priority[legal], rings))]
    sham = scores.copy()
    sham[:, dst] = scores[:, src]
    return sham


def _codes(scores):
    """Compress finite FP32 scores once. Equal values must get equal codes."""
    order = np.argsort(scores, axis=1)
    sorted_values = np.take_along_axis(scores, order, axis=1)
    codes = np.empty_like(order)
    np.put_along_axis(codes, order, np.cumsum(sorted_values != np.roll(sorted_values, 1, axis=1),
                                               axis=1), axis=1)
    return codes


def _midrank2(x):
    """Twice the ascending zero-based midrank from a histogram of integer keys."""
    hist = np.bincount(x)
    return (2 * hist.cumsum() - hist - 1)[x]


def fill(sites, scores, arm, key, seed):
    """Equal rank weights on *current* candidates, using the vacant slot's map."""
    if (arm not in ARMS or sites.shape != (K,) or scores.shape not in ((4, N), (1, N))
            or scores.dtype != np.float32 or not np.isfinite(scores).all()
            or not isinstance(key, str) or not key or seed not in (42, 43)):
        raise ValueError("Invalid ranked completion inputs")
    require_d2(sites)
    maps = len(scores)
    slots = vacancies(maps, 8)
    out = sites.astype(np.int64)
    nearest = _D2[np.delete(out, slots)].min(0)
    nearest[out] = -1
    allowance = int(_BORDER[out[slots]].sum())
    if not allowance:
        nearest[_BORDER] = -1
    if arm == "sham8":
        scores = ring_shuffle(scores, nearest >= 4, priorities(key, seed))
    codes = _codes(scores)
    for slot in slots:
        legal = np.flatnonzero(nearest >= 4)
        if not legal.size:
            raise ValueError("No eligible score-aware replacement")
        dist = nearest[legal]
        merit = _midrank2(dist) + _midrank2(codes[slot // (K // maps), legal])
        # One unit of rank dominates every possible distance on this lattice.
        # Ordered IDs and first argmax break remaining ties in row-major order.
        dest = legal[np.argmax(merit * (2 * GRID**2) + dist)]
        out[slot] = dest
        np.minimum(nearest, _D2[dest], out=nearest)
        if _BORDER[dest]:
            allowance -= 1
            if not allowance:
                nearest[_BORDER] = -1
    return out
