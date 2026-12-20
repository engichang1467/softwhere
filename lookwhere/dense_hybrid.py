"""Frozen K=72 selectors with protected per-map anchors and legal gap fills."""

from hashlib import blake2b

import numpy as np

from .dense_disruption import GRID, K, SOURCES, _BLOCK, require_d2


N = GRID**2
ARMS = ("native", "gap4", "gap8", "rand4", "rand8")
METHODS = tuple(f"{s}_{a}" for s in SOURCES for a in ARMS) + ("grid", "random_d2")
# Squared grid distances fit in signed int16, including the -1 exclusion sentinel.
_Y, _X = divmod(np.arange(N, dtype=np.int16), GRID)
_D2 = (_X[:, None] - _X)**2 + (_Y[:, None] - _Y)**2
_D2.flags.writeable = False
_BORDER = (_X == 0) | (_X == GRID-1) | (_Y == 0) | (_Y == GRID-1)
_BORDER.flags.writeable = False


def vacancies(maps, count):
    if maps not in (1, 4) or count not in (4, 8):
        raise ValueError("Expected one or four maps and four or eight fills")
    return np.arange(K).reshape(maps, -1)[:, -count // maps:].ravel()


def native(scores, *, k=K):
    """Exact stable D2 ranking without dispatching 72 separate CPU tensor ops."""
    if (scores.shape not in ((1, N), (4, N)) or scores.dtype != np.float32
            or not np.isfinite(scores).all()):
        raise ValueError("Expected finite FP32 score maps")
    if type(k) is not int or (k != K and (k != 64 or len(scores) != 1)):
        raise ValueError("Only single-map D2 can stop early at the 64-site prefix")
    return _ordered_d2(scores, k)


def _ordered_d2(scores, k):
    """Stable shared suppression with equal quotas, after caller validation."""
    blocked = set()
    result = []
    quota = k // len(scores)
    for row in np.argsort(-scores, axis=1, kind="stable"):
        stop = len(result) + quota
        for cell in row.tolist():
            if cell not in blocked:
                result.append(cell)
                blocked.update(_BLOCK[cell])
                if len(result) == stop:
                    break
        if len(result) != stop:
            raise ValueError("D2 exhausted unexpectedly")
    return np.asarray(result, dtype=np.int64)


def permutation(key, seed):
    if not isinstance(key, str) or not key or seed not in (42, 43):
        raise ValueError("Invalid replacement identity")
    h = blake2b(f"hybrid:{seed}:{key}".encode(), digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(h, "little")).permutation(N)


def replace(sites, maps, arm, key, seed):
    """Retain native slots. All original sites remain ineligible as destinations."""
    if arm not in (*ARMS, "cap8") or sites.shape != (K,) or maps not in (1, 4):
        raise ValueError("Bad layout intervention")
    require_d2(sites)
    if arm == "native":
        return sites
    # A valid layout can fit uint8 even when a replacement will not.
    if np.iinfo(sites.dtype).max < N - 1:
        sites = sites.astype(np.int64)
    slots = vacancies(maps, int(arm[-1]))
    retained = np.delete(sites, slots)
    nearest = _D2[retained].min(0)
    nearest[sites] = -1
    out = sites.copy()
    order = iter(permutation(key, seed).tolist()) if arm.startswith("rand") else None
    # The allowance is for newly inserted sites on this crop. Never force it.
    remaining = int(_BORDER[sites[slots]].sum()) if arm == "cap8" else None
    if remaining == 0:
        nearest[_BORDER] = -1
    for slot in slots:
        # On the integer lattice, squared distance >= 4 iff Chebyshev distance >= 2.
        # Subsequent insertions can only reduce eligibility, so a single scan suffices.
        dest = (int(nearest.argmax()) if order is None
                else next((p for p in order if nearest[p] >= 4), -1))
        if dest < 0 or nearest[dest] < 4:
            raise ValueError("No eligible replacement")
        out[slot] = dest
        np.minimum(nearest, _D2[dest], out=nearest)
        if remaining is not None and _BORDER[dest]:
            remaining -= 1
            if remaining == 0:
                nearest[_BORDER] = -1
    return out


def audit_panel(panel, keys, seed):
    """Check all anchors, fills, endpoints and exact overlaps independently of batch size."""
    if panel.shape != (len(keys), len(METHODS), K):
        raise ValueError("Bad hybrid panel shape")
    require_d2(panel)
    for row, key in zip(panel, keys, strict=True):
        for start, maps in ((0, 4), (len(ARMS), 1)):
            original = row[start]
            for index, arm in enumerate(ARMS[1:], 1):
                modified = row[start + index]
                slots = vacancies(maps, int(arm[-1]))
                if (not np.array_equal(np.flatnonzero(original != modified), slots)
                        or np.isin(modified[slots], original).any()):
                    raise ValueError("Replaced a protected site or recycled an original ID")
                if not np.array_equal(modified, replace(original, maps, arm, key, seed)):
                    raise ValueError("Inconsistent spatial completion")
