"""Geometry-only D2 controls and a label-free position correction at K=72."""

from hashlib import blake2b

import numpy as np


GRID = 37
K = 72
RADII = (4, 8)
SOURCES = ("soft", "matched")
NAMES = tuple(f"{s}_{a}" for s in SOURCES
              for a in ("native", "r4a", "r4b", "r8a", "r8b", "mild_a", "mild_b", "corrected", "sham", "rolled"))
DIRECTIONS = np.array([(0, 1), (0, -1), (1, 0), (-1, 0)])
SHUFFLE = np.random.default_rng(42).permutation(GRID**2)


def _footprint(i):
    y, x = divmod(i, GRID)
    return tuple(a * GRID + b for a in range(max(0, y-1), min(GRID, y+2))
                 for b in range(max(0, x-1), min(GRID, x+2)))


_BLOCK = tuple(_footprint(i) for i in range(GRID**2))


def require_d2(sites):
    a = np.asarray(sites)
    if (a.ndim < 1 or a.shape[-1] != K or a.size == 0 or a.dtype.kind not in "iu"
            or a.min() < 0 or a.max() >= GRID**2):
        raise ValueError("Expected 72 integer site IDs per layout on the 37x37 grid")
    for row in a.reshape(-1, K).tolist():
        forbidden = set()
        for i in row:
            if i in forbidden:
                raise ValueError("Repeated site or D2 violation")
            forbidden.update(_BLOCK[i])


def _attempt(row, directions, orders, radius):
    # Require clearance from *all* original sites, even the ones being moved.
    blocked = {v for i in row for v in _BLOCK[i]}
    out = list(row)
    for (dy, dx), order in zip(directions, orders, strict=True):
        for j in order:
            if row[j] != out[j]:
                continue
            y, x = divmod(row[j], GRID)
            y, x = y + radius * dy, x + radius * dx
            site = y * GRID + x
            if 0 <= y < GRID and 0 <= x < GRID and site not in blocked:
                out[j] = site
                blocked.update(_BLOCK[site])
                break
        else:
            return None
    return out


def paired_moves(native, image_id, seed, radius):
    """Return [S,L] × two repeats × ordered sites, with one joint strength.

    The random streams depend only on the recipient, seed and radius. Try the
    same directions and source-slot permutations on both methods. When either
    fails, retry the pair. At a reduced strength, recompute both replicates.
    """
    native = np.asarray(native)
    require_d2(native)
    if (native.shape != (2, K) or radius not in RADII or seed not in (42, 43)
            or not isinstance(image_id, str) or not image_id):
        raise ValueError("Expected a seeded pair and a supported fixed radius")
    for strength in range(6, 0, -1):
        repeats = []
        for rep in range(2):
            key = f"move-v1:{seed}:{image_id}:{radius}:{strength}:{rep}".encode()
            rng = np.random.default_rng(int.from_bytes(blake2b(key, digest_size=16).digest(), "big"))
            for _ in range(12):
                directions = rng.permutation(np.tile(DIRECTIONS, (strength, 1))).tolist()
                orders = rng.permuted(np.tile(np.arange(K), (4*strength, 1)), axis=1).tolist()
                pair = [_attempt(row, directions, orders, radius) for row in native.tolist()]
                if all(p is not None for p in pair):
                    repeats.append(pair)
                    break
            else:
                break
        if len(repeats) == 2:
            return np.asarray(repeats, dtype=np.int64).transpose(1, 0, 2)
    return np.repeat(native[:, None], 2, axis=1)


def audit_moves(native, moved, radius):
    """Independently check slot displacement, exclusion and retained-site count."""
    base = np.asarray(native)
    post = np.asarray(moved)
    require_d2(base)
    require_d2(post)
    if base.shape != (2, K) or post.shape != (2, 2, K) or radius not in RADII:
        raise ValueError("Bad displacement audit inputs")
    old = np.stack(divmod(base.astype(np.int64), GRID), axis=-1)
    new = np.stack(divmod(post.astype(np.int64), GRID), axis=-1)
    delta = new - old[:, None]
    changed = (delta != 0).any(axis=-1)
    m = int(changed[0, 0].sum())
    hist = (delta[..., None, :] == radius * DIRECTIONS).all(axis=-1).sum(axis=-2)
    if m > 24 or m % 4 or (changed.sum(axis=-1) != m).any() or (hist != m // 4).any():
        raise ValueError("Unmatched move count or signed displacement")
    # This is the distance to the nearest original location, which need
    # not be the site whose slot was displaced.
    distances = np.abs(new[..., None, :] - old[:, None, None]).max(axis=-1).min(axis=-1)
    if (distances[changed] < 2).any() or ((distances == 0).sum(axis=-1) != K - m).any():
        raise ValueError("Moved destinations overlap original neighborhoods")
    gaps = np.abs(new[..., None, :] - new[..., None, :, :]).max(axis=-1)
    if ((gaps < 2) & ~np.eye(K, dtype=bool)).any():
        raise ValueError("Independent D2 check failed")
    reverse = np.abs(new[..., None, :] - old[:, None, None]).max(axis=-1).min(axis=-2)
    return m, np.stack([distances, reverse], axis=-1)


def mild_moves(native, moved, image_id, seed):
    """Keep two legal four-cell changes per direction in each full replicate."""
    if audit_moves(native, moved, 4)[0] < 8:
        raise ValueError("Insufficient moves for mild sensitivity")
    out = np.repeat(np.asarray(native, dtype=np.int64)[:, None], 2, axis=1)
    dy, dx = divmod(np.asarray(moved, dtype=np.int64), GRID)
    step = np.stack([dy - out // GRID, dx - out % GRID], axis=-1)
    for repeat in range(2):
        key = f"mild-v1:{seed}:{image_id}:{repeat}".encode()
        rng = np.random.default_rng(int.from_bytes(blake2b(key, digest_size=16).digest(), "big"))
        for vector in DIRECTIONS * 4:
            priority = rng.permutation(K)
            for j in range(2):
                same = (step[j, repeat] == vector).all(axis=-1)
                take = priority[same[priority]][:2]
                out[j, repeat, take] = moved[j, repeat, take]
    if audit_moves(native, out, 4)[0] != 8:
        raise ValueError("Expected exactly eight moves")
    return out


def position_penalty(counts, images):
    """One prior per method, shared across that method's maps."""
    counts = np.asarray(counts)
    if (type(images) is not int or images < 1 or counts.shape != (2, GRID**2)
            or counts.dtype.kind not in "iu" or counts.min() < 0 or counts.max() > images
            or (counts.sum(axis=1) != K * images).any()):
        raise ValueError("Invalid fit occupancy or number of images")
    smoothed = counts.astype(np.float64) + 1
    return (0.5 * np.log(smoothed / smoothed.mean(axis=1, keepdims=True))).astype(np.float32)


def correct(scores, penalty, *, sham=False):
    """Per-image, per-map z-scores. A flat map has standardized score zero."""
    x = np.asarray(scores, dtype=np.float32)
    p = np.asarray(penalty, dtype=np.float32)
    if (x.ndim != 3 or x.shape[1] not in (1, 4) or x.shape[-1] != GRID**2 or p.shape != (GRID**2,)
            or not np.isfinite(x).all() or not np.isfinite(p).all()):
        raise ValueError("Invalid score maps or prior")
    # Accumulate centering and variance in double to preserve the scale of
    # the original differences. NMS receives the usual FP32 host scores.
    centered = x.astype(np.float64) - x.mean(axis=-1, keepdims=True, dtype=np.float64)
    scale = np.sqrt(np.mean(centered**2, axis=-1, keepdims=True))
    z = np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 0)
    return z.astype(np.float32) - (p[SHUFFLE] if sham else p)
