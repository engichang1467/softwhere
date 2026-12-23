"""Training-only K72 interventions, equivalent to dense_intervention.make_probe."""

from hashlib import blake2b

import numpy as np

from .dense_disruption import GRID, K, _BLOCK
from .dense_intervention import Probe, snapshot_for


_MAPS = 4
_QUOTA = K // _MAPS


def _complete(order, prefix=()):
    """Keep a forced prefix and greedily fill every remaining map quota."""
    sites = list(prefix)
    blocked = set()
    for site in prefix:
        if site in blocked:
            raise ValueError("D2 conflict in forced prefix")
        blocked.update(_BLOCK[site])

    # Restart the affected map's scan: sites suppressed by the displaced
    # winner can now enter. The prefix still suppresses across map boundaries.
    for owner in range(len(prefix) // _QUOTA, _MAPS):
        stop = (owner + 1) * _QUOTA
        for site in order[owner]:
            if site not in blocked:
                sites.append(site)
                blocked.update(_BLOCK[site])
                if len(sites) == stop:
                    break
        if len(sites) != stop:
            raise ValueError("Unexpected D2 exhaustion at K72")
    return tuple(sites)


def _probe(scores, key, seed, sparse_update, snapshot):
    # Every choice is nonfallback: even 71 clipped footprints cover at most
    # 71 * 9 of the 1369 sites. Hash the same string representation as make_probe.
    payload = f"{seed}:{sparse_update}:{key!r}".encode()
    step = int.from_bytes(blake2b(payload, digest_size=16).digest(), "big") % K
    owner = step // _QUOTA

    # One ranking per map serves both branches. Stable ties favor lower IDs.
    order = np.argsort(-scores, axis=1, kind="stable").tolist()
    original = _complete(order)
    picked = original[step]
    neighbors = set(_BLOCK[picked]) - {picked}
    for site in original[:step]:
        neighbors.difference_update(_BLOCK[site])
    if not neighbors:
        return Probe(snapshot, step, owner, original, skip="no eligible neighbor")

    alternative = next(site for site in order[owner] if site in neighbors)
    suffix = original[step + 1:]
    forced = original[:step] + (alternative,)
    exchange = forced + suffix
    replay = _complete(order, forced)
    # Only the new site can invalidate the fixed suffix. Preserve both paths
    # even on rejection, and never resample a more convenient neighbor.
    conflict = not set(_BLOCK[alternative]).isdisjoint(suffix)
    return Probe(snapshot, step, owner, original, exchange, replay,
                 skip="exchange: illegal" if conflict else None)


def interventions(scores, keys, seed, update) -> list[Probe]:
    """Return one unlabelled probe per ordered image, at sparse step 8 * update."""
    if (not isinstance(scores, np.ndarray) or scores.shape[1:] != (_MAPS, GRID**2)
            or scores.dtype != np.float32 or not np.isfinite(scores).all()):
        raise ValueError("Expected finite FP32 scores [batch, 4, 1369]")
    if (not isinstance(keys, (list, tuple)) or len(keys) != len(scores)
            or any(type(key) is not str or not key for key in keys)):
        raise ValueError("Expected one nonempty string ID per score row")
    if type(seed) is not int or type(update) is not int:
        raise ValueError("Expected integer seed and zero-based batch number")
    sparse_update = 8 * update
    snapshot = snapshot_for(sparse_update)
    return [_probe(row, key, seed, sparse_update, snapshot)
            for row, key in zip(scores, keys, strict=True)]
