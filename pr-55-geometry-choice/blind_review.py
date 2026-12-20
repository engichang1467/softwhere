"""Independent, outcome-free check of the three post hoc location rules.

Each call covers one seed. Larger scores win, with earlier arms preferred
on exact ties. This verifies geometry and choices only, never their quality.
"""

from collections.abc import Mapping

import numpy as np
from scipy.ndimage import distance_transform_edt


_RULES = ("retain", "medoid", "spread")
_GRID = np.indices((37, 37), dtype=np.int64)


def _check_array(value, shape):
    if (not isinstance(value, np.ndarray) or np.ma.isMaskedArray(value)
            or value.dtype != np.int64 or value.shape != shape):
        raise ValueError("Expected a signed int64 array of the specified shape")


def _spread(layout):
    # EDT returns the nearest zero's indices. Use only integer differences,
    # even for diagonal distances or multiple equally near sites.
    mask = np.ones((37, 37), dtype=bool)
    mask.flat[layout] = False
    nearest = distance_transform_edt(mask, return_distances=False, return_indices=True)
    delta = _GRID - nearest
    return -int((delta * delta).sum())


def verify(sites, ref, scores, routes) -> None:
    """Check every K72 layout, score and first maximum, raising ValueError on failure.

    sites is [n,5,72] in control, exchange, replay, live_exchange, live_replay
    order. ref is [n,72]. Both mappings must contain exactly retain, medoid
    and spread, with [n,5] scores and [n] arm indices. All arrays are int64.
    """
    if not isinstance(sites, np.ndarray) or sites.ndim != 3 or not len(sites):
        raise ValueError("Expected a nonempty batch of candidate layouts")
    n = len(sites)
    _check_array(sites, (n, 5, 72))
    _check_array(ref, (n, 72))
    for field, shape in ((scores, (n, 5)), (routes, (n,))):
        if not isinstance(field, Mapping) or set(field) != set(_RULES):
            raise ValueError("Unexpected location rules")
        for rule in _RULES:
            _check_array(field[rule], shape)
    for layouts in (sites, ref):
        if layouts.min() < 0 or layouts.max() >= 1369:
            raise ValueError("Invalid grid location")

    for i, row in enumerate(sites):
        frozen = set(ref[i].tolist())
        arms = [set(layout.tolist()) for layout in row]
        if len(frozen) != 72 or any(len(arm) != 72 for arm in arms):
            raise ValueError("Repeated site within a layout")
        expected = {
            "retain": [len(arm & frozen) for arm in arms],
            "medoid": [sum(len(arm & other) for k, other in enumerate(arms) if j != k)
                       for j, arm in enumerate(arms)],
            "spread": [_spread(layout) for layout in row],
        }
        for rule, values in expected.items():
            if scores[rule][i].tolist() != values:
                raise ValueError(f"Incorrect {rule} scores")
            if routes[rule][i] != values.index(max(values)):
                raise ValueError(f"Incorrect {rule} winner")
