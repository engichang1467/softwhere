"""Private alignment for PR55 post hoc shared routing of saved fit outcomes.

Only the caller authenticates the two panels. The checks here protect alignment
and count compatibility. They cannot establish predictive or causal effects.
"""

from collections.abc import Mapping

import numpy as np

from routing_cohorts import cohort


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _panel(panel, seed):
    value = getattr(panel, "seed", None)
    _require(isinstance(value, (int, np.integer)) and int(value) == seed, "Unexpected seed order")
    keys, scenes = getattr(panel, "keys", None), getattr(panel, "scenes", None)
    for seq in (keys, scenes):
        _require(isinstance(seq, (list, tuple, np.ndarray)) and not np.ma.isMaskedArray(seq)
                 and (not isinstance(seq, np.ndarray) or seq.ndim == 1)
                 and 1 <= len(seq) <= 2500 and all(isinstance(x, str) and x.strip() for x in seq),
                 "Expected nonempty image keys and scene names")
    _require(len(set(keys)) == len(keys) == len(scenes), "Repeated key or missing scene")
    labels = getattr(panel, "labels", None)
    _require(isinstance(labels, np.ndarray) and not np.ma.isMaskedArray(labels)
             and labels.shape == (len(keys), 1369) and labels.dtype == np.int16,
             "Expected signed int16 component grids")
    arms = getattr(panel, "arms", None)
    _require(isinstance(arms, Mapping), "Missing panel arms")
    return tuple(keys), tuple(scenes), np.asarray(labels), arms


def _components(labels):
    _require(int(labels.min()) >= -1 and int(labels.max()) < 1369//3, "Invalid component index")
    targets = labels.max(axis=1).astype(np.int64) + 1
    for row in labels:
        sizes = np.bincount(row[row >= 0])
        _require(np.all((sizes >= 3) & (sizes <= 25)), "Missing or malformed component")
    return targets


def _rows(arms, names, n, order=None):
    """Check row counts before indexing so an extra trailing row cannot disappear."""
    out = {}
    for name in names:
        arm = arms.get(name)
        _require(isinstance(arm, Mapping), "Missing requested fit")
        row = {}
        for key in ("intersection", "union", "correct", "pixels", "targets", "hits"):
            x = arm.get(key)
            dense = key in ("intersection", "union")
            _require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
                     and x.dtype.kind in "iu" and x.ndim == (2 if dense else 1)
                     and x.shape[0] == n and (not dense or 1 <= x.shape[1] <= 150),
                     "Invalid count column")
            # No narrowing before checking unsigned inputs. cohort also checks
            # the tighter field-specific constraints on every image.
            _require(0 <= int(x.min()) <= int(x.max()) <= 518**2, "Count out of range")
            data = np.asarray(x, dtype=np.int64)
            row[key] = data if order is None else data[order]
        out[name] = row
    return out


def aligned(first, second, names: tuple, grouped=True) -> tuple[dict, dict]:
    """Return seed 42 and seed 43 cohort batches in a common private order.

    Supply authenticated Panel objects and a tuple of two or five distinct
    fit names in the same desired column order. Match by unique image key.
    Require exact per-image scene names and component maps even in image mode.
    Only intersection, union, correct, pixels, targets and hits are aligned.

    Each batch contains int64 I, U [n,a,c], hits, pixels, correct [n,a],
    targets [n] and unit [N]. unit follows seed 42 first occurrence by scene
    (grouped=True) or image (False). Hits and targets include only images
    with >=6 eligible components. Pass the same route to both batches. Higher
    hits mean greater observed coverage. Keep both batches in memory only.
    """
    _require(isinstance(names, tuple) and len(names) in (2, 5)
             and all(isinstance(k, str) and k.strip() for k in names)
             and len(set(names)) == len(names), "Expected ordered pair or five distinct fit names")
    _require(isinstance(grouped, (bool, np.bool_)), "Invalid grouping flag")
    keys, scenes, labels, left = _panel(first, 42)
    other, groups, grids, right = _panel(second, 43)
    _require(set(keys) == set(other), "Different image populations")
    lookup = {key: i for i, key in enumerate(other)}
    order = np.array([lookup[key] for key in keys], dtype=np.int64)
    aligned_scenes = tuple(groups[i] for i in order)
    _require(aligned_scenes == scenes, "Changed scene identity")
    _require(np.array_equal(labels, grids[order]), "Changed component identity")
    targets = _components(labels)
    a = _rows(left, names, len(keys))
    b = _rows(right, names, len(keys), order)

    # Shared truth implies max(I) <= truth <= min(U) across all fits of
    # BOTH seeds at image resolution. Aggregation could hide swapped rows.
    pixels = a[names[0]]["pixels"]
    lo, hi = a[names[0]]["intersection"].copy(), a[names[0]]["union"].copy()
    for rows in (a, b):
        for r in rows.values():
            _require(np.array_equal(r["targets"], targets) and np.array_equal(r["pixels"], pixels),
                     "Changed per-image targets or valid pixels")
            _require(r["intersection"].shape == r["union"].shape == lo.shape == hi.shape,
                     "Different dense class domains")
            np.maximum(lo, r["intersection"], out=lo)
            np.minimum(hi, r["union"], out=hi)
    _require(np.all(lo <= hi) and np.all(lo.sum(1) <= pixels) and np.all(hi.sum(1) >= pixels),
             "Incompatible shared class counts")

    pair = cohort(a, names, scenes, grouped), cohort(b, names, aligned_scenes, grouped)
    _require(all(np.array_equal(pair[0][k], pair[1][k]) for k in ("unit", "targets", "pixels")),
             "Mismatched routing partition or support")
    for batch in pair:
        h = batch["hits"]
        _require(h.dtype == np.int64 and 0 <= int(h.min()) <= int(h.max()) <= 144
                 and int(h.max(1).sum()) < 10_000, "Outside shared hit-count bounds")
    return pair
