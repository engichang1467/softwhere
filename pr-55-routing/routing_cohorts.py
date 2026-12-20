"""PR55 post hoc complete-arm substitutions on one authenticated seed.

The caller supplies already aligned image rows. Counts can check compatibility
of label histograms but cannot authenticate row identity. A label-aware route
is descriptive arithmetic on saved outcomes, with no predictive or causal
interpretation. No fitting, inference, optimization or file access here.
"""

from collections.abc import Mapping
from fractions import Fraction

import numpy as np


_MAX_ROWS, _MAX_PIXELS, _MAX_TARGETS = 2500, 518**2, 1369//3
_LIMIT = 1_200_000_000
_KEYS = {"I", "U", "hits", "pixels", "correct", "targets", "unit"}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _ints(x, shape, limit):
    # Bound in the original dtype. Casting uint64 first could hide overflow.
    _require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x) and x.shape == shape
             and x.dtype.kind in "iu" and 0 <= int(x.min()) <= int(x.max()) <= limit,
             "Expected bounded integer array of the specified shape")
    return np.asarray(x, dtype=np.int64)


def _compatible(i, u, p, correct, hits, targets, sizes, *, crowded):
    # Each entry was bounded by _LIMIT or less before conversion. Even
    # 2500 * 5 * 150 * _LIMIT fits signed int64. Ratios use Python ints.
    _require(np.all(p == p[:, :1]) and np.all(p[:, 0] <= sizes*_MAX_PIXELS)
             and np.all(correct <= p) and np.all(i <= u) and np.all(u <= p[:, :, None])
             and np.array_equal(i.sum(2), correct) and np.array_equal(u.sum(2)+correct, 2*p)
             and np.all(u-i <= (p-correct)[:, :, None]), "Inconsistent dense counts")
    lo, hi = i.max(1), u.min(1)
    _require(np.all(lo <= hi) and np.all(lo.sum(1) <= p[:, 0]) and np.all(hi.sum(1) >= p[:, 0]),
             "No compatible shared truth histogram")
    possible = sizes
    if crowded:
        _require(np.all((targets == 0) | (targets >= 6)), "Sparse targets in crowded totals")
        possible = np.minimum(sizes, targets//6)
    _require(np.all(targets <= sizes*_MAX_TARGETS) and np.all(hits <= targets[:, None])
             and np.all(hits <= 72*possible[:, None]), "Invalid component counts")


def _checked(batch):
    _require(isinstance(batch, Mapping) and set(batch) == _KEYS, "Unexpected batch fields")
    i, unit = batch["I"], batch["unit"]
    _require(isinstance(i, np.ndarray) and i.ndim == 3 and isinstance(unit, np.ndarray)
             and unit.ndim == 1, "Invalid routing dimensions")
    n, a, c = i.shape
    _require(1 <= n <= len(unit) <= _MAX_ROWS and 2 <= a <= 5 and 1 <= c <= 150,
             "Invalid batch size")
    unit = _ints(unit, (len(unit),), n-1)
    ids, first = np.unique(unit, return_index=True)
    _require(len(ids) == n and np.all(np.diff(first) > 0), "Units must follow first occurrence")
    sizes = np.bincount(unit, minlength=n)
    i, u = (_ints(batch[k], (n, a, c), _LIMIT) for k in ("I", "U"))
    hits, p, correct = (_ints(batch[k], (n, a), _LIMIT) for k in ("hits", "pixels", "correct"))
    targets = _ints(batch["targets"], (n,), _LIMIT)
    _compatible(i, u, p, correct, hits, targets, sizes, crowded=True)
    _require(u.max(1).sum() <= _LIMIT and np.all(u.min(1).sum(0) > 0),
             "Excess union mass or class without guaranteed support")
    return dict(I=i, U=u, hits=hits, pixels=p, correct=correct, targets=targets, unit=unit)


def cohort(arms: Mapping, names: tuple, scenes, grouped=True) -> dict:
    """Return private int64 counts in names order. Never serialize this batch.

    Images sharing a scene have one choice by default. grouped=False permits
    a separate choice per image. unit[N] maps images to consecutive units in
    first-occurrence order. I and U [n,a,c] pool all valid pixels, as do
    pixels and correct [n,a]. hits [n,a] and targets [n] include only images
    with at least six eligible components, filtered before scene pooling.
    Supplied classes must all have positive minimum pooled union.
    """
    _require(isinstance(arms, Mapping) and isinstance(names, tuple) and 2 <= len(names) <= 5
             and isinstance(grouped, (bool, np.bool_)), "Invalid arm order or grouping flag")
    _require(not isinstance(scenes, (str, bytes, Mapping, set, frozenset)), "Expected ordered scenes")
    try:
        _require(len(set(names)) == len(names) and all(k in arms for k in names),
                 "Missing or repeated arm")
        scenes = tuple(scenes)
        m = len(scenes)
        _require(1 <= m <= _MAX_ROWS, "Invalid image count")
        lookup = {}
        unit = np.array([lookup.setdefault(key, len(lookup)) for key in scenes], dtype=np.int64)
    except TypeError as exc:
        raise ValueError("Expected ordered hashable scene and arm keys") from exc
    rows = [arms[k] for k in names]
    _require(all(isinstance(r, Mapping) for r in rows), "Missing arm counts")
    sample = rows[0].get("intersection")
    _require(isinstance(sample, np.ndarray) and sample.ndim == 2 and 1 <= sample.shape[1] <= 150,
             "Invalid class count")
    c = sample.shape[1]

    def stack(key, limit, shape=(m,)):
        return np.stack([_ints(r.get(key), shape, limit) for r in rows], axis=1)

    i, u = (stack(k, _MAX_PIXELS, (m, c)) for k in ("intersection", "union"))
    p, correct = (stack(k, _MAX_PIXELS) for k in ("pixels", "correct"))
    hits, targets = stack("hits", 72), stack("targets", _MAX_TARGETS)
    _require(np.all(targets == targets[:, :1]), "Mismatched target counts")
    targets = targets[:, 0].copy()
    _compatible(i, u, p, correct, hits, targets, np.ones(m, np.int64), crowded=False)
    sparse = targets < 6
    hits[sparse] = 0
    targets[sparse] = 0
    batch = dict(I=i, U=u, hits=hits, pixels=p, correct=correct, targets=targets)
    if not grouped:
        unit = np.arange(m, dtype=np.int64)
    elif len(lookup) != m:
        for k, x in batch.items():
            pooled = np.zeros((len(lookup), *x.shape[1:]), dtype=np.int64)
            np.add.at(pooled, unit, x)
            batch[k] = pooled
    return _checked(dict(batch, unit=unit))


def measure(batch: Mapping, route) -> dict:
    """Score one whole arm per unit, indexed from zero in cohort names order.

    Return percentages miou (mean over all supplied classes of pooled I/U),
    pixel (total correct / valid), crowded (covered / components or None).
    covered and components are crowded-only counts. counts and images are
    per-arm numbers of routed units and original images, including void rows.
    Higher percentages indicate larger observed scores. Fractions stay exact
    until the final conversion to JSON numbers. No publication rounding.
    """
    b = _checked(batch)
    n, a, c = b["I"].shape
    if isinstance(route, (list, tuple)):
        _require(len(route) == n and all(isinstance(x, (int, np.integer))
                 and not isinstance(x, (bool, np.bool_)) and 0 <= int(x) < a for x in route),
                 "Expected one valid arm index per unit")
        route = np.asarray(route, dtype=np.int64)
    z = _ints(route, (n,), a-1)
    ix = np.arange(n), z
    i, u = (b[k][ix].sum(0) for k in ("I", "U"))
    correct, pixels, covered = (int(b[k][ix].sum()) for k in ("correct", "pixels", "hits"))
    components = int(b["targets"].sum())
    ratios = (Fraction(int(x), int(y)) for x, y in zip(i, u, strict=True))
    return dict(miou=float(100*sum(ratios, Fraction())/c),
                pixel=float(Fraction(100*correct, pixels)),
                crowded=float(Fraction(100*covered, components)) if components else None,
                covered=covered, components=components, counts=np.bincount(z, minlength=a).tolist(),
                images=np.bincount(z[b["unit"]], minlength=a).tolist())
