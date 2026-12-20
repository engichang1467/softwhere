"""Independent exact arithmetic for the PR55 post hoc image-density decomposition.

The count tables must already be authenticated and image-aligned by panel.load.
Each component is a 3..25-cell connected region. Before looking at predictions,
bin each image by the number of eligible components, including zero. A scene can
contribute images to multiple bins. This is the observed full-panel statistic
with unit image multiplicities. No resampling, model calls or input/output.

Subset scores are arithmetic substitutions in saved results. Their attribution
is descriptive and depends on the comparator, bins and pooled metric. It gives
no causal or deployable policy interpretation.
"""

from collections.abc import Mapping
from fractions import Fraction
from itertools import permutations

import numpy as np


_N, _C = 2019, 150
_FIELDS = ("intersection", "union")
_BITS = (1, 2, 4)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _counts(arm):
    _require(isinstance(arm, Mapping), "Expected an arm mapping")
    limits = dict(intersection=518**2, union=518**2, correct=518**2, pixels=518**2,
                  targets=1369//3, hits=72, sites=1368)
    result = {}
    for key, maximum in limits.items():
        x = arm.get(key)
        shape = (_N, _C) if key in _FIELDS else (_N, 72) if key == "sites" else (_N,)
        _require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)
                 and x.shape == shape and x.dtype.kind in "iu"
                 and int(x.min()) >= 0 and int(x.max()) <= maximum,
                 f"Invalid {key} shape, type or range")
        # Widen before all arithmetic, including differences of unsigned columns.
        if key != "sites":
            result[key] = np.asarray(x, dtype=np.int64)
    i, u = result["intersection"], result["union"]
    p, c = result["pixels"], result["correct"]
    _require(np.all(result["hits"] <= result["targets"]) and np.all(c <= p)
             and np.all(i <= u) and np.all(u <= p[:, None])
             and np.array_equal(i.sum(1), c) and np.array_equal(u.sum(1) + c, 2*p),
             "Inconsistent per-image counts")
    # Every wrong pixel contributes to a given class at most once (FP or FN).
    _require(np.all(u - i <= (p - c)[:, None]), "Impossible per-class error count")
    return result


def _paired(a, b):
    p = a["pixels"]
    _require(np.array_equal(p, b["pixels"]) and np.array_equal(a["targets"], b["targets"]),
             "Unpaired valid pixels or eligible targets")
    _require(p.any(), "No valid pixels in the full panel")
    # For a shared truth histogram T, both arms must allow I <= T <= U and
    # sum(T) == pixels. Counts alone cannot certify pixelwise label identity.
    lo = np.maximum(a["intersection"], b["intersection"])
    hi = np.minimum(a["union"], b["union"])
    _require(np.all(lo <= hi) and np.all(lo.sum(1) <= p) and np.all(hi.sum(1) >= p),
             "No compatible shared truth histogram")


def _score(i, u):
    """Exact pooled mIoU in percent. Prediction-only classes contribute zero."""
    ratios = [Fraction(int(x), int(y)) for x, y in zip(i, u, strict=True) if y]
    return 100 * sum(ratios, Fraction()) / len(ratios) if ratios else None


def _describe(totals, pixels):
    i, u = totals
    score = _score(i, u)
    _require((score is None) == (pixels == 0), "Inconsistent group support")
    return dict(miou_pct=float(score) if pixels else None,
                pixel_accuracy_pct=100 * int(i.sum()) / pixels if pixels else None,
                classes=int(np.count_nonzero(u)))


def _values(a, b, bits, grouped):
    # Independently reconstruct every hybrid from complete image rows and
    # reconcile it class by class with the sum of its three group tables.
    values = []
    for mask in range(8):
        take_a = (bits & mask) != 0
        i, u = (np.where(take_a[:, None], a[k], b[k]).sum(axis=0) for k in _FIELDS)
        parts = [grouped[g]["a" if mask & bit else "b"] for g, bit in enumerate(_BITS)]
        correct = np.where(take_a, a["correct"], b["correct"]).sum()
        _require(np.array_equal(np.stack((i, u)), sum(parts)) and i.sum() == correct
                 and u.sum() + correct == 2*a["pixels"].sum(), "Invalid mixed counts")
        score = _score(i, u)
        _require(score is not None and 0 <= score <= 100, "Invalid pooled score")
        values.append(score)
    return values


def _effects(values):
    """Average the changes along all six paths and verify subset weights exactly."""
    increments = [[] for _ in _BITS]
    gap = values[7] - values[0]
    for order in permutations(range(3)):
        mask = 0
        path = []
        for g in order:
            after = mask | _BITS[g]
            change = values[after] - values[mask]
            increments[g].append(change)
            path.append(change)
            mask = after
        _require(mask == 7 and sum(path) == gap, "Insertion path did not telescope")
    effects = []
    for bit, marginal in zip(_BITS, increments, strict=True):
        weighted = sum((2, 1, 2)[m.bit_count()] * (values[m | bit] - values[m])
                       for m in range(8) if not (m & bit))
        _require(len(marginal) == 6 and sum(marginal) == weighted, "Wrong subset weights")
        effects.append(weighted / 6)
    _require(sum(effects) == gap, "Bin contributions do not reproduce A minus B")
    return effects


def check(a: Mapping, b: Mapping) -> dict:
    """Return JSON-safe values, effects, gap and groups for one paired seed.

    values[m] is pooled full-panel mIoU (%) using candidate A for images in
    bins whose bit 1 << g is set, otherwise baseline B. Each mask uses its own
    positive-union classes. gap = values[7] - values[0] in percentage points.
    effects[g] is the mean incremental change in pp across all six orders.
    Positive means improvement for A. Only final outputs are rounded to floats.

    groups[g] gives images, pixels (valid), targets (eligible components),
    and a and b entries with miou_pct, pixel_accuracy_pct and classes (positive
    pooled unions). These subgroup scores are descriptive. Empty and all-void
    groups have zero classes, null rates and zero effect. A fully void panel
    is rejected. Groups 0, 1, 2 have 0..2, 3..5 and >=6 targets, respectively.
    """
    a, b = _counts(a), _counts(b)
    _paired(a, b)
    targets = a["targets"]
    bits = np.where(targets < 3, 1, np.where(targets < 6, 2, 4))
    groups, grouped = [], []
    for bit in _BITS:
        rows = bits == bit
        pixels = int(a["pixels"][rows].sum())
        tables = {name: np.stack([arm[k][rows].sum(0) for k in _FIELDS])
                  for name, arm in (("a", a), ("b", b))}
        grouped.append(tables)
        groups.append(dict(images=int(rows.sum()), pixels=pixels, targets=int(targets[rows].sum()),
                           a=_describe(tables["a"], pixels), b=_describe(tables["b"], pixels)))
    values = _values(a, b, bits, grouped)
    effects = _effects(values)
    return dict(values=list(map(float, values)), effects=list(map(float, effects)),
                gap=float(values[7] - values[0]), groups=groups)
