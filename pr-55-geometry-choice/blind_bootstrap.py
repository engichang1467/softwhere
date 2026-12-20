"""Post hoc PR55 location rules versus a frequency-matched neutral baseline.

One call uses one seed's five fitted arms. Image-level choices stay fixed.
For any multiset of resampled images, uniformly reshuffling its choices
gives every image the same marginal arm frequencies. Neutral scores use
ratios of these expected pooled counts, not expected scores of permutations.
Positive differences favor the location rule, in percentage points.

Intervals condition on these fitted arms and this reused panel. They do not
quantify training variation, deployment cost or independent generalization.
"""

from collections.abc import Mapping

import numpy as np


_RULES = ("retain", "medoid", "spread")
_ARMS = 5
_CHUNK = 128
# Three rules, two metrics, two training seeds.
_QUANTILES = (.025, .975, .025 / 12, 1 - .025 / 12)


def _integer(x, minimum):
    if (type(x) is not int and not (isinstance(x, np.integer) and x.dtype.kind in "iu")) or int(x) < minimum:
        raise ValueError("Expected an integer draw count or seed")
    return int(x)


def _counts(x, shape, limit):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.shape != shape
            or x.dtype.kind not in "iu" or int(x.min()) < 0 or int(x.max()) > limit):
        raise ValueError("Invalid nonnegative integer counts or indices")
    return np.asarray(x, dtype=np.int64)


def _table(batch, routes, unit):
    if not isinstance(batch, Mapping) or not isinstance(routes, Mapping) or set(routes) != set(_RULES):
        raise ValueError("Expected an image batch and exactly three location rules")
    raw = batch.get("I")
    if not isinstance(raw, np.ndarray) or raw.ndim != 3:
        raise ValueError("Expected intersections by image, arm and class")
    n, arms, c = raw.shape
    if not 1 <= n <= 2500 or arms != _ARMS or not 1 <= c <= 150:
        raise ValueError("Invalid image, arm or class count")
    if "unit" in batch and not np.array_equal(_counts(batch["unit"], (n,), n-1), np.arange(n)):
        raise ValueError("Expected one ungrouped routing row per image")
    unit = _counts(unit, (n,), n-1)
    if not np.bincount(unit).all():
        raise ValueError("Scene indices must be contiguous from zero")
    i, u = (_counts(batch.get(k), raw.shape, 518**2) for k in ("I", "U"))
    hits = _counts(batch.get("hits"), (n, arms), 72)
    targets = _counts(batch.get("targets"), (n,), 1369//3)
    if (i > u).any() or (hits > targets[:, None]).any() or ((targets > 0) & (targets < 6)).any():
        raise ValueError("Inconsistent pixel counts or crowded population")
    choices = np.column_stack([_counts(routes[k], (n,), arms-1) for k in _RULES])

    # A single matrix product pools all five arms, the three selected
    # layouts, their separate choice histograms and the common denominator.
    split = (arms + len(_RULES)) * (2*c + 1)
    table = np.empty((n, split + arms*len(_RULES) + 1), dtype=np.float64)
    counts = table[:, :split].reshape(n, arms + len(_RULES), 2*c + 1)
    counts[:, :arms, :c] = i
    counts[:, :arms, c:2*c] = u
    counts[:, :arms, -1] = hits
    for j, route in enumerate(choices.T):
        counts[:, arms+j] = counts[np.arange(n), route]
    table[:, split:-1] = (choices[:, :, None] == np.arange(arms)).reshape(n, -1)
    table[:, -1] = targets
    return table, unit, c


def _effects(totals, c):
    """Compute all paired effects on a block of pooled image multisets."""
    size = len(totals)
    split = (_ARMS + len(_RULES)) * (2*c + 1)
    targets = totals[:, -1, None]
    if (targets <= 0).any():
        raise ValueError("No crowded targets in the panel or a whole-scene draw")
    counts = totals[:, :split].reshape(size, _ARMS + len(_RULES), 2*c + 1)
    chosen = counts[:, _ARMS:]
    freq = totals[:, split:-1].reshape(size, len(_RULES), _ARMS)
    # These are expected totals multiplied by the draw's IMAGE count.
    # That factor cancels in I/U but must be removed for the hit numerator.
    neutral = freq @ counts[:, :_ARMS]
    images = freq.sum(axis=2)
    support = (chosen[:, :, c:2*c] > 0) & (neutral[:, :, c:2*c] > 0)
    present = support.sum(axis=2)
    if (present == 0).any():
        raise ValueError("No common class support in the panel or a whole-scene draw")

    def iou(x):
        return np.divide(x[:, :, :c], x[:, :, c:2*c], where=support,
                         out=np.zeros(support.shape, dtype=np.float64))

    dense = 100 * (iou(chosen) - iou(neutral)).sum(axis=2) / present
    crowded = 100 * (chosen[:, :, -1] - neutral[:, :, -1] / images) / targets
    return np.stack((dense, crowded), axis=-1), present


def bootstrap(batch, routes, unit, draws=20_000, seed=42):
    """Summarize retain, medoid and spread against their own neutral mixes.

    batch contains ungrouped image I/U, hits and targets. unit maps images
    to contiguous scene indices. Each draw samples all scenes with replacement
    and repeats each linked image with its scene multiplicity, including images
    without crowded targets. All rules and metrics share the same draws.

    delta_miou and delta_crowded are chosen minus neutral. ci_* and adj_* are
    linear percentile intervals at 95% and 1 - 0.05/12 respectively.
    support_classes counts observed common positive unions per rule.
    incomplete_support_draws counts draws with fewer than all supplied
    classes in common. Such draws retain the common classes only. Empty
    support or an empty crowded denominator invalidates the entire analysis.
    """
    draws = _integer(draws, 1)
    rng = np.random.Generator(np.random.PCG64(_integer(seed, 0)))
    table, unit, c = _table(batch, routes, unit)
    scenes = int(unit.max()) + 1
    point, support = _effects(table.sum(0, keepdims=True), c)
    samples = np.empty((draws, len(_RULES), 2), dtype=np.float64)
    incomplete = np.zeros(len(_RULES), dtype=np.int64)
    for start in range(0, draws, _CHUNK):
        size = min(_CHUNK, draws-start)
        ids = rng.integers(0, scenes, size=(size, scenes))
        ids += scenes * np.arange(size)[:, None]
        weights = np.bincount(ids.ravel(), minlength=size*scenes).reshape(size, scenes)
        image_weights = np.ascontiguousarray(weights[:, unit], dtype=np.float64)
        block, present = _effects(image_weights @ table, c)
        samples[start:start+size] = block
        incomplete += (present < c).sum(0)

    bounds = np.quantile(samples, _QUANTILES, axis=0, method="linear")
    result = {}
    for j, rule in enumerate(_RULES):
        row = dict(support_classes=int(support[0, j]), incomplete_support_draws=int(incomplete[j]))
        for k, metric in enumerate(("miou", "crowded")):
            row["delta_"+metric] = float(point[0, j, k])
            row["ci_"+metric] = bounds[:2, j, k].tolist()
            row["adj_"+metric] = bounds[2:, j, k].tolist()
        result[rule] = row
    return result
