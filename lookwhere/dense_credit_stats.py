"""Paired whole-scene inference for one K72 replay versus exchange fit."""

import numpy as np

from .dense_stats import _integer, _score


_IMAGES, _SCENES, _CLASSES = 2019, 2010, 150
_METRICS = ("miou", "pixel_accuracy", "crowded_recall", "small_recall")
_CHUNK = 128


def _validate(arm):
    """Check the redundant counts before pooling can hide a row mismatch."""
    for key in ("intersection", "union", "correct", "pixels", "hits", "targets"):
        x = arm.get(key) if isinstance(arm, dict) else None
        shape = (_IMAGES, _CLASSES) if key in ("intersection", "union") else (_IMAGES,)
        limit = {"hits": 72, "targets": 37**2 // 3}.get(key, 518**2)
        if (not isinstance(x, np.ndarray) or x.shape != shape or x.dtype.kind not in "iu"
                or x.min() < 0 or x.max() > limit):
            raise ValueError(f"Invalid {key} counts, expected nonnegative integers of shape {shape}")
    intersection, union = arm["intersection"], arm["union"]
    pixels = arm["pixels"].astype(np.int64)
    correct = intersection.sum(axis=1, dtype=np.int64)
    if ((intersection > union).any() or (union > pixels[:, None]).any()
            or not np.array_equal(correct, arm["correct"])
            or not np.array_equal(correct + union.sum(axis=1, dtype=np.int64), 2 * pixels)):
        raise ValueError("Inconsistent per-image intersections, unions or valid pixel counts")
    if (arm["hits"] > arm["targets"]).any():
        raise ValueError("More covered components than targets")


def _group(a, b, scene_ids):
    ids = np.asarray(scene_ids, dtype=object)
    if ids.shape != (_IMAGES,) or any(not isinstance(s, str) or not s.strip() for s in ids):
        raise ValueError("Expected one nonempty string scene ID per calibration image")
    # np.unique orders the strings lexicographically, independent of input order.
    unique, scene = np.unique(ids, return_inverse=True)
    if len(unique) != _SCENES:
        raise ValueError("Expected 2,010 distinct calibration scenes")
    _validate(a)
    _validate(b)
    for key in ("pixels", "targets"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Unpaired per-image {key}")

    # Axes are scene, arm, numerator/denominator, then classes and three ratios.
    table = np.zeros((_SCENES, 2, 2, _CLASSES + 3), dtype=np.float64)
    targets = a["targets"]
    # Threshold each image before joining linked images, as in PR #53.
    crowded, small = targets >= 6, targets >= 3
    for j, arm in enumerate((a, b)):
        hits = arm["hits"]
        np.add.at(table[:, j, 0], scene, np.column_stack((
            arm["intersection"], arm["correct"], hits * crowded, hits * small)))
        np.add.at(table[:, j, 1], scene, np.column_stack((
            arm["union"], arm["pixels"], targets * crowded, targets * small)))
    return table


def _percent(totals):
    denominator = totals[..., 1, _CLASSES:]
    if (denominator <= 0).any():
        raise ValueError("Empty pooled pixel or component denominator")
    miou = 100 * _score(totals[..., :_CLASSES])
    ratios = 100 * totals[..., 0, _CLASSES:] / denominator
    return np.concatenate((miou[..., None], ratios), axis=-1)


def paired(a, b, scene_ids, *, draws=20_000, seed=42):
    """Return arm percentages and paired a-minus-b percentage-point intervals.

    Supply image-aligned counts for one training seed per call. Use the same
    bootstrap seed for both fits. Pool 3–25-cell components on images with
    at least three targets for small recall and at least six for crowded
    recall. Both keep every scene in the sampling frame. The 97.5% bounds
    adjust for the two seeds. Only replay versus exchange mIoU is primary.
    """
    draws = _integer(draws, "draws")
    rng = np.random.Generator(np.random.PCG64(_integer(seed, "seed", minimum=0)))
    table = _group(a, b, scene_ids)
    first, second = _percent(table.sum(axis=0))
    flat = table.reshape(_SCENES, -1)
    deltas = np.empty((draws, len(_METRICS)))
    for start in range(0, draws, _CHUNK):
        size = min(_CHUNK, draws - start)
        # One multiplicity matrix for both arms and all metrics. Stream
        # float64 BLAS products without materializing draw-by-image tensors.
        sample = rng.integers(_SCENES, size=(size, _SCENES))
        sample += _SCENES * np.arange(size)[:, None]
        counts = np.bincount(sample.ravel(), minlength=size * _SCENES)
        weights = counts.reshape(size, _SCENES).astype(np.float64)
        totals = (weights @ flat).reshape(size, *table.shape[1:])
        pct = _percent(totals)
        deltas[start:start + size] = pct[:, 0] - pct[:, 1]

    bounds = np.quantile(deltas, [.025, .975, .0125, .9875], axis=0)
    result = {}
    for j, name in enumerate(_METRICS):
        low, high, adj_low, adj_high = bounds[:, j].tolist()
        result[name] = dict(a=float(first[j]), b=float(second[j]), delta=float(first[j] - second[j]),
                            low=low, high=high, adj_low=adj_low, adj_high=adj_high)
    return result
