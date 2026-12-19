"""Paired dense segmentation and latency statistics for fixed model fits.

Call once per contrast with the same row order, groups and seed for all policies.
Ten accuracy and six latency tests share the one-sided 5% family error budget.
"""

from math import comb
from numbers import Real

import numpy as np
from scipy.sparse import csr_matrix


FAMILY_SIZE = 16
TAIL = 0.05 / FAMILY_SIZE


def _integer(value, name, minimum=1):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def image_counts(prediction, target, classes):
    """Return int64 [images, 2, classes] intersections and unions.

    Inputs are integer [B,H,W] arrays or CPU tensors, already mapped to
    0..classes-1. Target 255 ignores the pixel, including its prediction.
    Streaming callers can concatenate batches. For repeated native masks,
    average counts across draws *within each image* before pairing.
    """
    classes = _integer(classes, "classes")
    if classes > 255:
        raise ValueError("class ID 255 is reserved for void")
    pred, truth = np.asarray(prediction), np.asarray(target)
    if pred.shape != truth.shape or truth.ndim != 3 or not truth.size:
        raise ValueError("prediction and target must have the same nonempty [B,H,W] shape")
    if pred.dtype.kind not in "iu" or truth.dtype.kind not in "iu":
        raise ValueError("prediction and target must contain integer class IDs")
    rows = np.zeros((len(truth), 2, classes), dtype=np.int64)
    for i, (p, t) in enumerate(zip(pred, truth, strict=True)):
        valid = t != 255
        p, t = p[valid].astype(np.int64, copy=False), t[valid].astype(np.int64, copy=False)
        if ((p < 0) | (p >= classes) | (t < 0) | (t >= classes)).any():
            raise ValueError("class ID out of range at a non-void pixel")
        rows[i, 0] = np.bincount(t[p == t], minlength=classes)
        rows[i, 1] = np.bincount(p, minlength=classes) + np.bincount(t, minlength=classes) - rows[i, 0]
    return rows


def _counts(counts):
    data = np.asarray(counts)
    if data.ndim != 3 or not data.size or data.shape[1] != 2 or data.dtype.kind not in "iuf":
        raise ValueError("expected numeric [images, 2, classes] counts")
    if not np.isfinite(data).all() or (data < 0).any() or (data[:, 0] > data[:, 1]).any():
        raise ValueError("expected finite counts with 0 <= intersection <= union")
    if not data[:, 1].any():
        raise ValueError("all images are void")
    return data


def _score(pooled):
    intersection, union = pooled[..., 0, :], pooled[..., 1, :]
    present = union > 0
    iou = np.divide(intersection, union, where=present, out=np.zeros_like(intersection))
    return iou.sum(axis=-1) / present.sum(axis=-1)


def miou(counts):
    """Pooled mIoU as a fraction. Omit zero unions, count prediction-only classes
    as zero, and reject an entirely void dataset. Individual void rows are valid.
    """
    return float(_score(_counts(counts).sum(axis=0, dtype=np.float64)))


def _group_totals(rows, groups):
    if groups is None:
        return rows
    ids = np.asarray(groups, dtype=object)
    if ids.shape != (len(rows),):
        raise ValueError("supply one scene ID per image")
    # Assign slots in manifest order, independent of the names of the scenes.
    slots = {}
    index = []
    for key in ids:
        if isinstance(key, (bool, np.bool_)) or not isinstance(key, (str, int, np.integer)) or key == "":
            raise ValueError("scene IDs must be integers or nonempty strings")
        index.append(slots.setdefault(key, len(slots)))
    pooled = np.zeros((len(slots), *rows.shape[1:]), dtype=np.float64)
    np.add.at(pooled, index, rows)
    return pooled


def _bootstrap_scores(rows, draws, seed, chunk_size):
    """Resample once per draw for every policy in [units, policies, 2, classes]."""
    # Multiply sparse class counts by image/scene multiplicities. Never gather
    # [draws, images, policies, classes] or store per-pixel resamples.
    n, policies = rows.shape[:2]
    table = csr_matrix(rows.reshape(n, -1).T)
    # Limit each index, weight and pooled-count buffer to 8 MiB or one draw.
    chunk_size = min(chunk_size, max(1, 1_048_576 // max(table.shape)))
    rng = np.random.default_rng(seed)
    scores = np.empty((draws, policies))
    filled = 0
    while filled < draws:
        size = min(chunk_size, draws - filled)
        indices = rng.integers(n, size=(size, n))
        indices += n * np.arange(size)[:, None]
        weights = np.bincount(indices.ravel(), minlength=size * n).reshape(size, n)
        totals = (table @ weights.T).T.copy().reshape(size, policies, 2, -1)
        # Keep void rows in the sampling frame. Redraw only wholly void draws.
        valid = totals[:, 0, 1].any(axis=1)
        if not valid.all():
            totals = totals[valid]
        scores[filled:filled + len(totals)] = _score(totals)
        filled += len(totals)
    return scores


def paired_miou_interactions(counts, *, groups, draws=20_000, seed=42, chunk_size=128):
    """Nominal clustered intervals for ordered sets of four paired policies.

    Supply [images, 4*sources, 2, classes] in D1 own, D1 reassigned, D2 own,
    D2 reassigned order per source. All sources share each cluster draw.
    Return one summary per source in input order, in percentage points.
    """
    draws = _integer(draws, "draws")
    seed = _integer(seed, "seed", 0)
    chunk_size = _integer(chunk_size, "chunk_size")
    data = np.asarray(counts)
    if (data.ndim != 4 or not data.size or data.shape[1] % 4 or data.shape[2] != 2
            or groups is None):
        raise ValueError("Expected grouped [images, 4*sources, 2, classes] counts")
    _counts(data.reshape(-1, 2, data.shape[-1]))
    valid = data.sum(axis=(2, 3), dtype=np.float64)
    if not np.allclose(valid, valid[:, :1], rtol=1e-12, atol=0):
        raise ValueError("Paired policies must have the same valid pixel counts")
    rows = _group_totals(data, groups)

    def effects(scores):
        delta = 100 * (scores[..., ::2] - scores[..., 1::2])
        d1, d2 = delta[..., ::2], delta[..., 1::2]
        return np.stack((d1, d2, d2 - d1), axis=-1)

    point = effects(_score(rows.sum(axis=0))).round(12)
    samples = effects(_bootstrap_scores(rows, draws, seed, chunk_size))
    low, high = np.quantile(samples, [.025, .975], axis=0).round(12)
    return [
        {key: dict(gain_pp=float(point[i, j]), ci_low_pp=float(low[i, j]), ci_high_pp=float(high[i, j]))
         for j, key in enumerate(("d1", "d2", "interaction"))}
        for i in range(len(point))
    ]


def paired_miou(candidate, reference, *, draws=20_000, seed=42, groups=None, chunk_size=128,
                tail=TAIL, margin_pp=None):
    """Paired percentile bootstrap of candidate minus reference, conditional on fits.

    Pair [B,2,C] count tables in identical image order. Supply scene IDs to
    resample whole scenes. Pool counts and omit each policy's zero-union classes
    anew on every draw. Check image identity and label mapping upstream.

    Scores are fractions. Gain and bounds are percentage points. Set tail=0
    for nominal 95% intervals only. Specify margin_pp=0.5 (external) or 0
    (internal) for a strict one-sided decision on this single comparison.
    Round reported differences to 12 decimals in pp before comparing so
    floating-point cancellation cannot turn a numerical tie into a win.
    """
    draws = _integer(draws, "draws")
    seed = _integer(seed, "seed", 0)
    chunk_size = _integer(chunk_size, "chunk_size")
    if not isinstance(tail, Real) or not 0 <= tail < 0.5:
        raise ValueError("tail must be in [0, 0.5)")
    if margin_pp is not None:
        if not tail or not isinstance(margin_pp, Real) or not 0 <= margin_pp < float("inf"):
            raise ValueError("a nonnegative finite margin requires a positive tail")
        margin_pp = float(margin_pp)
    a, b = _counts(candidate), _counts(reference)
    if a.shape != b.shape:
        raise ValueError("paired tables must have identical shapes")
    # Sum(intersection + union) = twice the number of valid pixels.
    valid_a = a.sum(axis=(1, 2), dtype=np.float64)
    valid_b = b.sum(axis=(1, 2), dtype=np.float64)
    if not np.allclose(valid_a, valid_b, rtol=1e-12, atol=0):
        raise ValueError("paired images must have the same valid pixel counts")
    rows = _group_totals(np.stack((a, b), axis=1, dtype=np.float64), groups)
    total = rows.sum(axis=0)
    cand, ref = _score(total).tolist()
    scores = _bootstrap_scores(rows, draws, seed, chunk_size)
    gains = 100 * (scores[:, 0] - scores[:, 1])
    low, high = np.quantile(gains, [0.025, 0.975]).round(12).tolist()
    bound = round(float(np.quantile(gains, tail)), 12) if tail else None
    return dict(candidate_miou=cand, reference_miou=ref, gain_pp=round(100 * (cand - ref), 12),
                ci_low_pp=low, ci_high_pp=high, adjusted_low_pp=bound, tail=float(tail),
                margin_pp=margin_pp, passed=None if margin_pp is None else bound > margin_pp,
                images=len(a), units=len(rows), unit="image" if groups is None else "scene",
                draws=draws, seed=seed, zero_union="omit",
                candidate_absent_classes=np.flatnonzero(total[0, 1] == 0).tolist(),
                reference_absent_classes=np.flatnonzero(total[1, 1] == 0).tolist())


def paired_latency(candidate, reference):
    """Compare paired positive request times [32 independent blocks, requests].

    The 25th order statistic is a conservative one-sided upper bound for the
    median block ratio. Ties count as losses. Also require a faster median
    across all requests. Independence and paired order are design requirements.
    """
    a, b = np.asarray(candidate), np.asarray(reference)
    if a.shape != b.shape or a.ndim != 2 or len(a) != 32 or not a.size:
        raise ValueError("expected matching [32, requests] latency arrays")
    for times in (a, b):
        if times.dtype.kind not in "iuf" or not np.isfinite(times).all() or (times <= 0).any():
            raise ValueError("latencies must be finite positive numbers")
    a, b = a.astype(np.float64, copy=False), b.astype(np.float64, copy=False)
    ratios = np.median(a, axis=1) / np.median(b, axis=1)
    wins = int((ratios < 1).sum())
    upper = float(np.sort(ratios)[24])
    pooled = float(np.median(a) / np.median(b))
    return dict(blocks=32, wins=wins, pooled_median_ratio=pooled,
                median_block_ratio=float(np.median(ratios)), adjusted_upper_ratio=upper,
                p_value=sum(comb(32, k) for k in range(wins, 33)) / 2**32,
                tail=TAIL, passed=pooled < 1 and upper < 1)
