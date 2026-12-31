"""Offline PR 109 diagnostics. Arrays keep both photographs and expressions together.

The scoring unit for resampling is always the original reciprocal donor block.
All geometry uses clipped, continuous XYXY rectangles in native photo coordinates.
"""

from dataclasses import dataclass

import numpy as np

from tools.vg_retired_draw import require

NAMES = ("dino", "owl")
REPS = 50_000
SEED = 109


def widths(box):
    return box[..., 2:] - box[..., :2]


def area(box):
    return widths(box).prod(axis=-1)


def inside(point, box):
    return ((box[..., :2] <= point) & (point < box[..., 2:])).all(axis=-1)


def iou(pred, ref, *, aligned=False):
    # Largest attainable intersection when only the position can change.
    if aligned:
        wh = np.minimum(widths(pred), widths(ref))
    else:
        wh = np.maximum(
            0.0, np.minimum(pred[..., 2:], ref[..., 2:]) - np.maximum(pred[..., :2], ref[..., :2])
        )
    intersection = wh.prod(axis=-1)
    return intersection / (area(pred) + area(ref) - intersection)


@dataclass(frozen=True)
class Scores:
    available: np.ndarray
    own: np.ndarray
    other: np.ndarray
    center: np.ndarray
    foil_center: np.ndarray
    hit: np.ndarray
    foil_hit: np.ndarray
    ceiling: np.ndarray
    area_ratio: np.ndarray

    @property
    def complete(self):
        return self.available.all(axis=-1)

    @property
    def margin(self):
        return np.where(self.complete, (self.own.sum(-1) - self.other.sum(-1)) / 2, 0.0)

    @property
    def assignment(self):
        return np.where(abs(2 * self.margin) <= 1e-12, 0.0, np.sign(self.margin))

    @property
    def gap(self):
        return self.center.astype(int) - self.foil_center - self.hit + self.foil_hit


def score(pred, ref, sizes, available):
    """Inputs have axes [block, photo, request, xyxy], sizes omit the request axis."""
    pred, ref, sizes = (np.asarray(z, float) for z in (pred, ref, sizes))
    available = np.asarray(available)
    shape = (len(pred), 2, 2)
    require(
        pred.shape == ref.shape == (*shape, 4)
        and sizes.shape == (*shape[:2], 2)
        and available.shape == shape
        and available.dtype == bool,
        "unexpected unit axes",
    )
    require(all(np.isfinite(z).all() for z in (pred, ref, sizes)), "nonfinite input")
    cap = np.tile(sizes, 2)[..., None, :]
    require(
        (sizes > 0).all()
        and (ref >= 0).all()
        and (ref <= cap).all()
        and (widths(ref) > 0).all()
        and (widths(pred) >= 0).all(),
        "invalid rectangle",
    )
    foil = ref[..., ::-1, :]
    require(not iou(ref, foil).any(), "overlapping targets")
    pred = np.where(available[..., None], np.clip(pred, 0, cap), 0.0)
    own, other = iou(pred, ref), iou(pred, foil)
    center = (pred[..., :2] + pred[..., 2:]) / 2
    valid = available & (area(pred) > 0)
    ceiling = iou(pred, ref, aligned=True)
    require((ceiling + 1e-12 >= own).all(), "incorrect translation bound")
    return Scores(
        available,
        own,
        other,
        valid & inside(center, ref),
        valid & inside(center, foil),
        (own >= 0.5) & (own > other),
        (other >= 0.5) & (other > own),
        ceiling,
        area(pred) / area(ref),
    )


def contrast_checks(pred, ref, sizes, observed, values):
    swapped = score(pred, ref[..., ::-1, :], sizes, observed)
    for key in ("assignment", "gap", "margin"):
        require(np.array_equal(getattr(values, key), -getattr(swapped, key)), "reversal failure")
    for slot in range(2):
        same = np.repeat(pred[..., slot : slot + 1, :], 2, axis=2)
        blind = score(same, ref, sizes, np.ones_like(observed))
        require(not blind.assignment.any() and not blind.gap.sum(-1).any(), "duplicate failure")
    image_center = inside(sizes[..., None, :] / 2, ref).astype(int)
    balance = (image_center - image_center[..., ::-1]).sum(-1)
    require(not balance[values.complete].any(), "center baseline imbalance")


def intervals(blocks, draws=REPS):
    """One common row index array for the complete four-endpoint family."""
    blocks = np.asarray(blocks, float)
    require(
        blocks.ndim == 2 and blocks.shape[1] == 4 and len(blocks) > 0 and np.isfinite(blocks).all(),
        "expected finite block by four matrix",
    )
    rng = np.random.Generator(np.random.PCG64(SEED))
    means = np.empty((draws, 4))
    for first in range(0, draws, 500):
        subset = means[first : first + 500]
        idx = rng.integers(len(blocks), size=(len(subset), len(blocks)))
        subset[:] = blocks[idx].mean(axis=1)
    critical = [0.025, 0.975, 0.05 / 8, 1 - 0.05 / 8]
    return np.quantile(means, critical, axis=0, method="linear").T


def endpoints(scores):
    records = []
    for name in NAMES:
        s = scores[name]
        records.extend([(s.assignment, s.complete, 1), (s.gap, s.available, 2)])
    estimates = np.column_stack([v.reshape(len(v), -1).mean(-1) for v, _, _ in records])
    limits = intervals(estimates)
    result = {}
    keys = ("dino_D", "dino_G", "owl_D", "owl_G")
    for key, (v, seen, span), q in zip(keys, records, limits, strict=True):
        require(seen.any() and not v[~seen].any(), "missingness failure")
        width = span * (1 - seen.mean())
        x = v.mean()
        result[key] = [round(float(t) * 100, 1) for t in (x, *q, v[seen].mean(), x - width, x + width)]
        result[key].append(bool(np.ptp(v.reshape(len(v), -1).mean(-1)) == 0))
    return result


def decision_costs(hit, available, excluded):
    """Simulate two fixed orders. Missing predictions never count as failures."""
    hit, available, excluded = map(np.asarray, (hit, available, excluded))
    require(
        hit.shape == available.shape == (len(excluded), 2, 4)
        and excluded.ndim == 1
        and all(x.dtype == bool for x in (hit, available, excluded))
        and not (hit & ~available).any(),
        "invalid decision stream",
    )
    # -1 decisive failure, 0 unresolved, +1 pass.
    final = np.where(
        excluded | ((~hit) & available).any(axis=(1, 2)), -1, np.where(hit.all(axis=(1, 2)), 1, 0)
    )
    counts = [int(available.sum())]
    for order in ((0, 1), (1, 0)):
        work = 0
        for i, stop in enumerate(excluded):
            outcome = -1 if stop else 1
            if not stop:
                for model in order:
                    for j in range(4):
                        if not available[i, model, j]:
                            outcome = 0
                            continue
                        work += 1
                        if not hit[i, model, j]:
                            outcome = -1
                            break
                    if outcome == -1:
                        break
            require(outcome == final[i], "decision changed")
        counts.append(work)
    return final, counts
