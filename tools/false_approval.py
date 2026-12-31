"""Frozen box screens and outcome-blind matching at the same number of approvals."""

import math
from dataclasses import dataclass

import numpy as np

from tools.oi_mask_audit import classify
from tools.scale_verification import RADIUS, screen
from tools.vg_blind_locate import require

DRAWS = 50000
SEED = 116
PROBES = ("cap", "inside", "long_box")
FLAGS = ("competes", "outside", "elongated", "overreach", "other_mask", "pointer_correct")
TYPES = ("reversal", "collapse", "one_out", "two_out")
CAUSES = ("shared", "good_pointer", "residual")


@dataclass(frozen=True)
class Decision:
    points: tuple
    fixed: bool
    scale: bool
    eligible: bool
    distance: float
    cap: bool
    inside: bool
    long_box: bool
    competes: bool
    outside: bool
    elongated: bool
    overreach: bool


def decide(boxes, peaks):
    """No masks here. The two distance rules and all vetoes share predicted coordinates."""
    s = screen(boxes, peaks)
    a = s.points
    if None in s.radii or any(x is None for x in peaks):
        return Decision(a, False, False, False, 0.0, False, False, False, False, False, False, False)
    spacing = min(math.dist(*a), math.dist(*peaks))
    dist = [math.dist(x, y) for x, y in zip(a, peaks, strict=True)]
    contained = []
    long = []
    competes = []
    for i, (p, q) in enumerate(zip(boxes, peaks, strict=True)):
        x, y, r, b = p["box"]
        contained.append(x <= q[0] <= r and y <= q[1] <= b)
        long.append(max(r - x, b - y) >= 2 * min(r - x, b - y))
        competes.append(min(math.dist(q, a[1 - i]), math.dist(a[i], peaks[1 - i])) <= dist[i])
    relaxed = [i for i, d in enumerate(dist) if d > RADIUS]
    elongated = any(long[i] for i in relaxed)
    return Decision(
        a,
        s.fixed,
        s.scale,
        spacing >= RADIUS,
        max(dist),
        s.scale and max(dist) <= spacing / 2,
        s.scale and all(contained),
        s.scale and not elongated,
        any(competes),
        any(not contained[i] for i in relaxed),
        elongated,
        any(dist[i] > spacing / 2 for i in relaxed),
    )


def matched(scores, eligible, k):
    """Expected approvals under uniform breaking of a tied boundary."""
    s = np.asarray(scores, float)
    e = np.asarray(eligible, bool)
    require(
        e.shape == s.shape
        and e.ndim == 1
        and np.isfinite(s[e]).all()
        and isinstance(k, (int, np.integer))
        and 0 <= k <= e.sum(),
        "invalid matching problem",
    )
    if not k:
        return np.zeros(len(s))
    if k == e.sum():
        return e.astype(float)
    cutoff = np.partition(s[e], k - 1)[k - 1]
    lower = e & (s < cutoff)
    boundary = e & (s == cutoff)
    return lower.astype(float) + boundary * ((k - int(lower.sum())) / int(boundary.sum()))


def flags(decision, peaks, mask, order):
    """Attributes for new admissions. Never distinguish unannotated background from other objects."""
    y = tuple(classify(decision.points, mask, order)[1])
    p = tuple(classify(peaks, mask, order)[1])
    require(
        len(y) == len(p) == 2 and set(y + p) <= {"missing", "intended", "alternate", "outside"},
        "tag drift",
    )
    good = all(x == "intended" for x in y)
    attributes = {}
    if decision.scale and not decision.fixed:
        require("missing" not in y + p, "incomplete new approval")
        attributes = {key: getattr(decision, key) for key in FLAGS[:4]}
        attributes.update(other_mask="alternate" in y, pointer_correct=p == ("intended",) * 2)
        if not good:
            kind = (
                ("one_out" if y.count("outside") == 1 else "two_out")
                if "outside" in y
                else ("reversal" if y == ("alternate",) * 2 else "collapse")
            )
            shared = any(x == z == "alternate" for x, z in zip(y, p, strict=True))
            cause = "shared" if shared else "good_pointer" if p == ("intended",) * 2 else "residual"
            attributes[kind] = True
            attributes[cause] = True
    return good, attributes


class MatchDraws:
    """Presort exact ties once. Each resample gets its own rank and mass at the boundary."""

    def __init__(self, scores, eligible, scaled, truth):
        scores = np.asarray(scores, float)
        e = np.asarray(eligible, bool)
        self.scaled = np.asarray(scaled, bool)
        self.y = np.asarray(truth, bool)
        require(
            e.shape == scores.shape == self.scaled.shape == self.y.shape
            and not np.any(self.scaled & ~e)
            and np.isfinite(scores[e]).all(),
            "inconsistent inputs",
        )
        ids = np.flatnonzero(e)
        self.index = ids[np.argsort(scores[ids], kind="stable")]
        self.begins = np.flatnonzero(np.r_[True, np.diff(scores[self.index]) != 0])

    def __call__(self, counts):
        n, m = counts.shape
        require(
            m == len(self.y)
            and np.issubdtype(counts.dtype, np.integer)
            and counts.min() >= 0
            and np.all(counts.sum(axis=1) == m),
            "bad bootstrap counts",
        )
        if not self.index.size:
            return np.zeros(n)
        selected = counts[:, self.scaled].sum(axis=1)
        a = counts[:, self.index]
        mass = np.add.reduceat(a, self.begins, axis=1)
        good = np.add.reduceat(a * self.y[self.index], self.begins, axis=1)
        ends = np.cumsum(mass, axis=1)
        # Every strictly smaller distance gets full weight. Groups with zero draws contribute nothing.
        take = np.minimum(mass, np.maximum(0, selected[:, None] - ends + mass))
        require(np.array_equal(take.sum(1), selected), "coverage mismatch")
        ref = np.divide(take * good, mass, out=np.zeros_like(mass, float), where=mass > 0).sum(1)
        return 100 * (counts[:, self.scaled & self.y].sum(1) - ref) / m


def intervals(jobs, n, draws=DRAWS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    stats = np.empty((draws, len(jobs)))
    for i in range(0, draws, 250):
        dst = stats[i : i + 250]
        indices = rng.integers(n, size=(len(dst), n))
        w = np.bincount((indices + n * np.arange(len(dst))[:, None]).ravel(), minlength=indices.size)
        for q, job in enumerate(jobs):
            dst[:, q] = job(w.reshape(indices.shape))
    bounds = np.quantile(stats, [0.025, 0.975, 0.00625, 0.99375], axis=0, method="linear")
    return [
        {"nominal": b[:2].tolist(), "adjusted": b[2:].tolist(), "constant": bool(np.ptp(d) < 1.0e-10)}
        for b, d in zip(bounds.T, stats.T, strict=True)
    ]
