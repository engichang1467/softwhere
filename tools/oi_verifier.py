"""Paired error accounting for the locked verifier. Pure functions, no model execution."""

import math
from dataclasses import dataclass

import numpy as np

from tools.oi_fresh_score import lower, verification
from tools.oi_mask_audit import SIZE, THRESHOLD, agrees, classify
from tools.vg_blind_locate import require

RADIUS = THRESHOLD * math.hypot(SIZE, SIZE)
PANEL = 344
DRAWS = 50_000
SEED = 114
FACTORS = ("complete", "distance", "spacing", "fixed")
PROBES = (*FACTORS, "omit_detector", "omit_pointer", "exchange")
GROUPS = ("missing", "distance", "spacing", "joint")
ORDERS = ("original", "first", "second")
TAGS = ("aligned", "reversed", "collapsed", "one_out", "two_out", "missing")


@dataclass(frozen=True)
class Geometry:
    complete: bool
    direct: bool
    crossed: bool
    detector: bool
    pointer: bool

    @property
    def screens(self):
        d, s = self.direct, self.detector and self.pointer
        return (
            self.complete,
            d,
            s,
            d and s,
            d and self.pointer,
            d and self.detector,
            (d or self.crossed) and s,
        )

    @property
    def cause(self):
        if not self.complete:
            return "missing"
        if self.direct:
            return "accept" if self.detector and self.pointer else "spacing"
        return "distance" if self.detector and self.pointer else "joint"


def geometry(a, b):
    """A missing point fails even the all-constraints-disabled completeness control."""
    require(len(a) == len(b) == 2, "pair length")
    for pt in (*a, *b):
        if pt is not None:
            require(
                len(pt) == 2 and all(0 <= t < SIZE and math.isfinite(t) for t in pt),
                "invalid coordinate",
            )
    if any(t is None for t in (*a, *b)):
        return Geometry(False, False, False, False, False)

    def near(v):
        return max(math.dist(x, y) for x, y in zip(a, v, strict=True)) <= RADIUS

    g = Geometry(True, near(b), near(b[::-1]), math.dist(*a) >= RADIUS, math.dist(*b) >= RADIUS)
    require(g.screens[3] == agrees(a, b), "verifier changed")
    return g


def state(tags):
    if "missing" in tags:
        return "missing"
    if "outside" in tags:
        return "two_out" if tags.count("outside") == 2 else "one_out"
    if tags[0] != tags[1]:
        return "collapsed"
    return "aligned" if tags[0] == "intended" else "reversed"


def witness(a, b):
    """Coarse existence only. Both outside conveys no instance identity."""
    shared = any(t == u == "alternate" for t, u in zip(a, b, strict=True))
    pattern = (
        "shared_wrong_instance"
        if shared
        else ("correct_pointer" if state(b) == "aligned" else "other_error")
    )
    return {f"detector_{state(a)}", f"pointer_{state(b)}", pattern}


def ceiling(tp, fp, fn):
    """Best possible expansion retaining every existing acceptance at frozen truth."""
    possible = [
        i
        for i in range(fn + 1)
        if lower(tp + i, tp + fp + i, 0.05 / 8) >= 0.9 and lower(tp + fp + i, PANEL, 0.05 / 8) >= 0.2
    ]
    return {"maximum": tp + fn, "min_clean": possible[0] if possible else None}


def confusion(y, v):
    k = verification(y, v, alpha=0.05 / 48)
    return {key: k[key] for key in ("tp", "fp", "tn", "fn", "precision_lb", "coverage_lb")}


def diagnose(geom, det, ptr):
    """Compute cell totals, preserving the full denominator and both instruments."""
    n = len(geom)
    require(n == len(ptr) == len(det) == PANEL, "panel size")
    y = np.array([state(a) == "aligned" for a in det])
    screens = np.array([g.screens for g in geom], dtype=bool)
    fixed = screens[:, 3]
    tables = {s: confusion(y, v) for s, v in zip(FACTORS, screens.T[:4], strict=True)}
    for j, s in enumerate(PROBES[4:], 4):
        v = screens[:, j]
        require(np.all(~fixed | v), "probe removed accepted case")
        tables[s] = {"tp": int((y & v).sum()), "fp": int((~y & v).sum())}
    fail = {k: 0 for k in GROUPS}
    apart = {k: 0 for k in ("detector", "pointer", "both")}
    bind = {k: 0 for k in ("direct", "crossed", "both", "neither")}
    flags = set()
    both_right = 0
    for g, a, b in zip(geom, det, ptr, strict=True):
        if g.screens[2]:
            name = ("neither", "direct", "crossed", "both")[int(g.direct) + 2 * int(g.crossed)]
            bind[name] += 1
        if state(a) == "aligned" and g.cause != "accept":
            fail[g.cause] += 1
            both_right += state(b) == "aligned"
            if g.complete and not g.screens[2]:
                name = (
                    "both"
                    if not g.detector and not g.pointer
                    else ("detector" if not g.detector else "pointer")
                )
                apart[name] += 1
        if state(a) != "aligned" and g.cause == "accept":
            flags.update(witness(a, b))
    actual = tables["fixed"]
    require(
        sum(fail.values()) == actual["fn"]
        and sum(apart.values()) == fail["joint"] + fail["spacing"]
        and sum(bind.values()) == tables["spacing"]["tp"] + tables["spacing"]["fp"]
        and bind["direct"] + bind["both"] == actual["tp"] + actual["fp"],
        "partition drift",
    )
    result = {
        "tables": tables,
        "rejections": fail,
        "spacing": apart,
        "correspondence": bind,
        "both_right_rejected": both_right,
        "ceiling": ceiling(actual["tp"], actual["fp"], actual["fn"]),
    }
    outcomes = np.stack((screens[:, :4] & y[:, None], screens[:, :4] & ~y[:, None]), axis=-1)
    return result, flags, outcomes.astype(np.int8)


def design(z):
    """Last axis is the four screens. Report repair effects and factorial differences."""
    a, d, s, b = np.moveaxis(z, -1, 0)
    return np.stack((a, d, s, b, (d - a + b - s) / 2, (s - a + b - d) / 2, b - d - s + a), axis=-1)


def draw_intervals(x, draws=DRAWS):
    """All contrasts share the photo indices. Stream blocks to bound scratch space."""
    n, p = x.shape
    require(n == PANEL and p == 28 and np.isfinite(x).all(), "contrast shape")
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = np.empty((draws, p))
    for first in range(0, draws, 512):
        dst = samples[first : first + 512]
        ids = rng.integers(n, size=(len(dst), n))
        flat = ids + np.arange(len(ids))[:, None] * n
        counts = np.bincount(flat.ravel(), minlength=len(ids) * n).reshape(ids.shape)
        dst[:] = counts @ x * 100 / n
    limits = np.quantile(samples, [0.025, 0.975, 0.05 / 56, 1 - 0.05 / 56], axis=0, method="linear")
    return [
        {
            "pp": float(v.mean() * 100),
            "nominal": q[:2].tolist(),
            "adjusted": q[2:].tolist(),
            "sparse": bool(np.count_nonzero(v) < 10),
            "constant": bool(np.ptp(v) == 0),
        }
        for v, q in zip(x.T, limits.T, strict=True)
    ]


def summarize(answers, orders, models, reference):
    """All detector and pointer decisions are frozen before consulting mask tags."""
    stats = {}
    allflags = set()
    cols = []
    for model in models:
        outcomes = []
        cells = {}
        for idx, choice in enumerate(ORDERS):
            pairs, ptr, geom = answers[model][idx]

            def targets(points):
                return [classify(p, m, s)[1] for p, (m, s) in zip(points, orders, strict=True)]

            cell, flags, values = diagnose(geom, targets(pairs), targets(ptr))
            base = reference[model]["verifier"][idx]
            fixed = cell["tables"]["fixed"]
            require(
                all(base[k] == fixed[k] for k in ("tp", "fp", "tn", "fn")), "original cells changed"
            )
            cell["original_bounds"] = [base["precision_lb"], base["coverage_lb"]]
            outcomes.append(values)
            allflags.update(flags)
            cells[choice] = cell
        motion = np.stack(outcomes[1:]) - outcomes[0]
        for k, delta in enumerate(motion, 1):
            cells[ORDERS[k]]["movement"] = {
                k: {
                    "gain": (delta[:, j, :] > 0).sum(0).tolist(),
                    "lost": (delta[:, j, :] < 0).sum(0).tolist(),
                }
                for j, k in enumerate(FACTORS)
            }
        for outcome in range(2):
            cols.append(design(motion.mean(0)[:, :, outcome]))
        stats[model] = cells
    all_intervals = iter(draw_intervals(np.column_stack(cols)))
    effects = {
        m: {
            s: {k: next(all_intervals) for k in (*FACTORS, "D", "S", "interaction")}
            for s in ("useful", "false")
        }
        for m in models
    }
    majority = [
        k
        for k in GROUPS
        if all(
            2 * stats[m][o]["rejections"][k] > stats[m][o]["tables"]["fixed"]["fn"]
            for m in models
            for o in ORDERS[1:]
        )
    ]
    flags = {
        w: w in allflags
        for w in [
            "shared_wrong_instance",
            "correct_pointer",
            "other_error",
            *[side + "_" + t for side in ("pointer", "detector") for t in TAGS],
        ]
    }
    return {
        "n": PANEL,
        "draws": DRAWS,
        "seed": SEED,
        "cells": stats,
        "effects": effects,
        "patterns": flags,
        "majority": majority,
        "training": False,
        "release": False,
    }
