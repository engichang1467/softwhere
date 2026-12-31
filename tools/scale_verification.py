"""One registered candidate. No score optimization, model loading or pixel access."""

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom

from tools.oi_failure import repair_choices
from tools.oi_fresh_score import verification
from tools.oi_mask_audit import agrees, classify, point
from tools.scale_power import EFFICACY, GATE
from tools.synthetic_panel import SIZE
from tools.vg_blind_locate import require

RADIUS = 0.10 * math.hypot(SIZE, SIZE)
ORDERS = ("original", "first", "second")
ARMS = ("fixed", "scale")
ENDPOINTS = ("useful", "error", "coverage")
DRAWS = 50000


@dataclass(frozen=True)
class Screen:
    points: tuple
    radii: tuple
    fixed: bool
    scale: bool


def selected(proposals):
    """Both arm decisions consume the exact same boxes. No control requests needed."""
    require(len(proposals) == 2 and all(len(v) == 2 for v in proposals), "need two slots")
    results = repair_choices(proposals, [None, None], [None, None])
    return [[v[0] for v in proposals], *[pair for pair, _, _ in results["displaced"]]]


def radius(proposal):
    if proposal is None:
        return None
    a, b, c, d = proposal["box"]
    require(0 <= a < c <= SIZE and 0 <= b < d <= SIZE, "invalid clipped detection")
    return math.hypot(c - a, d - b) / 2


def screen(pair, pointer):
    require(len(pair) == len(pointer) == 2, "pair length")
    radii = tuple(radius(p) for p in pair)
    centers = tuple(point(p) for p in pair)
    for xy in (*centers, *pointer):
        if xy is not None:
            require(
                len(xy) == 2 and all(0 <= x < SIZE and math.isfinite(x) for x in xy),
                "invalid coordinate",
            )
    complete = all(x is not None for x in (*centers, *pointer))
    spaced = complete and math.dist(*centers) >= RADIUS and math.dist(*pointer) >= RADIUS

    def within(r):
        return spaced and all(
            math.dist(a, b) <= z for a, b, z in zip(centers, pointer, r, strict=True)
        )

    fixed = within((RADIUS, RADIUS))
    require(fixed == agrees(centers, pointer), "fixed screen drift")
    return Screen(centers, radii, fixed, within(radii))


def labels(item, pointer, mask, order):
    valid = classify(item.points, mask, order)[0] == "both"
    right = classify(pointer, mask, order)[0] == "both"
    if None in item.radii:
        kind = 4
    else:
        tight = any(s < RADIUS for s in item.radii)
        loose = any(s > RADIUS for s in item.radii)
        kind = int(tight) + 2 * int(loose)
    require(not (item.scale and not item.fixed) or kind in (2, 3), "gain requires larger radius")
    require(not (item.fixed and not item.scale) or kind in (1, 3), "loss requires smaller radius")
    return valid, right, item.fixed, item.scale, kind


def paired(gained, lost):
    if min(gained, lost) < 0:
        raise ValueError("invalid discordant count")
    return float(binom.sf(gained - 1, gained + lost, 0.5)) if gained + lost else 1.0


def tally(rows):
    a = np.asarray(rows)
    require(
        a.ndim == 2
        and a.shape[1] == 5
        and np.isin(a[:, :4], [0, 1]).all()
        and np.isin(a[:, 4], [0, 1, 2, 3, 4]).all(),
        "invalid rows",
    )
    a = a.astype(int)
    y, ptr, f, s = a[:, :4].astype(bool).T
    out = {"radii": np.bincount(a[:, 4], minlength=5).tolist(), "valid": int(y.sum())}
    for arm, v in zip(ARMS, (f, s), strict=True):
        score = verification(y, v, alpha=GATE)
        score["both_right_missed"] = int((y & ptr & ~v).sum())
        out[arm] = score
    diff = s.astype(int) - f.astype(int)
    useful = diff * y
    errors = diff * ~y
    g, h, b, r = [int((x == val).sum()) for x in (useful, errors) for val in (1, -1)]
    prob = paired(g, h)
    out["change"] = {
        "correct_added": g,
        "correct_lost": h,
        "errors_added": b,
        "errors_removed": r,
        "p": prob,
        "positive": g > h and prob <= EFFICACY,
    }
    for k, d in (("tp", g - h), ("fp", b - r)):
        require(out["scale"][k] == out["fixed"][k] + d, "transition error")
    return out, np.column_stack((useful, errors, diff))


def uncertainty(x, draws=DRAWS):
    # resample a photograph and all of its outcomes as one unit
    n, p = x.shape
    require(n > 0 and p > 0 and np.isin(x, (-1, 0, 1)).all(), "expected signed changes")
    rng = np.random.Generator(np.random.PCG64(115))
    sample = np.empty((draws, p))
    for start in range(0, draws, 250):
        view = sample[start : start + 250]
        ids = rng.integers(n, size=(len(view), n))
        frequency = np.bincount(
            (ids + np.arange(len(ids))[:, None] * n).ravel(), minlength=ids.size
        ).reshape(ids.shape)
        view[:] = frequency @ x * 100 / n
    q = np.quantile(sample, [0.025, 0.975, 0.05 / 8, 1 - 0.05 / 8], axis=0, method="linear")
    return [
        {
            "pp": float(v.mean() * 100),
            "nominal": t[:2].tolist(),
            "adjusted": t[2:].tolist(),
            "sparse": bool(np.count_nonzero(v) < 10),
            "constant": bool(np.ptp(v) == 0),
        }
        for v, t in zip(x.T, q.T, strict=True)
    ]


def report(inputs):
    cells = {}
    diffs = []
    names = list(inputs)
    require(set(names) == {"dino", "owl"}, "incomplete comparison")
    for name in names:
        cells[name] = {}
        for arm, rows in zip(ORDERS, inputs[name], strict=True):
            cell, dx = tally(rows)
            cells[name][arm] = cell
            diffs.append(dx)
    estimates = iter(uncertainty(np.column_stack(diffs)))
    for name in names:
        for arm in ORDERS:
            sweep = {}
            for endpoint in ENDPOINTS:
                item = next(estimates)
                if endpoint != "useful" or arm == "original":
                    item.pop("adjusted")
                sweep[endpoint] = item
            cells[name][arm]["effects"] = sweep
    primary = [cells[name][o] for name in names for o in ORDERS[1:]]
    return {
        "cells": cells,
        "efficacy": all(c["change"]["positive"] for c in primary),
        "safety": all(c["scale"]["passes"] for c in primary),
    }
