"""Second, scalar computation for the locked study. Only prints check counts."""

import json
from pathlib import Path
import argparse
from tools.vg_machine_pilot import inputs, readback, read

from math import isfinite


def score(pred, ref, size):
    W, H = map(float, size)
    if not (isfinite(W) and isfinite(H) and W > 0 and H > 0):
        raise ValueError("Invalid image dimensions")
    if len(pred) != 2 or len(ref) != 2:
        raise ValueError("Expected two predictions and two references")

    def rect(box, clip=False):
        x, y, r, s = map(float, box)
        if not all(map(isfinite, (x, y, r, s))) or x > r or y > s:
            raise ValueError("Malformed rectangle")
        if clip:
            return tuple(max(0.0, min(v, limit)) for v, limit in zip((x, y, r, s), (W, H, W, H)))
        if not (0 <= x < r <= W and 0 <= y < s <= H):
            raise ValueError("Invalid reference")
        return x, y, r, s

    def intersection(a, b):
        w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h

    def measure(p, t):
        pw, ph = p[2] - p[0], p[3] - p[1]
        tw, th = t[2] - t[0], t[3] - t[1]
        area = pw * ph + tw * th
        overlap = intersection(p, t)
        maximum = min(pw, tw) * min(ph, th)
        iou = overlap / (area - overlap)
        extent = maximum / (area - maximum)
        cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
        center = int(pw > 0 and ph > 0 and t[0] <= cx < t[2] and t[1] <= cy < t[3])
        if extent + 1e-12 < iou:
            raise ArithmeticError("Translation bound violated")
        return iou, center, extent

    targets = [rect(t) for t in ref]
    if intersection(*targets) > 0:
        raise ValueError("Overlapping references")

    own, foil = [0.0, 0.0], [0.0, 0.0]
    g = [0, 0]
    status = []
    located = hits = incompatible = attainable = foil_ties = 0

    for i, raw in enumerate(pred):
        if raw is None:
            status.append(-1)
            continue
        located += 1
        p = rect(raw, clip=True)
        a, c, e = measure(p, targets[i])
        b, f, _ = measure(p, targets[1 - i])
        own[i], foil[i] = a, b

        hit = int(a >= 0.5 and a > b)
        wrong = int(b >= 0.5 and b > a)
        g[i] = (c - f) - (hit - wrong)
        status.append(hit)
        hits += hit

        if not hit:
            incompatible += int(e < 0.5)
            attainable += int(e >= 0.5)
            foil_ties += int(a == b and a >= 0.5)

    complete = located == 2
    margin = sum(own) - sum(foil) if complete else 0.0
    d = int(margin > 1e-12) - int(margin < -1e-12)

    assert hits + incompatible + attainable == located

    return dict(
        D=d,
        status=status,
        G=sum(g) / 2,
        G_terms=tuple(g),
        half_margin=margin / 2,
        complete=complete,
        located=located,
        hits=hits,
        extent_incompatible=incompatible,
        translation_attainable=attainable,
        threshold_foil_ties=foil_ties,
    )


import numpy as np


def verify_intervals(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (400, 4) or not np.isfinite(x).all():
        raise ValueError("invalid block matrix")

    ticks = np.rint(4 * x).astype(np.int64)
    if not np.array_equal(4 * x, ticks):
        raise ValueError("off-lattice contrasts")

    rng = np.random.Generator(np.random.PCG64(109))
    totals = np.empty((50_000, 4), dtype=np.int64)

    for b in range(50_000):
        ids = rng.integers(0, 400, size=400, dtype=np.int64)
        freq = np.bincount(ids, minlength=400)
        totals[b] = (freq[:, None] * ticks).sum(axis=0)

    scale = 100 / (4 * 400)
    bounds = np.percentile(totals, [2.5, 97.5, 0.625, 99.375], axis=0, method="linear") * scale

    return {
        "estimate_pp": ticks.sum(axis=0) * scale,
        "nominal_pp": bounds[:2],
        "adjusted_pp": bounds[2:],
        "degenerate": np.ptp(totals, axis=0) == 0,
    }


def main(root, out):
    answers, seals = readback(root)
    if read(root / "blind" / "lock.json") != seals:
        raise ValueError("invalid lock")
    rows, _ = inputs(root)
    aggregate = json.loads(out.read_bytes())
    contrasts = []
    statuses = []
    for name in ("dino", "owl"):
        tests = []
        for ph in rows:
            boxes = [answers[name][x["ticket"]].get("box") for x in ph["targets"]]
            tests.append(score(boxes, [x["box"] for x in ph["targets"]], (ph["width"], ph["height"])))

        def total(field):
            return sum(t[field] for t in tests)

        denom = total("located") - total("hits")
        for field, metric in [
            ("extent_incompatible", "incompatible"),
            ("translation_attainable", "translatable"),
        ]:
            n = total(field) - (total("threshold_foil_ties") if metric == "translatable" else 0)
            view = aggregate["secondary"][name][metric]
            if view is not None:
                assert abs(view - 100 * n / denom) < 0.05000001
        for key in ("D", "G"):
            contrasts.append(np.array([t[key] for t in tests]).reshape((400, 2)).mean(axis=1))
        statuses.append(np.array([t["status"] for t in tests]).reshape((400, 4)))
    checks = verify_intervals(np.stack(contrasts, axis=-1))
    for k, label in enumerate(["dino_D", "dino_G", "owl_D", "owl_G"]):
        expect = np.r_[
            checks["estimate_pp"][k], checks["nominal_pp"][:, k], checks["adjusted_pp"][:, k]
        ]
        got = aggregate["primary"][label]
        assert np.max(abs(expect - np.array(got[:5]))) < 0.05000001
        assert checks["degenerate"][k] == got[-1]
    values = np.stack(statuses, axis=1)
    bad_identities = np.array([not r["unique_source"] for r in rows]).reshape((400, 2)).any(axis=1)
    x, bad = np.asarray(values), np.asarray(bad_identities, dtype=bool)
    assert x.shape == (400, 2, 4) and bad.shape == (400,)
    assert np.isin(x, [-1, 0, 1]).all()
    assert (x >= 0).sum(axis=(0, 2)).tolist() == [1592, 1588]
    full = np.where(bad | (x == 0).any((1, 2)), 0, np.where((x == 1).all((1, 2)), 1, -1))
    assert [(full == k).sum() for k in (1, 0, -1)] == [3, 397, 0]
    for order in ((0, 1), (1, 0)):
        y = x[:, order, :].reshape(400, 8)
        prior = np.cumsum(y == 0, axis=1) - (y == 0)
        used = (~bad[:, None]) & (prior == 0) & (y >= 0)
        count = used.sum(axis=1)
        replay = np.where(bad | (used & (y == 0)).any(1), 0, np.where(count == 8, 1, -1))
        assert np.array_equal(replay, full)
        assert count.sum() == aggregate["evaluations"][1 + order[0]]
    print(
        "Independent per-photo calculations, four estimates, 16 interval ends, geometry, and both cost orders verified."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    a = parser.parse_args()
    assert __debug__
    main(a.root, a.report)
