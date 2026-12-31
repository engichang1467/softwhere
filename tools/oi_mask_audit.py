"""Paired validation of frozen proposals and an independent CLIPSeg agreement rule.

Private records stay in the trial directory. Every published outcome is aggregated
over the complete panel or a predeclared, rounded stratum of at least 30 photos.
"""

import argparse
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import beta, binom, binomtest

from tools.natural_power import planning
from tools.oi_blind import collect, enrollment
from tools.oi_natural_panel import axis_and_order, language, tasks, trial_task
from tools.synthetic_evaluate import point
from tools.synthetic_panel import SIZE, hash_value, read
from tools.vg_blind_locate import digest, require
from tools.vg_retired_draw import write

MODELS = ("dino", "owl")
N = 450
THRESHOLD = 0.10
DRAWS = 50000
ARMS = ("color", "noun", "blind", "sorted", "duplicate", "fixed", "axis", "size", "spatial")
GROUPS = ("small", "medium", "large", "other_labels", "pair_label_only")


def classify(points, mask, order):
    require(
        len(points) == 2 and sorted(order) == [0, 1] and mask.shape == (SIZE, SIZE), "invalid pair"
    )
    tags = []
    for p, t in zip(points, order, strict=True):
        if p is None:
            tags.append("missing")
            continue
        require(len(p) == 2 and all(0 <= x < SIZE for x in p), "invalid point")
        v = int(mask[math.floor(p[1]), math.floor(p[0])])
        require(v in (0, 1, 2), "invalid label")
        tags.append("intended" if v == 1 + t else "alternate" if v else "outside")
    if tags == ["intended"] * 2:
        group = "both"
    elif tags == ["alternate"] * 2:
        group = "reversed"
    elif sorted(tags) == ["alternate", "intended"]:
        group = "collapsed"
    else:
        group = "residual"
    return group, tuple(tags)


def strip(points):
    return sorted(points, key=lambda p: (math.inf, math.inf) if p is None else tuple(p))


def agrees(a, b):
    """The screen sees only two pairs of points, never a mask or truth label."""
    require(len(a) == len(b) == 2, "bad point count")
    if any(t is None for t in (*a, *b)):
        return False
    radius = THRESHOLD * math.hypot(SIZE, SIZE)
    return (
        math.dist(*a) >= radius
        and math.dist(*b) >= radius
        and all(math.dist(x, y) <= radius for x, y in zip(a, b, strict=True))
    )


def summary(outcomes):
    n = len(outcomes)
    pairs = Counter(k for k, _ in outcomes)
    slots = Counter(v for _, s in outcomes for v in s)
    require(sum(pairs.values()) == n and sum(slots.values()) == 2 * n, "miscount")
    conf = binomtest(pairs["both"], n).proportion_ci(0.95, method="exact") if n else [None, None]
    return {
        "n": n,
        "ci": [None if x is None else float(x) for x in conf],
        **{k: int(pairs[k]) for k in ("both", "reversed", "collapsed", "residual")},
        **{k: int(slots[k]) for k in ("intended", "alternate", "outside", "missing")},
    }


def signed_test(full, control):
    require(len(full) == len(control) > 0, "unpaired inputs")
    delta = np.asarray(full, int) - np.asarray(control, int)
    w = int((delta == 1).sum())
    l = int((delta == -1).sum())
    p = float(binom.sf(w - 1, w + l, 0.5)) if w else 1.0
    return {
        "wins": w,
        "losses": l,
        "ties": len(delta) - w - l,
        "effect_pp": 100 * (w - l) / len(delta),
        "p": p,
        "pass": p <= 0.025 and w > l,
    }


def paired_intervals(signed, draws=DRAWS):
    data = np.asarray(signed)
    require(data.shape == (N, 2) and np.isin(data, (-1, 0, 1)).all(), "photo x detector required")
    generator = np.random.Generator(np.random.PCG64(111))
    sample = np.empty((draws, 2))
    for k in range(0, draws, 500):
        chunk = sample[k : k + 500]
        ids = generator.integers(N, size=(len(chunk), N))
        chunk[:] = data[ids].mean(axis=1) * 100
    return np.quantile(sample, [0.025, 0.975, 0.0125, 0.9875], axis=0, method="linear").T.tolist()


def bound(k, n):
    return 0.0 if k == 0 else float(beta.ppf(0.05 / 4, k, n - k + 1))


def screen(truth, accepted):
    require(len(truth) == len(accepted) > 0, "incomplete panel")
    c = Counter(zip(truth, accepted, strict=True))
    tp, fp, fn, tn = (int(c[k]) for k in [(True, True), (False, True), (True, False), (False, False)])
    n = len(truth)
    precision = bound(tp, tp + fp)
    coverage = bound(tp + fp, n)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "coverage": (tp + fp) / n,
        "yield": tp / n,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision_lower": precision,
        "coverage_lower": coverage,
        "pass": precision >= 0.90 and coverage >= 0.20,
    }


def stratum(index, results):
    n = len(index)
    if n < 30:
        return None
    # One partition at a time. Omit small intersections and release rounded rates.
    return {
        "n": n,
        "rates": [
            5 * round(20 * sum(results[key][j] for j in index) / n)
            for key in ("color", "sorted", "blind", "accepted")
        ],
    }


def proposals_for(row, i, receipts, name):
    def box(group, j=0, rank=0):
        return point(receipts[trial_task(name, i, group, j)][rank])

    def pair(group):
        return [box(group, j) for j in range(2)]

    full = pair("color")
    axis, side = axis_and_order(row)
    spatial = []
    for k in row["order"]:
        p = [SIZE * 0.5] * 2
        p[axis] = SIZE * (0.75 if side != k else 0.25)
        spatial.append(p)
    out = {
        "color": full,
        "sorted": strip(full),
        "noun": [box("noun")] * 2,
        "blind": [box("blind"), box("blind", rank=1)],
        "duplicate": [box("blind")] * 2,
        "fixed": [[SIZE / 2, SIZE / 2]] * 2,
        "axis": pair("axis"),
        "spatial": spatial,
    }
    if "size" in language(row):
        out["size"] = pair("size")
    return out


def check_evidence(root, ram):
    lock = read(root / "lock.json")
    receipts, pin = collect(root)
    require(lock == pin, "global lock changed")
    deck = enrollment(root, ram)
    seal = read(root / "frozen.json")
    require(
        seal["roster"] == hash_value(deck) and digest(root / "retire.json") == seal["retired"],
        "enrollment drift",
    )
    for name, values in receipts.items():
        q = tasks(deck, name)
        require(
            len(values) == (916 if name == "clip" else 3236) and seal[name] == hash_value(q),
            "incorrect assignment",
        )
    for point_pair in receipts["clip"].values():
        for a in point_pair:
            value = 352 * a / SIZE - 0.5
            require(abs(value - round(value)) < 1e-8, "unexpected CLIPSeg lattice")
    return deck, receipts


def evaluate(root, ram):
    deck, receipts = check_evidence(root, ram)
    s = {k: {arm: [] for arm in ARMS} for k in MODELS}
    indications = {k: [] for k in MODELS}
    pointers = {"color": [], "sorted": []}
    grouped = {name: [] for name in GROUPS}
    for i, row in enumerate(deck):
        small = min(row["areas"]) / SIZE**2
        grouped["small" if small < 0.05 else "medium" if small < 0.10 else "large"].append(i)
        grouped["other_labels" if row["clutter"] else "pair_label_only"].append(i)
        independent = [receipts["clip"][trial_task("clip", i, "color", j)] for j in range(2)]
        methods = {m: proposals_for(row, i, receipts[m], m) for m in MODELS}
        for m in MODELS:
            indications[m].append(agrees(methods[m]["color"], independent))
        with Image.open(ram / "masks" / (row["rgb"] + ".png")) as im:
            mask = np.asarray(im)
        for k, pts in (("color", independent), ("sorted", strip(independent))):
            pointers[k].append(classify(pts, mask, row["order"]))
        for m in MODELS:
            for k, pts in methods[m].items():
                s[m][k].append(classify(pts, mask, row["order"]))
    report = {
        "n": N,
        "models": {},
        "pointer": {k: summary(v) for k, v in pointers.items()},
        "calls": {k: len(v) for k, v in receipts.items()},
    }
    effects = []
    for m in MODELS:
        counts = {key: summary(values) for key, values in s[m].items()}
        require(
            all(row["n"] == (252 if key == "size" else N) for key, row in counts.items()),
            "unregistered shortfall",
        )
        require(all(counts[k]["both"] == 0 for k in ("noun", "duplicate", "fixed")), "control leakage")
        wins = {k: [u == "both" for u, _ in v] for k, v in s[m].items()}
        primary = signed_test(wins["color"], wins["sorted"])
        effects.append(np.array(wins["color"], int) - np.array(wins["sorted"], int))
        indicators = indications[m]
        accuracy = screen(wins["color"], indicators)
        rates = {**wins, "accepted": indicators}
        strata = {k: stratum(v, rates) for k, v in grouped.items()}
        for partition in (GROUPS[:3], GROUPS[3:]):
            if any(strata[k] is None for k in partition):
                for k in partition:
                    strata[k] = None
        report["models"][m] = {
            "counts": counts,
            "primary": primary,
            "proxy": accuracy,
            "strata": strata,
        }
    for m, ci in zip(MODELS, paired_intervals(np.stack(effects, axis=-1)), strict=True):
        report["models"][m]["primary"]["bootstrap"] = ci
    report["discrimination"] = all(r["primary"]["pass"] for r in report["models"].values())
    report["verifier"] = all(r["proxy"]["pass"] for r in report["models"].values())
    report["training"] = False
    report["release"] = False
    return report


def perturb(values, limit=3):
    """Every reachable contingency table, changing at most limit whole photographs."""
    seen = {tuple(values)}
    front = set(seen)
    for _ in range(limit):
        more = set()
        for row in front:
            for src, k in enumerate(row):
                if k == 0:
                    continue
                for dst in range(len(row)):
                    if src == dst:
                        continue
                    item = list(row)
                    item[src] -= 1
                    item[dst] += 1
                    more.add(tuple(item))
        front = more - seen
        seen.update(more)
    return sorted(seen)


def robustness(model):
    p, g = model["primary"], model["proxy"]
    results = []
    for w, l, t in perturb([p[k] for k in ("wins", "losses", "ties")]):
        pv = float(binom.sf(w - 1, w + l, 0.5)) if w else 1.0
        results.append([100 * (w - l) / (w + l + t), pv, pv <= 0.025 and w > l])
    measures = []
    for a, b, c, d in perturb([g[k] for k in ("tp", "fp", "fn", "tn")]):
        pre, cov = bound(a, a + b), bound(a + b, a + b + c + d)
        measures.append([pre, cov, pre >= 0.9 and cov >= 0.2])

    def limits(x):
        return [min(x), max(x)]

    return {
        k: limits(item)
        for k, item in zip(
            ("gain", "p", "signal", "precision_lower", "coverage_lower", "gate"),
            [*zip(*results, strict=True), *zip(*measures, strict=True)],
            strict=True,
        )
    }


def public(report):
    """Construct a closed, numeric-only schema. No input records, prompts or digests."""

    def fields(x, keys):
        require(set(x) == set(keys), "non-public key")

    def numeric(obj):
        if isinstance(obj, dict):
            return all(numeric(v) for v in obj.values())
        if isinstance(obj, list):
            return all(numeric(v) for v in obj)
        return (
            obj is None or type(obj) in (int, float, bool) and math.isfinite(obj) and abs(obj) <= 10000
        )

    fields(
        report,
        ["n", "models", "pointer", "calls", "discrimination", "verifier", "training", "release"],
    )
    fields(report["models"], MODELS)
    fields(report["pointer"], ["color", "sorted"])
    fields(report["calls"], [*MODELS, "clip"])
    rows = list(report["pointer"].values())
    for v in report["models"].values():
        fields(v, ["strata", "proxy", "primary", "counts"])
        fields(v["primary"], ["wins", "losses", "ties", "p", "effect_pp", "pass", "bootstrap"])
        fields(
            v["proxy"],
            [
                "tp",
                "fp",
                "fn",
                "tn",
                "precision",
                "coverage",
                "yield",
                "recall",
                "precision_lower",
                "coverage_lower",
                "pass",
            ],
        )
        fields(v["counts"], ARMS)
        fields(v["strata"], GROUPS)
        rows.extend(v["counts"].values())
        for row in v["strata"].values():
            if row is not None:
                fields(row, ["n", "rates"])
                require(
                    row["n"] >= 30
                    and len(row["rates"]) == 4
                    and all(type(x) is int and 0 <= x <= 100 and x % 5 == 0 for x in row["rates"]),
                    "unsafe subgroup",
                )
    for row in rows:
        fields(
            row,
            [
                "n",
                "ci",
                "both",
                "reversed",
                "collapsed",
                "residual",
                "intended",
                "alternate",
                "outside",
                "missing",
            ],
        )
        require(row["n"] >= 30 and len(row["ci"]) == 2, "unsafe rates")
    require(
        numeric(report) and report["n"] == N and not report["training"] and not report["release"],
        "invalid release",
    )
    for model in report["models"].values():
        model["sensitivity"] = robustness(model)
    return report


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("ram", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    report = public(evaluate(a.root, a.ram))
    a.output.mkdir(exist_ok=True)
    write(a.output / "audit.json", report)
    write(a.output / "power.json", planning())


if __name__ == "__main__":
    main()
