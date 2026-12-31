"""Fresh, fixed-statistic reader power refinement. All inputs here are synthetic."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import beta

from tools import paired_calibration as prior

SIZES = tuple(range(8000, 12001, 500))
REPS = {44: 20_000, 45: 200_000}
METHODS = ("bet", "normal", "hoeffding")


def grid():
    templates = [s[2:] for s in prior.design() if s[0] == 42 and s[1] == 1600]
    rows = [(44, n, *t) for n in SIZES for t in templates]
    rows.extend(
        (45, n, f, r, "independent", (1, 1, 1, 1))
        for n, f, r in product(SIZES, prior.FAMILIES, prior.REGIMES)
    )
    prior.require(len(templates) == 365 and len(rows) == len(set(rows)) == 3393, "scenario drift")
    return rows


def run_cell(job):
    index, (seed, n, fam, rho, mode, truth) = job
    rng = np.random.default_rng([seed, index])
    laws = np.stack([prior.block_pmf(fam, rho, bool(j % 2), eff) for j, eff in enumerate(truth)])
    out = {method: np.zeros(5, dtype=np.int64) for method in METHODS}
    for _ in range(REPS[seed] // 20_000):
        sampled = prior.sample(rng, n, laws, mode, 20_000)
        decisions = [prior.decisions(a, n) for a in sampled]
        for method in METHODS:
            table = np.stack([row[method] for row in decisions], axis=1)
            out[method][:4] += table.sum(axis=0)
            out[method][4] += table.all(1).sum()
    return {
        "index": index,
        "seed": seed,
        "blocks": n,
        "family": fam,
        "rho": rho,
        "coupling": mode,
        "delta_pp": list(truth),
        "approvals": {k: v.tolist() for k, v in out.items()},
    }


@lru_cache(maxsize=20000)
def limits(k, n, denom):
    prior.require(type(k) is int and 0 <= k <= n and denom > 0, "invalid binomial count")
    a = 0.05 / denom
    return (
        float(beta.ppf(a, k, n - k + 1)) if k else 0.0,
        float(beta.isf(a, k + 1, n - k)) if k < n else 1.0,
    )


def check(rows):
    null, validation = [], []
    for i, (spec, r) in enumerate(zip(grid(), rows, strict=True)):
        expected = (
            r["seed"],
            r["blocks"],
            r["family"],
            r["rho"],
            r["coupling"],
            tuple(r["delta_pp"]),
        )
        prior.require(r["index"] == i and expected == spec, "unexpected input")
        prior.require(set(r["approvals"]) == set(METHODS), "missing method")
        for values in r["approvals"].values():
            n = REPS[spec[0]]
            prior.require(
                len(values) == 5
                and all(type(v) is int and 0 <= v <= n for v in values)
                and sum(values[:4]) - 3 * n <= values[4] <= min(values[:4]),
                "invalid counts",
            )
        if spec[0] == 45:
            validation.append(r)
        else:
            ids = [j for j, d in enumerate(spec[-1]) if d <= 0]
            if ids:
                null.extend((r, j) for j in [*ids, 4])
    prior.require(len(null) == 8577 and len(validation) == 108, "multiplicity drift")
    return null, validation


def summarize(rows):
    null, validation = check(rows)
    safety = {}
    cells = []
    for name in METHODS:
        items = []
        for r, j in null:
            k = r["approvals"][name][j]
            lo, hi = limits(k, REPS[44], len(null))
            items.append(
                {
                    "index": r["index"],
                    "endpoint": prior.METRICS[j],
                    "observed": k / REPS[44],
                    "lower": lo,
                    "upper": hi,
                }
            )
        safety[name] = {
            "worst": max(items, key=lambda x: x["upper"]),
            "worst_joint": max(
                (v for v in items if v["endpoint"] == "joint"), key=lambda x: x["upper"]
            ),
            "cleared": sum(x["upper"] <= 0.05 for x in items),
            "above": sum(x["lower"] > 0.05 for x in items),
            "unresolved": sum(x["lower"] <= 0.05 < x["upper"] for x in items),
        }
        for r in validation:
            a = r["approvals"][name]
            p = [x / REPS[45] for x in a[:4]]
            lo, hi = zip(*(limits(x, REPS[45], 432) for x in a[:4]), strict=True)
            cells.append(
                {
                    "method": name,
                    "index": r["index"],
                    "blocks": r["blocks"],
                    "rho": r["rho"],
                    "family": r["family"],
                    "rates": p,
                    "lower": lo,
                    "upper": hi,
                    "floor": max(0.0, math.fsum(lo) - 3),
                    "point": max(0.0, math.fsum(p) - 3),
                    "upper_floor": max(0.0, math.fsum(hi) - 3),
                    "ceiling": min(hi),
                    "joint": a[4] / REPS[45],
                }
            )
    lines = []
    for n in SIZES:
        item = {"blocks": n}
        for name in METHODS:
            v = [r for r in cells if r["method"] == name and r["blocks"] == n]
            prior.require(len(v) == 12, "incomplete power grid")
            worst = min(v, key=lambda x: x["floor"])
            item[name] = {
                "limiting": worst["index"],
                "floor": worst["floor"],
                "point": min(o["point"] for o in v),
                "upper_floor": min(o["upper_floor"] for o in v),
                "min_joint": min(o["joint"] for o in v),
                "max_joint": max(o["joint"] for o in v),
            }
        lines.append(item)
    crossing = next((r["blocks"] for r in lines if r["bet"]["floor"] >= 0.80), None)
    passed = safety["bet"]["cleared"] == len(null) and crossing is not None
    return {
        "calibration": safety,
        "checks": len(null),
        "validation_limits": 432,
        "draws": REPS,
        "order": prior.METRICS,
        "grid": lines,
        "first_passing": crossing,
        "statistical_screen": passed,
        "training": False,
        "scientific_release": False,
    }, cells


def write(path, r):
    with path.open("x") as fp:
        fp.write(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    prior.require(1 <= args.workers <= 16, "workers")
    args.output.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as executor:
        rows = list(executor.map(run_cell, enumerate(grid()), chunksize=4))
    report, details = summarize(rows)
    for part, start in enumerate(range(0, len(rows), 1200), 1):
        write(args.output / f"trials-{part}.json", rows[start : start + 1200])
    write(args.output / "power.json", report)
    write(args.output / "limits.json", details)
    print("Checks", report["checks"], "First tested pass", report["first_passing"])


if __name__ == "__main__":
    main()
