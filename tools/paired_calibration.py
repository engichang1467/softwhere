"""A fixed, terminal, one-sided test for signed reciprocal-block contrasts.

Only artificial score histograms are generated. No model, roster or image IO.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta

from tools.refclef_joint_design import bootstrap_rate, ternary
from tools.refclef_power import CRITICAL, DRAWS

POINTS = np.arange(-4, 5)
BETS = (1, 2, 4, 7)
LOG_FACTORS = np.log1p(np.outer(POINTS, BETS) / 32.0)
FAMILIES = {
    "compact": ((25, 25), (50, 50)),
    "sparse": ((100, 100), (100, 100)),
    "rare_losses": ((25, 100), (50, 100)),
    "rare_wins": ((100, 25), (100, 50)),
}
COUPLINGS = ("independent", "half_shared", "shared", "reversed")
SIZES = (534, 1600, 3786, 4957, 5391, 8000, 12000, 16000, 24000)
METRICS = ("content42", "additions42", "content43", "additions43", "joint")
REGIMES = (0.0, 0.5, 1.0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact_bet(counts):
    """Strict 5% rule on {-4,...,4}/4. No rounding of the threshold."""
    require(
        len(counts) == 9 and all(type(c) is int and c >= 0 for c in counts) and sum(counts) > 0,
        "invalid histogram",
    )
    w = sum(math.prod((32 + j * (i - 4)) ** c for i, c in enumerate(counts)) for j in BETS)
    return w > 80 * 32 ** sum(counts)


def decisions(counts, n):
    require(
        type(n) is int
        and 2 <= n <= max(SIZES)
        and counts.ndim == 2
        and counts.shape[1] == 9
        and counts.dtype.kind == "i"
        and counts.min() >= 0
        and counts.max() <= n
        and np.all(counts.sum(axis=1) == n),
        "incomplete blocks",
    )
    logsum = logsumexp(counts @ LOG_FACTORS, axis=1)
    result = logsum > math.log(80.0)
    for j in np.flatnonzero(np.abs(logsum - math.log(80.0)) < 1e-8):
        result[j] = exact_bet(counts[j].tolist())
    total = counts @ POINTS
    squares = counts @ (POINTS**2)
    variance = np.maximum(0.0, (squares - total**2 / n) / (n - 1))
    return {
        "bet": result,
        "normal": total > CRITICAL * np.sqrt(n * variance),
        "hoeffding": total > math.sqrt(32 * n * math.log(20.0)),
    }


def block_pmf(family, rho, addition, delta):
    """Addition law is the average of two possibly dependent photo differences."""
    require(rho in REGIMES and type(addition) is bool, "invalid pairing")
    if family == "ties":
        require(delta == 0, "invalid tie control")
        return (POINTS == 0).astype(float)
    pos, neg = FAMILIES[family][int(addition)]
    sd = 24 if addition else 20
    p, x = ternary(pos, neg, sd, delta)
    if addition:
        joint = rho * np.diag(p) + (1 - rho) * np.outer(p, p)
        require(
            abs((x - delta) @ joint @ (x - delta) / sd**2 - rho) < 1e-9, "bad photo correlation"
        )
        p, x = joint.ravel(), np.add.outer(x, x).ravel() / 2
    ticks = x / 25
    require(np.all(ticks == np.rint(ticks)), "off lattice")
    law = np.bincount(ticks.astype(int) + 4, p, minlength=9)
    require(np.isclose(law.sum(), 1) and abs(law @ (25 * POINTS) - delta) < 1e-9, "bad mean")
    factor = (1 + rho) / 2 if addition else 1.0
    require(np.isclose(law @ (25 * POINTS - delta) ** 2, sd**2 * factor), "bad block variance")
    return law


def joint_law(laws, reverse):
    """Partition a common uniform into intervals of constant four-dimensional score."""
    require(
        laws.shape == (4, 9) and np.all(laws >= 0) and np.allclose(laws.sum(1), 1), "invalid pmfs"
    )
    cdf = laws.cumsum(1)
    cuts = cdf.copy()
    if reverse:
        cuts[2:] = 1 - cuts[2:]
    edges = np.unique(np.clip(np.r_[0.0, cuts.ravel(), 1.0], 0, 1))
    ok = np.diff(edges) > 1e-14
    mid = ((edges[1:] + edges[:-1]) / 2)[ok]
    prob = np.diff(edges)[ok]
    prob /= prob.sum()
    codes = np.stack(
        [np.searchsorted(f, 1 - mid if reverse and j >= 2 else mid) for j, f in enumerate(cdf)],
        axis=1,
    )
    for c, law in zip(codes.T, laws, strict=True):
        require(
            np.allclose(np.bincount(c, prob, minlength=9), law, atol=1e-12, rtol=0),
            "marginal drift",
        )
    return prob, codes


def sample(rng, n, laws, mode, reps):
    require(mode in COUPLINGS, "unknown coupling")
    if mode == "independent":
        return [rng.multinomial(n, p, size=reps) for p in laws]
    common = n if mode != "half_shared" else rng.binomial(n, 0.5, size=reps)
    prob, codes = joint_law(laws, mode == "reversed")
    counts = rng.multinomial(common, prob, size=reps)
    out = []
    for j, law in enumerate(laws):
        columns = (codes[:, j, None] == np.arange(9)).astype(np.int64)
        values = counts @ columns
        if mode == "half_shared":
            values += rng.multinomial(n - common, law)
        out.append(values)
    return out


def design():
    # Deduplicate the complete null/alternative already included on the stress grid.
    rows = {}
    for n in (1600, 5391):
        main = [(0,) * 4, (1,) * 4, (-0.5,) * 4]
        main.extend(tuple(0 if i == j else 4 for i in range(4)) for j in range(4))
        for fam, rho, mode, truth in product(FAMILIES, REGIMES, COUPLINGS, main):
            rows[42, n, fam, rho, mode, truth] = None
        for mode, truth in product(("independent", "shared"), product((0, 1), repeat=4)):
            rows[42, n, "sparse", 1.0, mode, truth] = None
        rows[42, n, "ties", 1.0, "shared", (0,) * 4] = None
    for n, fam, rho in product(SIZES, FAMILIES, REGIMES):
        rows[43, n, fam, rho, "independent", (1,) * 4] = None
    return list(rows)


def run_cell(spec):
    index, (seed, n, fam, rho, mode, truth) = spec
    rng = np.random.default_rng([seed, index])
    laws = np.stack([block_pmf(fam, rho, bool(j % 2), eff) for j, eff in enumerate(truth)])
    cells = sample(rng, n, laws, mode, DRAWS)
    tests = [decisions(c, n) for c in cells]
    approvals = {}
    for method in tests[0]:
        decisions_by_test = np.stack([r[method] for r in tests], axis=1)
        approvals[method] = decisions_by_test.sum(axis=0).tolist() + [
            int(decisions_by_test.all(1).sum())
        ]
    return {
        "index": index,
        "seed": seed,
        "blocks": n,
        "family": fam,
        "rho": rho,
        "coupling": mode,
        "delta_pp": list(truth),
        "approvals": approvals,
    }


@lru_cache(maxsize=4096)
def interval(k, error):
    """One-sided Clopper-Pearson limits, one family per direction."""
    require(type(k) is int and 0 <= k <= DRAWS and 0 < error < 1, "bad tail")
    lo = 0.0 if not k else float(beta.ppf(error, k, DRAWS - k + 1))
    hi = 1.0 if k == DRAWS else float(beta.isf(error, k + 1, DRAWS - k))
    return lo, hi


def summarize(rows):
    specs = design()
    require(len(rows) == len(specs), "cell deficit")
    null = []
    validation = []
    for i, r in enumerate(rows):
        spec = (r["seed"], r["blocks"], r["family"], r["rho"], r["coupling"], tuple(r["delta_pp"]))
        require(spec == specs[i] and r["index"] == i, "wrong seed or cell")
        rates = r["approvals"]
        require(
            set(rates) == {"bet", "hoeffding", "normal"}
            and all(
                len(x) == 5
                and all(type(a) is int and 0 <= a <= DRAWS for a in x)
                and x[-1] <= min(x[:4])
                and x[-1] >= sum(x[:4]) - 3 * DRAWS
                for x in rates.values()
            ),
            "invalid conjunction",
        )
        if r["seed"] == 43:
            validation.append(r)
        else:
            zero = [j for j, x in enumerate(r["delta_pp"]) if x <= 0]
            if zero:
                null.extend((r, k) for k in [*zero, 4])
    require(len(null) == 1906 and len(validation) == 108, "registration drift")
    calibration = {}
    for method in ("bet", "normal", "hoeffding"):
        entries = []
        for r, j in null:
            k = r["approvals"][method][j]
            lo, hi = interval(k, 0.05 / len(null))
            entries.append(
                {
                    "index": r["index"],
                    "endpoint": METRICS[j],
                    "observed": k / DRAWS,
                    "lower": lo,
                    "upper": hi,
                }
            )
        calibration[method] = {
            "tests": len(null),
            "worst": max(entries, key=lambda x: x["upper"]),
            "worst_joint": max(
                (x for x in entries if x["endpoint"] == "joint"), key=lambda x: x["upper"]
            ),
            "pass_count": sum(x["upper"] <= 0.05 for x in entries),
            "unresolved": sum(x["lower"] <= 0.05 < x["upper"] for x in entries),
            "above": sum(x["lower"] > 0.05 for x in entries),
        }
    power = []
    for row in validation:
        for method, a in row["approvals"].items():
            low, high = zip(
                *(interval(k, 0.05 / (len(validation) * 4)) for k in a[:4]), strict=True
            )
            p = [x / DRAWS for x in a[:4]]
            power.append(
                {
                    "index": row["index"],
                    "method": method,
                    "blocks": row["blocks"],
                    "family": row["family"],
                    "rho": row["rho"],
                    "marginal": p,
                    "lower": low,
                    "upper": high,
                    "floor": max(0.0, math.fsum(low) - 3),
                    "point_floor": max(0.0, math.fsum(p) - 3),
                    "point_ceiling": min(p),
                    "upper_ceiling": min(high),
                    "joint": a[-1] / DRAWS,
                }
            )
    floors = []
    for n in SIZES:
        methods = {}
        for method in calibration:
            cells = [r for r in power if r["blocks"] == n and r["method"] == method]
            require(len(cells) == 12, "missing validation scenario")
            worst = min(cells, key=lambda x: x["floor"])
            methods[method] = {
                "floor": worst["floor"],
                "floor_case": worst["index"],
                "min_joint": min(x["joint"] for x in cells),
                "max_joint": max(x["joint"] for x in cells),
            }
        floors.append(dict(blocks=n, **methods))
    cross = next((r["blocks"] for r in floors if r["bet"]["floor"] >= 0.8), None)
    return {
        "seed_calibration": 42,
        "seed_validation": 43,
        "draws": DRAWS,
        "order": METRICS,
        "calibration": calibration,
        "floors": floors,
        "first_tested": cross,
        "decision": "hold",
        "training": False,
    }, power


def bootstrap():
    """Only the perfectly linked pairs are intentionally duplicated for the naive check."""
    output = []
    for j, (delta, addition) in enumerate(product((0, 1), (False, True))):
        law = block_pmf("sparse", 1.0, addition, delta)
        rng = np.random.default_rng([42, 99999, j])
        counts = rng.multinomial(1600, law[[8, 0, 4]], size=DRAWS)
        methods = {"block": bootstrap_rate(counts)}
        if addition:
            methods["photo_naive"] = bootstrap_rate(counts * 2)
        output.append(
            dict(
                contrast="additions" if addition else "content",
                delta_pp=delta,
                blocks=1600,
                **methods,
            )
        )
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    require(1 <= a.workers <= 16, "invalid process count")
    a.output.mkdir(mode=0o700, exist_ok=False)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run_cell, enumerate(design()), chunksize=4))
    summary, validation = summarize(rows)
    for k, data in (
        ("simulation", rows),
        ("validation", validation),
        ("inference", summary),
        ("bootstrap", bootstrap()),
    ):
        (a.output / (k + ".json")).write_text(
            json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        )
    print(json.dumps(summary["calibration"]["bet"]), summary["first_tested"])


if __name__ == "__main__":
    main()
