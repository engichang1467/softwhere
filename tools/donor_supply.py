"""Offline expansion simulation. No donor assignment or class label leaves this module."""

from __future__ import annotations

import math
import numpy as np
from scipy.stats import binom, nbinom

from tools.refclef_power import DRAWS, SEED

STEP = 100
TARGETS = (.90, .95)
REUSE = {"fresh_exact": 1., "attrition25": .75}


def expected(blocks, intact_rate, singleton_rates, reuse):
    """Expected fresh intact + new pairs, correcting for odd class occupancy."""
    p = np.asarray(singleton_rates, dtype=float) * reuse
    return float(blocks*intact_rate + blocks*p.sum()/2 -
                 np.sum(1 - (1-2*p)**blocks)/4)


def exact_supply(missing, rate, target):
    """Minimum number of new candidate photos in preassigned pairs."""
    if missing < 0 or not (0 < rate <= 1 and 0 < target < 1):
        raise ValueError("invalid supply parameters")
    if not missing:
        return 0
    if rate == 1:
        return 2*missing
    n = int(missing + nbinom.ppf(target, missing, rate))
    if not binom.sf(missing-1, n-1, rate) < target <= binom.sf(missing-1, n, rate):
        raise ArithmeticError("supply quantile inconsistent")
    return 2*n


def add_singletons(parity, counts):
    """Within a prospective cohort, carry odd singletons to the next increment."""
    if parity.shape != counts.shape:
        raise ValueError("incompatible cohorts")
    joined = counts + parity
    parity[:] = joined % 2
    return (joined // 2).sum(axis=1)


def estimate(success):
    n = len(success)
    value = float(np.mean(success))
    z = 1.959963984540054
    den = 1 + z*z/n
    center = (value + z*z/(2*n))/den
    half = z*math.sqrt(value*(1-value)/n + z*z/(4*n*n))/den
    return dict(prob=value, mc_low=max(0., center-half), mc_high=min(1., center+half))


def supply(issue, rows, class_counts, *, draws=DRAWS, max_photos=30_000):
    """Matched simulations across policies. Only aggregate future frequencies are used."""
    if issue not in ("80", "76") or draws < 2:
        raise ValueError("unsupported study")
    n = {"80": 1800, "76": 144}[issue]
    target = {"80": 1600, "76": 128}[issue]
    total = rows["ceiling"]
    if (not class_counts or any(type(x) is not int or x < 1 for x in class_counts)
            or sum(class_counts) != total["qualified"] - 2*total["original"]
            or sum(class_counts)+total["original"] > n):
        raise ValueError("invalid aggregate inventory")
    # Anonymous bins sorted by frequency make the simulation order invariant.
    p2 = total["original"]/n
    p1 = np.array(sorted(class_counts, reverse=True), dtype=float)/n
    probabilities = np.r_[p2, p1, 1-p2-p1.sum()]
    cohorts = {"primary": rows["primary"], "ceiling": total}
    policies = ("frozen", "existing_only", *REUSE)
    report = {}
    for scope, start in cohorts.items():
        report[scope] = {}
        for label in policies:
            need = target - start["original" if label == "frozen" else "exact"]
            if need <= 0:
                raise ValueError("unexpected nonpositive shortfall")
            row = dict(missing=need, points=[], crossings={})
            if label not in REUSE:
                row["nb"] = {f"p{int(t*100)}": exact_supply(need, p2, t) for t in TARGETS}
            report[scope][label] = row
    rng = np.random.default_rng([SEED, int(issue)])
    retain = np.random.default_rng([SEED, int(issue), 25])
    parity = {name: np.zeros((draws, len(p1)), np.int8) for name in REUSE}
    recovered = {name: np.zeros(draws, np.int64) for name in REUSE}
    fixed = np.zeros(draws, np.int64)
    for photos in range(STEP, max_photos+1, STEP):
        # One observed block type per preassigned fresh pair, sampled with replacement.
        x = rng.multinomial(STEP//2, probabilities, size=draws)
        fixed += x[:, 0]
        singles = x[:, 1:-1]
        for key, rate in REUSE.items():
            count = singles if rate == 1 else retain.binomial(singles, rate)
            recovered[key] += add_singletons(parity[key], count)
        if (np.any(recovered["attrition25"] > recovered["fresh_exact"]) or
                np.any(fixed + recovered["fresh_exact"] > photos//2)):
            raise ArithmeticError("invalid nested policy totals")
        for label in policies:
            blocks = fixed + recovered.get(label, 0)
            theory = expected(photos//2, p2, p1, REUSE.get(label, 0.))
            mean = float(blocks.mean())
            se = float(blocks.std(ddof=1)/math.sqrt(draws))
            if abs(mean-theory) > 7*se + 1e-9:
                raise ArithmeticError("expected yield check failed")
            for by_policy in report.values():
                row = by_policy[label]
                current = estimate(blocks >= row["missing"])
                current.update(photos=photos, mean=mean, theory=theory, mean_se=se)
                previous = row["points"][-1] if row["points"] else dict(
                    prob=0., photos=0, mc_low=0., mc_high=0.)
                if previous["prob"] > current["prob"]:
                    raise ArithmeticError("nonmonotone supply")
                row["points"].append(current)
                for t in TARGETS:
                    tag = f"p{int(t*100)}"
                    if tag not in row["crossings"] and current["prob"] >= t:
                        row["crossings"][tag] = dict(
                            previous=previous, current=current,
                            near_boundary=previous["mc_high"] >= t or current["mc_low"] < t)
        if all(len(v["crossings"]) == 2 for group in report.values() for v in group.values()):
            return report
    raise ArithmeticError("grid exhausted before reaching the supply targets")


def project(counts, frequencies):
    return {issue: supply(issue, counts[issue], frequencies[issue]) for issue in ("80", "76")}
