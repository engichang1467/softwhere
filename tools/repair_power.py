"""Prospective power for paired, two-order averaged repair differences. No images."""

import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom, norm

BETS = np.array([0.125, 0.25, 0.5, 0.75, 1.0])
ALPHA = 0.05 / 4


def evidence(x):
    """A fixed mixture of nonnegative bets for iid bounded photo differences."""
    data = np.asarray(x, float)
    if data.ndim != 1 or not len(data) or not np.isfinite(data).all() or (abs(data) > 1).any():
        raise ValueError("expected one bounded difference per photograph")
    with np.errstate(divide="ignore"):
        loge = logsumexp(np.log1p(data[:, None] * BETS).sum(0)) - math.log(len(BETS))
    return float(loge), float(min(1.0, math.exp(-loge)))


def log_curve(m, w, jump):
    """Log e-value for w positive and m-w negative jumps."""
    positive = np.log1p(BETS * jump)
    with np.errstate(divide="ignore", invalid="ignore"):
        negative = np.log1p(-BETS * jump)
        term = w[:, None] * positive + np.where(m == w, 0.0, m - w)[:, None] * negative
        term[m == w] = w[m == w, None] * positive
    return logsumexp(term, axis=1) - math.log(len(BETS))


def cutoffs(n, jump):
    m = np.arange(n + 1)
    low = np.full(n + 1, -1)
    high = m + 1
    while (high - low > 1).any():
        mid = (low + high) // 2
        good = log_curve(m, mid, jump) >= math.log(1 / ALPHA)
        high = np.where(good, mid, high)
        low = np.where(good, low, mid)
    return high


def power(n, delta, q, step, cut):
    if n < 1 or not (0 < q <= 1 and step in (0.5, 1)) or not 0 <= delta <= step * q:
        raise ValueError("impossible design")
    k = np.arange(n + 1)
    p = 0.5 + delta / (2 * q * step)
    val = binom.pmf(k, n, q) @ binom.sf(cut[: n + 1] - 1, k, p)
    return float(np.clip(val, 0.0, 1.0))


def planning(photos):
    """The first tested n clearing a target in the declared grid, no interpolation."""
    if type(photos) is not int or not 1 <= photos <= 1330:
        raise ValueError("invalid panel size")
    grid = [
        100,
        200,
        250,
        300,
        350,
        450,
        600,
        800,
        1000,
        1330,
        1500,
        2000,
        3000,
        4000,
        6000,
        8000,
        10000,
        15000,
        20000,
        30000,
    ]
    sizes = sorted(set(grid + [photos]))
    checks = []
    for jump, rates in ((0.5, (0.08, 0.16, 0.32)), (1.0, (0.04, 0.10))):
        cut = cutoffs(max(sizes), jump)
        for q in rates:
            for d in (0.0, 0.01, 0.02, 0.03):
                k = np.arange(max(sizes) + 1)
                conditional = binom.sf(cut - 1, k, 0.5 + d / (2 * q * jump))
                for n in sizes:
                    p = float(
                        np.clip(np.sum(binom.pmf(k[: n + 1], n, q) * conditional[: n + 1]), 0, 1)
                    )
                    checks.append(
                        {
                            "n": n,
                            "gain": d,
                            "q": q,
                            "jump": jump,
                            "power": p,
                            "joint": max(0, 4 * p - 3),
                        }
                    )
    normal = []
    for sd in (0.10, 0.15, 0.20, 0.25, 0.30):
        for d in (0.01, 0.02, 0.03):
            normal.append(
                {
                    "sd": sd,
                    "gain": d,
                    "n80": math.ceil(((norm.isf(ALPHA) + norm.ppf(0.80)) * sd / d) ** 2),
                    "n95": math.ceil(((norm.isf(ALPHA) + norm.ppf(0.95)) * sd / d) ** 2),
                }
            )
    return {"photos": photos, "grid": grid, "rates": checks, "normal": normal}


if __name__ == "__main__":
    r = planning(300)
    for sd in (0.5, 1.0):
        for q in (0.08, 0.16, 0.32, 0.04, 0.10):
            for d in (0.01, 0.02, 0.03):
                a = [z for z in r["rates"] if z["q"] == q and z["gain"] == d and z["jump"] == sd]
                if a:
                    print(
                        sd,
                        q,
                        d,
                        [round(z["power"], 5) for z in a if z["n"] in (250, 300, 1330)],
                        next((z["n"] for z in a if z["joint"] >= 0.8), None),
                    )
    print("normal sensitivity", [z for z in r["normal"] if z["sd"] == 0.20])
