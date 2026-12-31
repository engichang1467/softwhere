"""Prospective paired efficacy and exact selective certification power. No outcome inputs."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom

from tools.vg_retired_draw import write

GATE = 0.05 / 8
EFFICACY = 0.05 / 4
GRID = (
    100,
    200,
    300,
    400,
    500,
    600,
    800,
    1000,
    1200,
    1500,
    2000,
    2500,
    3000,
    4000,
    6000,
    8000,
    10000,
    15000,
    20000,
)


@lru_cache(maxsize=48)
def critical(limit, p, alpha):
    """Minimum inclusive successes at each denominator, with n+1 when impossible."""
    if not (isinstance(limit, int) and limit > 0 and 0 < p < 1 and 0 < alpha < 1):
        raise ValueError("invalid binomial parameters")
    n = np.arange(limit + 1)
    cut = binom.isf(alpha, n, p).astype(np.int64) + 1
    cut[0] = 1
    if np.any(binom.sf(cut - 1, n, p) > alpha + 1e-13) or np.any(
        binom.sf(cut - 2, n, p) <= alpha - 1e-13
    ):
        raise ArithmeticError("tail cutoff")
    cut.flags.writeable = False
    return cut


def power(n, q, delta, precision, coverage, limit=None):
    """Marginal powers and dependence-safe floors under common marginal scenarios."""
    size = max(limit or n, n)
    if not (
        isinstance(n, int)
        and n > 0
        and 0 <= q <= 1
        and abs(delta) <= q
        and 0 <= precision <= 1
        and 0 <= coverage <= 1
    ):
        raise ValueError("invalid scenario")
    counts = np.arange(n + 1)
    win = critical(size, 0.5, EFFICACY)[: n + 1]
    good = critical(size, 0.90, GATE)[: n + 1]
    enough = critical(size, 0.20, GATE)[n]
    point = 0.5 * (1 + delta / q) if q else 0.5
    paired = float(np.sum(binom.pmf(counts, n, q) * binom.sf(win - 1, counts, point)))
    gate = float(
        np.sum(
            binom.pmf(counts[enough:], n, coverage)
            * binom.sf(good[enough:] - 1, counts[enough:], precision)
        )
    )
    paired, gate = (min(1.0, max(0.0, v)) for v in (paired, gate))
    return {
        "paired": paired,
        "gate": gate,
        "four_paired": max(0.0, 4 * paired - 3),
        "four_gate": max(0.0, 4 * gate - 3),
        "all": max(0.0, 4 * paired + 4 * gate - 7),
    }


def planning(n):
    """Vary marginal assumptions independently. Joint floor only for reference parameters."""
    sizes = sorted({*GRID, n})
    paired = []
    certify = []
    joint = []
    upto = max(sizes)
    m = np.arange(upto + 1)
    wins = critical(upto, 0.5, EFFICACY)
    ok = critical(upto, 0.9, GATE)
    covered = critical(upto, 0.2, GATE)
    for q in (0.06, 0.10, 0.16):
        for delta in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05):
            tails = binom.sf(wins - 1, m, 0.5 * (1 + delta / q))
            for k in sizes:
                pw = float(np.sum(binom.pmf(m[: k + 1], k, q) * tails[: k + 1]))
                pw = min(1.0, pw)
                paired.append(
                    {
                        "n": k,
                        "discordance": q,
                        "gain": delta,
                        "power": pw,
                        "floor": max(0.0, 4 * pw - 3),
                    }
                )
    for p in (0.9, 0.93, 0.95, 0.97, 0.99):
        tails = binom.sf(ok - 1, m, p)
        for c in (0.20, 0.25, 0.30, 0.40):
            for k in sizes:
                start = covered[k]
                pw = float(np.sum(binom.pmf(m[start : k + 1], k, c) * tails[start : k + 1]))
                pw = min(1.0, pw)
                certify.append(
                    {"n": k, "precision": p, "coverage": c, "power": pw, "floor": max(0.0, 4 * pw - 3)}
                )
    for k in sizes:
        joint.append({"n": k, **power(k, 0.10, 0.04, 0.97, 0.30, upto)})
    return {"target": n, "paired": paired, "certify": certify, "joint": joint}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = planning(args.n)
    write(args.out, result)
    for v in result["joint"]:
        if v["n"] <= 2500:
            print(v, flush=True)
