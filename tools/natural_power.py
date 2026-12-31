"""Prospective paired-scene power. No detector measurements or images used."""

import math
from functools import cache

import numpy as np
from scipy.stats import binom

N = 450
ALPHA = 0.025


@cache
def critical(k, denominator=40):
    """Smallest wins giving an inclusive fair-coin upper tail <= 1 / denominator."""
    num = 0
    for i in range(k, -1, -1):
        num += math.comb(k, i)
        if num * denominator > 2**k:
            return i + 1
    raise ArithmeticError


def power(n, delta, discordance, denominator=40):
    if not 0 <= abs(delta) <= discordance <= 1 or n <= 0 or denominator < 2:
        raise ValueError("invalid paired design")
    if discordance == 0:
        return 0.0
    counts = np.arange(n + 1)
    odds = 0.5 + delta / (2 * discordance)
    cutoff = np.array([critical(k, denominator) for k in range(n + 1)])
    probability = binom.pmf(counts, n, discordance) @ binom.sf(cutoff - 1, counts, odds)
    return min(1.0, max(0.0, float(probability)))


def planning():
    rows = []
    for n in (250, 300, 350, 400, 425, 450, 475, 500, 600):
        for delta in (0.0, 0.05, 0.075, 0.10, 0.125, 0.15):
            for rho in (0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
                p = power(n, delta, rho)
                rows.append(
                    {
                        "n": n,
                        "difference": delta,
                        "discordance": rho,
                        "marginal": p,
                        "joint_lower": max(0.0, 2 * p - 1),
                    }
                )
    return rows


if __name__ == "__main__":
    print("450 photos, +10pp, .30 discordance", power(450, 0.10, 0.30))
    for z in planning():
        if z["n"] == 450 and z["difference"] == 0.10:
            print(z)
