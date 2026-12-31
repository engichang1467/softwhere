"""Outcome-free conditional planning for one frozen instance comparison."""

import math

import numpy as np
from scipy.stats import binom

from tools.scale_power import critical

ALPHA = 0.05 / 8
CALIBRATION = math.ceil(math.log(16 / 0.05) / (2 * 0.025**2))
GRID = tuple(sorted({654, *range(500, 20001, 500), 25000, 30000}))
REFERENCE = (0.10, 0.02, 0.015, 0.005, 0.95, 0.30)
NAMES = ("useful_q", "useful_gain", "shared_q", "shared_drop", "precision", "coverage")


def combine(e, h, s):
    """Each of four detector/repair settings has three required success events."""
    return max(0.0, min(1.0, 4 * (e + h + s) - 11))


def probabilities(n, kind, prob, parameter):
    """Conditional favorable count and optional minimum number selected."""
    m = np.arange(n + 1)
    if kind == "gate":
        if not 0 <= prob <= 1 or not 0 <= parameter <= 1:
            raise ValueError("invalid probability")
        tails = binom.sf(critical(n, 0.90, ALPHA) - 1, m, parameter)
        return tails, critical(n, 0.20, ALPHA)
    if not 0 <= parameter <= prob <= 1:
        raise ValueError("invalid paired effect")
    win = 0.5 + 0.5 * parameter / prob if prob else 0.5
    return binom.sf(critical(n, 0.5, ALPHA) - 1, m, win), np.ones_like(m)


def curve(sizes, kind, prob, parameter):
    if kind not in ("gate", "useful", "shared") or min(sizes) < 1:
        raise ValueError("bad design")
    tails, minimum = probabilities(max(sizes), kind, prob, parameter)
    out = {}
    for n in sizes:
        m = np.arange(minimum[n], n + 1)
        p = float(np.sum(binom.pmf(m, n, prob) * tails[m]))
        out[n] = min(1.0, max(0.0, p))
    return out


def compatible(kind, u, v):
    qu, du, qh, dh, p, c = REFERENCE
    if kind == "gate":
        c, p = u, v
    elif kind == "useful":
        qu, du = u, v
    elif kind == "shared":
        qh, dh = u, v
    else:
        raise ValueError("unknown family")
    # Y and W are fixed, disjoint labels under both rules. The candidate must
    # have enough mass to contain the two candidate-only discordant events.
    return (
        (qu + du) / 2 <= c * p + 1e-12
        and (qh - dh) / 2 <= c * (1 - p) + 1e-12
        and (qu - du + qh + dh) / 2 <= 1 - c + 1e-12
        and qu + qh <= 1 + 1e-12
    )


def design(sizes=GRID):
    # One-factor sensitivities hold both other primary families at their reference.
    sizes = sorted(set(sizes))
    primary = {}
    scenarios = {
        "useful": ((0.10, 0.02), (0.04, 0.10, 0.16), (0.0, 0.005, 0.01, 0.02, 0.04)),
        "shared": ((0.015, 0.005), (0.01, 0.015, 0.03), (0.0, 0.0025, 0.005, 0.01)),
        "gate": ((0.30, 0.95), (0.20, 0.25, 0.30, 0.40), (0.90, 0.93, 0.95, 0.97, 0.99)),
    }
    for kind, (base, _, _) in scenarios.items():
        primary[kind] = curve(sizes, kind, *base)
    joint = [
        {
            "n": n,
            **{k: v[n] for k, v in primary.items()},
            "floor": combine(*(v[n] for v in primary.values())),
        }
        for n in sizes
    ]
    plan = next(
        (
            r["n"]
            for i, r in enumerate(joint[:-1])
            if r["floor"] >= 0.8 and joint[i + 1]["floor"] >= 0.8
        ),
        None,
    )
    if plan is None:
        raise ValueError("expand the declared planning grid in a new protocol")
    rows = []
    for kind, (base, axes, values) in scenarios.items():
        for u in axes:
            for v in values:
                marginal = curve(sizes, kind, u, v) if (u, v) != base else primary[kind]
                for n in sizes:
                    p = marginal[n]
                    other = [a[n] for k, a in primary.items() if k != kind]
                    rows.append(
                        {
                            "n": n,
                            "family": kind,
                            "rate": u,
                            "parameter": v,
                            "power": p,
                            "floor_four": max(0.0, 4 * p - 3),
                            "compatible": compatible(kind, u, v),
                            "floor_all": combine(p, *other) if compatible(kind, u, v) else None,
                        }
                    )
    total = plan + CALIBRATION
    return {
        "grid": sizes,
        "alpha": ALPHA,
        "assumed": dict(zip(NAMES, REFERENCE, strict=True)),
        "joint": joint,
        "sensitivity": rows,
        "validation": plan,
        "calibration": CALIBRATION,
        "photos": total,
        "requests": total * 6 + 96,
        "map_bytes": total * 2 * 352**2 * 4,
    }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from tools.vg_retired_draw import write

    a = design()
    print({k: v for k, v in a.items() if k not in ("grid", "joint", "sensitivity")})
    for row in a["joint"]:
        if row["n"] in (654, 1000, 3000, 5000, 10000, 20000) or abs(row["n"] - a["validation"]) <= 500:
            print(row, flush=True)
    write(Path(sys.argv[1]), a)
