"""Recompute public paired and safety decisions, all 432 power scenarios and sensitivity checks.
No private source records, GPU or network required. Run with Python 3.12, SciPy and NumPy.
"""

import itertools
import json
import math
from pathlib import Path
from functools import cache
import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent


def get(k):
    return json.loads((HERE / k).read_bytes())


def eq(a, b):
    if a is None or b is None:
        assert a == b
    else:
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-11), (a, b)


@cache
def lower(k, n, a):
    if not k:
        return 0.0
    left, right = 0.0, 1.0
    for _ in range(60):
        mid = (left + right) / 2
        if binom.sf(k - 1, n, mid) < a:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def pvalue(w, l):
    return sum(math.comb(w + l, j) for j in range(w, w + l + 1)) / (2 ** (w + l))


def recalculate(table, kind):
    fields = ("wins", "losses", "ties") if kind == "primary" else ("tp", "fp", "fn", "tn")
    row = tuple(table[k] for k in fields)
    assert min(row) >= 0 and sum(row) == 450
    if kind == "primary":
        w, l, t = row
        eq(table["effect_pp"], 100 * (w - l) / 450)
        eq(table["p"], pvalue(w, l))
        assert (pvalue(w, l) <= 0.025 and w > l) == table["pass"]
        a, b, c, d = table["bootstrap"]
        assert c <= a <= b <= d
    else:
        a, b, c, d = row
        eq(table["precision"], a / (a + b) if a + b else None)
        eq(table["recall"], a / (a + c) if a + c else None)
        eq(table["coverage"], (a + b) / 450)
        eq(table["yield"], a / 450)
        eq(table["precision_lower"], lower(a, a + b, 0.0125))
        eq(table["coverage_lower"], lower(a + b, 450, 0.0125))
        assert table["pass"] == (lower(a, a + b, 0.0125) >= 0.9 and lower(a + b, 450, 0.0125) >= 0.2)
    possibilities = []
    for v in itertools.product(range(-3, 4), repeat=len(row)):
        if sum(v) != 0 or sum(abs(k) for k in v) > 6:
            continue
        trial = [n + k for n, k in zip(row, v, strict=True)]
        if min(trial) < 0:
            continue
        if kind == "primary":
            w, l, _ = trial
            p = pvalue(w, l)
            possibilities.append([100 * (w - l) / 450, p, p <= 0.025 and w > l])
        else:
            a, b, c, d = trial
            p, q = lower(a, a + b, 0.0125), lower(a + b, 450, 0.0125)
            possibilities.append([p, q, p >= 0.90 and q >= 0.20])
    return [(min(z), max(z)) for z in zip(*possibilities, strict=True)]


def check():
    m = get("audit.json")
    assert m["n"] == 450 and not m["training"] and not m["release"]
    assert sum(m["calls"].values()) == 7388
    scores = list(m["pointer"].values())
    for v in m["models"].values():
        counts = v["counts"]
        scores.extend(counts.values())
        assert counts["color"]["both"] == v["proxy"]["tp"] + v["proxy"]["fn"]
        assert (
            counts["color"]["both"] - counts["sorted"]["both"]
            == v["primary"]["wins"] - v["primary"]["losses"]
        )
        assert (
            counts["sorted"]["both"] + counts["sorted"]["reversed"]
            == counts["color"]["both"] + counts["color"]["reversed"]
        )
        assert counts["size"]["n"] == 252
        assert all(counts[a]["both"] == 0 for a in ("noun", "fixed", "duplicate"))
        limits = recalculate(v["primary"], "primary") + recalculate(v["proxy"], "proxy")
        for key, interval in zip(
            ("gain", "p", "signal", "precision_lower", "coverage_lower", "gate"), limits, strict=True
        ):
            for p, q in zip(v["sensitivity"][key], interval, strict=True):
                eq(p, q)
        for keys in [("small", "medium", "large"), ("other_labels", "pair_label_only")]:
            assert sum(v["strata"][k]["n"] for k in keys) == 450
            for k in keys:
                assert v["strata"][k]["n"] >= 30 and all(x % 5 == 0 for x in v["strata"][k]["rates"])
    for c in scores:
        n, x = c["n"], c["both"]
        assert n == sum(c[k] for k in ("both", "collapsed", "reversed", "residual"))
        assert 2 * n == sum(c[k] for k in ("intended", "alternate", "outside", "missing"))
        assert c["intended"] >= 2 * x
        eq(c["ci"][0], lower(x, n, 0.025))
        eq(c["ci"][1], 1 - lower(n - x, n, 0.025))
    assert all(v["primary"]["pass"] for v in m["models"].values()) == m["discrimination"]
    assert all(v["proxy"]["pass"] for v in m["models"].values()) == m["verifier"]
    print("Both test decisions, intervals, strata and three-photo sensitivities reconciled.")


def check_power():
    rows = get("power.json")
    assert len(rows) == 432
    for r in rows:
        n, q, d = r["n"], r["discordance"], r["difference"]
        m = np.arange(n + 1)
        z = binom.ppf(0.975, m, 0.5)
        p = float(np.sum(binom.pmf(m, n, q) * binom.sf(z, m, 0.5 + d / (2 * q))))
        eq(r["marginal"], p)
        eq(r["joint_lower"], max(0, 2 * p - 1))
    print("All 432 power scenarios verified.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    check_power()
    check()
