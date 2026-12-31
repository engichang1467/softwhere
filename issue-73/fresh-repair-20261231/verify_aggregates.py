"""Public arithmetic replication. Run python verify_aggregates.py inside the artifact directory.
This needs NumPy and SciPy only. The private receipt replay is a separate check.
"""

import json, math
from pathlib import Path
import numpy as np
from scipy.stats import binom, norm, beta

BASE = Path(__file__).resolve().parent


def agree(x, y):
    if x is None or y is None:
        assert x is y
    else:
        assert math.isclose(x, y, rel_tol=2e-11, abs_tol=2e-12), (x, y)


def thresholds(n, j):
    # For each m maintain the five exact numerators at the last non-rejecting w.
    # Moving to m+1 moves the first rejection by zero or one win.
    a = [k * int(2 * j) for k in (1, 2, 4, 6, 8)]
    v = [1] * 5
    c, threshold = 1, 400
    out = [c]
    for _ in range(n):
        threshold *= 16
        win = [x * (16 + r) for x, r in zip(v, a, strict=True)]
        if sum(win) >= threshold:
            v = [x * (16 - r) for x, r in zip(v, a, strict=True)]
        else:
            v, c = win, c + 1
        out.append(c)
    return np.array(out)


def check_power(p):
    sizes = set(p["grid"] + [p["photos"]])
    scenarios = [(0.5, 0.08), (0.5, 0.16), (0.5, 0.32), (1.0, 0.04), (1.0, 0.10)]
    cuts = {j: thresholds(max(sizes), j) for j in (0.5, 1.0)}
    expected = {(n, j, q, d) for n in sizes for j, q in scenarios for d in (0.0, 0.01, 0.02, 0.03)}
    for x in p["rates"]:
        n, j, q, d = [x[k] for k in ("n", "jump", "q", "gain")]
        expected.remove((n, j, q, d))
        m = np.arange(n + 1)
        tails = binom.sf(cuts[j][: n + 1] - 1, m, (1 + d / (q * j)) / 2)
        val = float(binom.pmf(m, n, q) @ tails)
        agree(x["power"], val)
        agree(x["joint"], max(0, 4 * val - 3))
        if d == 0:
            assert val <= 0.0125
    assert not expected
    assert len(p["normal"]) == 15
    for r in p["normal"]:
        for target in (80, 95):
            assert r["n" + str(target)] == math.ceil(
                ((norm.ppf(0.9875) + norm.ppf(target / 100)) * r["sd"] / r["gain"]) ** 2
            )


def check_effect(x, n):
    freq = x["counts"]
    assert len(freq) == 5 and sum(freq) == n
    agree(x["pp"], sum((i - 2) * k for i, k in enumerate(freq)) * 50 / n)
    # Compute all mixture products exactly with a common denominator 16**n.
    num = sum(math.prod((16 + b * (i - 2)) ** k for i, k in enumerate(freq)) for b in (1, 2, 4, 6, 8))
    den = 5 * 16**n
    agree(x["log_e"], math.log(num) - math.log(den))
    agree(x["p_upper"], min(1.0, den / num))
    assert x["passes"] == (x["pp"] >= 1 and num >= 80 * den)


def check_screen(r, n):
    a = r["accept"]
    assert sum(r[k] for k in ("tp", "fp", "tn", "fn")) == n and r["tp"] + r["fp"] == a
    for y, t, value in [(a, n, "coverage"), (r["tp"], a, "precision")]:
        agree(r[value], y / t if t else None)
        agree(r[value + "_lb"], beta.ppf(0.00625, y, t - y + 1) if y else 0)
    agree(r["useful"], r["tp"] / n)
    assert r["passes"] == (a > 0 and r["precision_lb"] >= 0.9 and r["coverage_lb"] >= 0.2)


def check_panel(a):
    n = a["n"]
    assert a["screened"]["scanned"] == n + sum(a["screened"]["rejected"].values()) == 1330
    assert sum(a["calls"].values()) == 10 * n + 80 and not (a["release"] or a["training"])
    for d in a["models"].values():
        b = d["top"]
        own = d["rules"]["displaced"]
        for s, r in d["rules"].items():
            assert r["changes"] <= r["offered"] <= d["trigger"] * 2 <= n * 2
            assert [b + r["rescues"][k] - r["breaks"][k] for k in (0, 1)] == r["hits"]
            agree(r["gain"]["pp"], 100 * (sum(r["hits"]) / (2 * n) - b / n))
            if s == "displaced":
                continue
            pair = d["contrasts"][s]
            support = pair["resources"]
            assert sum(support.values()) == 2 * d["trigger"]
            assert support["both"] + support["other_only"] == r["changes"]
            assert support["both"] + support["own_only"] == own["changes"]
            agree(pair["effect"]["pp"], 50 * (pair["own_hits"] - pair["other_hits"]) / n)
            agree(pair["unmatched"]["pp"], own["gain"]["pp"] - r["gain"]["pp"])
            agree(pair["common"]["pp"], 50 * (own["common_hits"] - r["common_hits"]) / n)
            if s != "generic":
                check_effect(pair["effect"], n)
            if s == "incumbent":
                agree(d["uniform_permutation"], (pair["own_hits"] + pair["other_hits"]) / (4 * n))
        h = d["harm"]["any"]
        assert max(own["breaks"]) <= h <= sum(own["breaks"]) and h <= b
        agree(d["harm"]["bound"], beta.ppf(0.975, h + 1, n - h) if h < n else 1.0)
        for v, total in zip(d["verifier"], [b, *own["hits"]], strict=True):
            assert v["tp"] + v["fn"] == total
            check_screen(v, n)
        assert d["repair"] == (
            d["harm"]["bound"] <= 0.02 and own["gain"]["pp"] >= 5 and own["gain"]["lo"] > 0
        )
        assert d["additional"] == all(
            d["contrasts"][s]["effect"]["passes"] for s in ("incumbent", "noun")
        )
        assert d["screen"] == all(v["passes"] for v in d["verifier"][1:])
    for gate, v in a["criteria"].items():
        assert v == all(d[gate] for d in a["models"].values())


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("run without -O")
    p = json.loads((BASE / "power.json").read_text())
    check_power(p)
    print("Verified exact integer boundaries and", len(p["rates"]), "power cells")
    a = json.loads((BASE / "audit.json").read_text())
    assert a["n"] == p["photos"]
    check_panel(a)
    print("Verified paired counts, harm, primary tests and verification limits")
