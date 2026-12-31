"""Check PR 115 public evidence using SciPy and NumPy, without photos or private inputs."""

from pathlib import Path
import math, json
import numpy as np
from scipy.stats import binom, binomtest

BASE = Path(__file__).resolve().parent


def keys(x, s):
    assert set(x) == set(s.split())


def agree(a, b):
    if a is None or b is None:
        assert a is b
    else:
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=2e-11), (a, b)


def inclusive(n, p, alpha):
    # Independent binary search using survival probabilities, including impossible counts.
    z = np.arange(n + 1)
    l = np.zeros_like(z)
    r = z + 1
    while (r - l > 1).any():
        m = (l + r) // 2
        good = binom.sf(m - 1, z, p) <= alpha
        l = np.where(good, l, m)
        r = np.where(good, m, r)
    assert (binom.sf(r - 1, z, p) <= alpha).all() and (binom.sf(r - 2, z, p) > alpha).all()
    return r


def power(p):
    keys(p, "target paired certify joint")
    sizes = {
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
        p["target"],
    }
    z = np.arange(max(sizes) + 1)
    win = inclusive(max(sizes), 0.5, 0.05 / 4)
    need = inclusive(max(sizes), 0.90, 0.05 / 8)
    kmin = inclusive(max(sizes), 0.20, 0.05 / 8)
    pvals = {}
    gvals = {}
    for v in p["paired"]:
        keys(v, "n discordance gain power floor")
        n, q, d = [v[k] for k in ("n", "discordance", "gain")]
        x = z[: n + 1]
        expected = binom.pmf(x, n, q) @ binom.sf(win[: n + 1] - 1, x, (q + d) / (2 * q))
        agree(v["power"], expected)
        agree(v["floor"], max(0, 4 * expected - 3))
        if d == 0:
            assert expected <= 0.0125
        pvals[n, q, d] = v["power"]
    for v in p["certify"]:
        keys(v, "n precision coverage power floor")
        n, b, c = [v[k] for k in ("n", "precision", "coverage")]
        x = z[kmin[n] : n + 1]
        expected = binom.pmf(x, n, c) @ binom.sf(need[kmin[n] : n + 1] - 1, x, b)
        agree(v["power"], expected)
        agree(v["floor"], max(0, 4 * expected - 3))
        if b == 0.9 or c == 0.2:
            assert expected <= 0.00625
        gvals[n, b, c] = v["power"]
    assert len(p["paired"]) == 18 * len(sizes) and len(p["certify"]) == 20 * len(sizes)
    assert set(pvals) == {
        (n, q, d)
        for n in sizes
        for q in (0.06, 0.10, 0.16)
        for d in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05)
    }
    assert set(gvals) == {
        (n, b, c) for n in sizes for b in (0.9, 0.93, 0.95, 0.97, 0.99) for c in (0.2, 0.25, 0.3, 0.4)
    }
    assert {v["n"] for v in p["joint"]} == sizes and len(p["joint"]) == len(sizes)
    for v in p["joint"]:
        keys(v, "n paired gate four_paired four_gate all")
        n = v["n"]
        a = pvals[n, 0.1, 0.04]
        b = gvals[n, 0.97, 0.3]
        for k, x in zip(
            ("paired", "gate", "four_paired", "four_gate", "all"),
            (a, b, max(0, 4 * a - 3), max(0, 4 * b - 3), max(0, 4 * a + 4 * b - 7)),
            strict=True,
        ):
            agree(v[k], x)
    print(len(pvals) + len(gvals) + len(sizes), "planning rows independently verified")


def score(t, n, y):
    keys(
        t,
        "tp fp fn tn accept coverage precision recall useful precision_lb coverage_lb passes both_right_missed",
    )
    tp, fp, fn, tn, a = [t[k] for k in ("tp", "fp", "fn", "tn", "accept")]
    assert min(tp, fp, fn, tn) >= 0 and tp + fp == a and tp + fn == y and tp + fp + fn + tn == n
    assert 0 <= t["both_right_missed"] <= fn
    agree(t["recall"], tp / y if y else None)
    agree(t["useful"], tp / n)
    for k, w, b in [("precision", tp, a), ("coverage", a, n)]:
        agree(t[k], w / b if b else None)
        lb = t[k + "_lb"]
        if w:
            agree(binom.sf(w - 1, b, lb), 0.00625)
        else:
            assert lb == 0
    assert t["passes"] == (a > 0 and t["precision_lb"] >= 0.90 and t["coverage_lb"] >= 0.20)


def check(a):
    keys(a, "n enrollment counts repeats limited seed draws cells efficacy safety training release")
    n = a["n"]
    assert 30 <= n <= 1000 and a["limited"] == (n < 1000) and not (a["training"] or a["release"])
    assert a["draws"] == 50000 and a["seed"] == 115 and a["repeats"] == 48
    assert a["counts"] == dict.fromkeys(["dino", "owl", "clip"], 2 * n + 16)
    en = a["enrollment"]
    keys(en, "n scanned seconds nouns max_noun rejected")
    assert en["n"] == n and en["scanned"] == n + sum(en["rejected"].values()) == 5740
    assert set(en["rejected"]) <= set(
        "geometry mask_size invalid_mask known invalid overlap unavailable alignment same_color unstable_color duplicate surplus".split()
    )
    keys(a["cells"], "dino owl")
    primary = []
    safety = []
    for model, orders in a["cells"].items():
        keys(orders, "original first second")
        for k, r in orders.items():
            keys(r, "radii valid fixed scale change effects")
            assert sum(r["radii"]) == n and len(r["radii"]) == 5
            v = r["valid"]
            f, s = r["fixed"], r["scale"]
            for t in (f, s):
                score(t, n, v)
            u = r["change"]
            keys(u, "correct_added correct_lost errors_added errors_removed p positive")
            g, l, b, w = [
                u[q] for q in ("correct_added", "correct_lost", "errors_added", "errors_removed")
            ]
            assert min(g, l, b, w) >= 0
            assert s["tp"] - f["tp"] == g - l and s["fp"] - f["fp"] == b - w
            assert g <= f["fn"] and l <= f["tp"] and b <= f["tn"] and w <= f["fp"]
            assert g + b <= sum(r["radii"][2:4]) and l + w <= r["radii"][1] + r["radii"][3]
            pv = binomtest(g, g + l, 0.5, alternative="greater").pvalue if g + l else 1.0
            agree(u["p"], pv)
            assert u["positive"] == (g > l and pv <= 0.0125)
            keys(r["effects"], "useful error coverage")
            for endpoint, field, count in (
                ("useful", "tp", g + l),
                ("error", "fp", b + w),
                ("coverage", "accept", g + l + b + w),
            ):
                t = r["effects"][endpoint]
                prot = endpoint == "useful" and k != "original"
                keys(t, "pp nominal sparse constant" + (" adjusted" if prot else ""))
                diff = s[field] - f[field]
                agree(t["pp"], 100 * diff / n)
                assert t["sparse"] == (count < 10) and t["constant"] == (count == 0 or abs(diff) == n)
                assert t["nominal"][0] <= t["nominal"][1]
                if prot:
                    assert t["adjusted"][0] <= t["nominal"][0] and t["adjusted"][1] >= t["nominal"][1]
            if k != "original":
                primary.append(u["positive"])
                safety.append(s["passes"])
    assert len(primary) == 4 and all(primary) == a["efficacy"] and all(safety) == a["safety"]
    print(
        "All six comparisons, movements, exact fixed and scaled bounds, McNemar tests and four primary decisions verified"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    a = json.loads((BASE / "audit.json").read_text())
    p = json.loads((BASE / "power.json").read_text())
    assert a["n"] == p["target"]
    check(a)
    power(p)
