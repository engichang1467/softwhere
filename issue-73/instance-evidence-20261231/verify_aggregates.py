"""Independent recalculation of the PR 117 public planning and fixture artifacts."""

import json, math
from pathlib import Path
import numpy as np
from scipy.stats import binom

BASE = Path(__file__).resolve().parent


def load(name):
    return json.loads((BASE / (name + ".json")).read_text())


def same(x, y):
    if x is None or y is None:
        assert x is y
    else:
        assert math.isclose(x, y, abs_tol=2e-9, rel_tol=1e-9), (x, y)


def fields(x, k):
    assert set(x) == set(k.split())


def cuts(n, t):
    # Binary inversion of Clopper-Pearson tests, independent of the quantile implementation.
    k = np.arange(n + 1)
    l = np.zeros_like(k)
    h = k + 1
    while np.any(h - l > 1):
        m = (l + h) // 2
        ok = binom.sf(m - 1, k, t) <= 0.00625
        h = np.where(ok, m, h)
        l = np.where(ok, l, m)
    assert np.all(binom.sf(h - 1, k, t) <= 0.00625) and np.all(binom.sf(h - 2, k, t) > 0.00625)
    return h


def verify_power(a):
    fields(a, "grid alpha assumed joint sensitivity validation calibration photos requests map_bytes")
    assert a["alpha"] == 0.00625
    assert a["assumed"] == {
        "useful_q": 0.1,
        "useful_gain": 0.02,
        "shared_q": 0.015,
        "shared_drop": 0.005,
        "precision": 0.95,
        "coverage": 0.3,
    }
    grid = sorted({654, 25000, 30000, *range(500, 20001, 500)})
    assert a["grid"] == grid
    interest = {"useful": (0.1, 0.02), "shared": (0.015, 0.005), "gate": (0.3, 0.95)}
    scenarios = {
        "useful": ([0.04, 0.1, 0.16], [0.0, 0.005, 0.01, 0.02, 0.04]),
        "shared": ([0.01, 0.015, 0.03], [0.0, 0.0025, 0.005, 0.01]),
        "gate": ([0.2, 0.25, 0.3, 0.4], [0.9, 0.93, 0.95, 0.97, 0.99]),
    }
    cutoff = cuts(max(grid), 0.5)
    bound = cuts(max(grid), 0.9)
    need = cuts(max(grid), 0.2)
    m = np.arange(max(grid) + 1)
    actual = {}
    for k, (probs, params) in scenarios.items():
        for u in probs:
            for v in params:
                tail = (
                    binom.sf(bound - 1, m, v)
                    if k == "gate"
                    else binom.sf(cutoff - 1, m, (u + v) / (2 * u))
                )
                for n in grid:
                    ix = m[need[n] if k == "gate" else 0 : n + 1]
                    p = float(binom.pmf(ix, n, u) @ tail[ix])
                    actual[k, u, v, n] = max(0, min(1, p))
                    if v == 0 or k == "gate" and (u == 0.2 or v == 0.90):
                        assert p <= 0.00625 + 1e-12

    def floor(p):
        return max(0.0, 1 - 4 * sum(1 - r for r in p))

    assert [r["n"] for r in a["joint"]] == grid
    for r in a["joint"]:
        fields(r, "n useful shared gate floor")
        p = [actual[k, *q, r["n"]] for k, q in interest.items()]
        for name, val in zip(interest, p, strict=True):
            same(r[name], val)
        same(r["floor"], floor(p))
    remaining = set(actual)
    for r in a["sensitivity"]:
        fields(r, "n family rate parameter power floor_four floor_all compatible")
        label = (r["family"], r["rate"], r["parameter"], r["n"])
        remaining.remove(label)
        p = actual[label]
        same(p, r["power"])
        same(r["floor_four"], max(0.0, 1 - 4 * (1 - p)))
        new = interest.copy()
        new[r["family"]] = (r["rate"], r["parameter"])
        q, d = new["useful"]
        h, w = new["shared"]
        c, b = new["gate"]
        valid = (
            q + d <= 2 * c * b + 1e-11
            and h - w <= 2 * c * (1 - b) + 1e-11
            and q - d + h + w <= 2 * (1 - c) + 1e-11
            and q + h <= 1 + 1e-11
        )
        assert valid == r["compatible"]
        same(
            r["floor_all"],
            floor([actual[k, *args, r["n"]] for k, args in new.items()]) if valid else None,
        )
    assert not remaining
    v = next(i["n"] for i, j in zip(a["joint"], a["joint"][1:]) if min(i["floor"], j["floor"]) >= 0.80)
    assert v == a["validation"] == 10500
    c = a["calibration"]
    assert 16 * math.exp(-2 * c * 0.025**2) <= 0.05 < 16 * math.exp(-2 * (c - 1) * 0.025**2)
    assert (
        a["photos"] == v + c
        and a["requests"] == 6 * (v + c) + 96
        and a["map_bytes"] == 2 * 352**2 * 4 * (v + c)
    )
    print(
        "Verified",
        len(actual),
        "sensitivity rows and",
        len(grid),
        "joint targets with independent tail inversion",
    )


def verify_synthetic(z):
    fields(
        z,
        "supports_assignment opposes_assignment swap_queries co_permute duplicate constant containment small missing monotone",
    )
    for name, item in z.items():
        fields(item, "accepted margin means spacing")
        assert item["accepted"] == (name in ("supports_assignment", "co_permute", "monotone"))
        if item["means"] is None:
            assert name in ("containment", "small", "missing") and item["margin"] is None
        else:
            x = np.asarray(item["means"])
            assert x.shape == (2, 2)
            same(min(x[0, 0] - x[0, 1], x[1, 1] - x[1, 0]), item["margin"])
            assert (item["margin"] > 1e-12 and item["spacing"]) == item["accepted"]
    # The two disjoint rectangles have identical area and integer cell edges.
    # Each retains one exceptional cell. Use the common histogram to obtain the midranks.
    n = 352 * 352
    area = 112 * 192
    count = area - 1
    ranks = np.array([count / 2, (n - 1) / 2, n - 1 - count / 2, n - 0.5]) / n
    maximum = ranks[3]
    low, mid, high = ranks[:3]
    for tag, local, other in [("supports_assignment", high, low), ("opposes_assignment", low, high)]:
        mean = (count * local + maximum) / area
        competing = (count * other + mid) / area
        mat = np.array([[mean, competing], [competing, mean]])
        assert np.allclose(z[tag]["means"], mat, rtol=0, atol=1e-11)
    print("Verified ten deterministic controls including independent analytic field scores")


def verify_inventory(a):
    fields(
        a,
        "photos models native_side patch detector_side extra_evidence_files release training new_calls",
    )
    assert [
        a[k]
        for k in (
            "photos",
            "native_side",
            "patch",
            "detector_side",
            "extra_evidence_files",
            "new_calls",
        )
    ] == [654, 352, 16, 518, 0, 0]
    assert a["release"] is a["training"] is False
    fields(a["models"], "dino owl clip")
    for name, d in a["models"].items():
        k = "receipts unique repeats "
        fields(
            d,
            k
            + (
                "points dense peak_score secondary"
                if name == "clip"
                else "top alternate paired explicit_matrix"
            ),
        )
        assert d["receipts"] == 1324 and d["unique"] == 1308 and d["repeats"] == 16
        if name == "clip":
            assert d["points"] == 1308 and d["dense"] == d["peak_score"] == d["secondary"] == 0
        else:
            assert d["explicit_matrix"] == 0
            fields(d["paired"], "shared_index shared_geometry original first second")
            for r, m in [(d["top"], 1308), (d["alternate"], 1308)] + [
                (v, 654) for v in d["paired"].values()
            ]:
                assert r in ("low", "high") or isinstance(r, int) and 10 <= r < m - 10
    print("Verified release schema, inventory denominators and protected bands")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    verify_power(load("power"))
    verify_synthetic(load("synthetic"))
    verify_inventory(load("inventory"))
