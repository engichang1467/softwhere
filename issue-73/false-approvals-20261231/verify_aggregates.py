"""Reconcile the public full-panel comparisons, protected ranges and preregistered decisions."""

import json, math
from pathlib import Path
from scipy.stats import binom

MOD = ("dino", "owl")
ORDER = ("original", "first", "second")
N = 654
# Prior useful/wrong admissions and gross movements, in original/first/second order
REF = {
    "dino": [
        (78, 10, 108, 16, 30, 0, 6, 0),
        (101, 14, 157, 42, 56, 0, 28, 0),
        (104, 19, 157, 41, 53, 0, 22, 0),
    ],
    "owl": [
        (65, 18, 104, 27, 39, 0, 9, 0),
        (90, 24, 149, 45, 60, 1, 22, 1),
        (89, 24, 140, 49, 51, 0, 25, 0),
    ],
}


def keys(x, fields):
    assert set(x) == set(fields.split())


def close(x, y):
    assert math.isclose(x, y, abs_tol=1e-9, rel_tol=1.0e-10)


def bound(k, n, v):
    if not k:
        assert v == 0
    else:
        close(binom.sf(k - 1, n, v), 0.00625)


def rounded(k, n):
    if k < 10:
        return "low"
    if n - k < 10:
        return "high"
    return 5 * math.floor(20 * k / n + 0.5)


def protected(a, primary, kind, cat, n):
    terms = a["patterns"][cat]
    fields = "competes outside elongated overreach other_mask pointer_correct"
    keys(terms, fields + (" detector attribution" if cat == "wrong" else ""))
    if cat == "wrong":
        if terms["detector"] is not None:
            keys(terms["detector"], "reversal collapse one_out two_out")
        if terms["attribution"] is not None:
            keys(terms["attribution"], "shared good_pointer residual")
            assert terms["pointer_correct"] == terms["attribution"]["good_pointer"]
        else:
            assert terms["pointer_correct"] is None
    for k in fields.split():
        if terms[k] is not None:
            assert terms[k] in [rounded(q, n) for q in range(n + 1)]
    spans = [c["probes"]["long_box"][kind + "_removed"] for c in primary]
    for i, (lo, hi) in enumerate(spans):
        others = [v for j, v in enumerate(spans) if j != i]
        candidates = set()
        for z in range(lo, hi + 1):
            for v in range(sum(x for x, _ in others), sum(y for _, y in others) + 1):
                if rounded(v + z, n) == terms["elongated"]:
                    candidates.add(z)
        assert len(candidates) >= 2


def row(c, prior, primary):
    keys(c, "valid eligible eligible_correct fixed scale movement equal probes")
    f, b, s, h, g, l, d, e = prior
    for name, a, w in [("fixed", f, b), ("scale", s, h)]:
        keys(c[name], "tp fp")
        assert [c[name]["tp"], c[name]["fp"]] == [a, w]
    assert c["movement"] == {
        "correct_added": g,
        "correct_lost": l,
        "errors_added": d,
        "errors_removed": e,
        "errors_retained": b - e,
    }
    assert 0 <= c["eligible_correct"] <= min(c["valid"], c["eligible"]) <= N
    assert c["eligible"] >= s + h and c["eligible_correct"] >= s
    t = c["equal"]
    keys(
        t,
        "tp fp tp_ceiling scale_only_correct scale_only_error global_only_correct global_only_error common yield_pp precision_pp fractional sparse constant nominal"
        + (" adjusted" if primary else ""),
    )
    k = s + h
    close(t["tp"] + t["fp"], k)
    assert t["tp_ceiling"] == min(k, c["eligible_correct"])
    assert max(s, t["tp"]) <= t["tp_ceiling"] + 1e-9
    close(t["scale_only_correct"] + t["scale_only_error"], k - t["common"])
    close(t["global_only_correct"] + t["global_only_error"], k - t["common"])
    close(t["scale_only_correct"] - t["global_only_correct"], s - t["tp"])
    close(t["scale_only_error"] - t["global_only_error"], h - t["fp"])
    close(t["yield_pp"], 100 * (s - t["tp"]) / N)
    close(t["yield_pp"], 100 * (t["fp"] - h) / N)
    close(t["precision_pp"], 100 * (s - t["tp"]) / k)
    if primary:
        assert t["adjusted"][0] <= t["nominal"][0] <= t["nominal"][1] <= t["adjusted"][1]
    keys(c["probes"], "cap inside long_box")
    for v, p in c["probes"].items():
        if v == "long_box" and primary:
            keys(p, "tp_removed fp_removed")
            for key, limit in (("tp_removed", g), ("fp_removed", d)):
                low, high = p[key]
                assert 0 <= low < high <= limit
        else:
            keys(p, "tp fp" + (" precision_lb coverage_lb" if v == "cap" else ""))
            assert 0 <= p["tp"] <= s and 0 <= p["fp"] <= h
            if v == "cap":
                count = p["tp"] + p["fp"]
                bound(p["tp"], count, p["precision_lb"])
                bound(count, N, p["coverage_lb"])


def disclosure(a, primary):
    for h, field, n in [("correct", "tp", 220), ("wrong", "fp", 97)]:

        def possibilities(label):
            return {z for z in range(n + 1) if rounded(z, n) == a["patterns"][h][label]}

        for tag, label in [("inside", "outside"), ("cap", "overreach")]:
            # Contributor violations are subsets of the corresponding whole-approval veto.
            hi = sum(
                min(
                    c["scale"][field] - c["probes"][tag][field],
                    c["movement"]["correct_added" if h == "correct" else "errors_added"],
                )
                for c in primary
            )
            assert len([z for z in possibilities(label) if z <= hi]) >= 2
    for term in ("detector", "attribution"):
        rates = a["patterns"]["wrong"][term]
        if not rates:
            continue
        from itertools import product

        choices = [[z for z in range(10, 88) if rounded(z, 97) == v] for v in rates.values()]
        solutions = [t for t in product(*choices) if sum(t) == 97]
        assert all(len(set(seq)) > 1 for seq in zip(*solutions, strict=True)) and len(solutions) > 1
    print("No unique pooled counts forced by the released mechanism partitions or veto upper limits")


def check(a):
    keys(a, "n receipts repeats seed draws cells patterns criteria advance training release")
    assert [a[k] for k in ("n", "receipts", "repeats", "seed", "draws")] == [654, 3972, 48, 116, 50000]
    assert a["training"] is a["release"] is False
    primary = []
    keys(a["cells"], "dino owl")
    keys(a["patterns"], "correct wrong")
    for m in MOD:
        keys(a["cells"][m], "original first second")
        for i, o in enumerate(ORDER):
            c = a["cells"][m][o]
            row(c, REF[m][i], i > 0)
            if i:
                primary.append(c)
    protected(a, primary, "tp", "correct", 220)
    protected(a, primary, "fp", "wrong", 97)
    disclosure(a, primary)
    gates = []
    for r in primary:
        b = r["scale"]
        p = r["probes"]["cap"]
        tp, fp = p["tp"], p["fp"]
        gates.append(
            (
                r["equal"]["adjusted"][0] > 0,
                (1 - fp / b["fp"]) > (1 - tp / b["tp"]),
                tp + fp > 0 and tp / (tp + fp) >= 0.90 and (tp + fp) / N >= 0.20,
            )
        )
    assert a["criteria"] == dict(
        zip(("ranking", "preferential", "rates"), map(all, zip(*gates, strict=True)), strict=True)
    )
    assert a["advance"] == all(a["criteria"].values())
    print(
        "Verified parent counts, six matched budgets, yield identities, vetoes, exact bounds and disclosure intervals."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check(json.loads(Path(__file__).with_name("audit.json").read_text()))
