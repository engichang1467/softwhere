"""Check all disclosed counts and decision arithmetic. Requires Python, SciPy, and audit.json.
Use verify_private.py separately, only inside the authorized environment, for individual transitions.
"""

import json
from pathlib import Path
from scipy.stats import binom
import math

N = 344
MODELS = ("dino", "owl")
ORDERS = ("original", "first", "second")
FACTOR = ("complete", "distance", "spacing", "fixed")
DIAGNOSTIC = ("omit_detector", "omit_pointer", "exchange")
SIX = {
    "dino": [(55, 6, 58, 225), (69, 7, 134, 134), (74, 10, 119, 141)],
    "owl": [(50, 7, 56, 231), (65, 9, 109, 161), (68, 8, 122, 146)],
}


def same(v, x):
    assert math.isclose(v, x, abs_tol=1e-10)


def keys(o, fields):
    assert isinstance(o, dict) and set(o) == set(fields)


def limit(k, n, l, alpha):
    assert 0 <= l <= 1
    if not k:
        assert l == 0.0
    else:
        same(binom.sf(k - 1, n, l), alpha)


def clean(tp, fp, fn):
    # Invert the two fixed-level tests directly, without a beta quantile.
    for add in range(fn + 1):
        if (
            binom.sf(tp + add - 1, tp + add + fp, 0.9) <= 0.05 / 8
            and binom.sf(tp + fp + add - 1, N, 0.2) <= 0.05 / 8
        ):
            return add
    return None


def cell(c, model, i, orig):
    s = c["tables"]
    keys(s, (*FACTOR, *DIAGNOSTIC))
    keys(
        c,
        [
            "tables",
            "rejections",
            "correspondence",
            "spacing",
            "ceiling",
            "original_bounds",
            "both_right_rejected",
        ]
        + (["movement"] if i else []),
    )
    x = s["fixed"]
    fields = ["tp", "fp", "fn", "tn"]
    assert [x[k] for k in fields] == list(SIX[model][i])
    tp, fp, fn, tn = SIX[model][i]
    limit(tp, tp + fp, c["original_bounds"][0], 0.05 / 8)
    limit(tp + fp, N, c["original_bounds"][1], 0.05 / 8)
    for t, z in s.items():
        for field in ("tp", "fp"):
            assert type(z[field]) == int and x[field] <= z[field] <= s["complete"][field]
        if t in DIAGNOSTIC:
            keys(z, ["tp", "fp"])
            for k in ("tp", "fp"):
                assert z[k] <= s["spacing" if t == "exchange" else "distance"][k]
            continue
        keys(z, [*fields, "precision_lb", "coverage_lb"])
        assert z["tp"] + z["fn"] == tp + fn and z["fp"] + z["tn"] == tn + fp
        a = z["tp"] + z["fp"]
        limit(z["tp"], a, z["precision_lb"], 0.05 / 48)
        limit(a, N, z["coverage_lb"], 0.05 / 48)
    for col in ("tp", "fp"):
        assert s["distance"][col] + x[col] >= s["omit_detector"][col] + s["omit_pointer"][col]
        assert s["complete"][col] + x[col] >= s["distance"][col] + s["spacing"][col]
    f = c["rejections"]
    assert f == {
        "missing": tp + fn - s["complete"]["tp"],
        "distance": s["spacing"]["tp"] - tp,
        "spacing": s["distance"]["tp"] - tp,
        "joint": s["complete"]["tp"] + tp - s["spacing"]["tp"] - s["distance"]["tp"],
    }
    assert min(f.values()) >= 0 and sum(f.values()) == fn
    assert 0 <= c["both_right_rejected"] <= fn
    h = c["spacing"]
    keys(h, ["detector", "pointer", "both"])
    assert sum(h.values()) == f["spacing"] + f["joint"]
    for k in ("detector", "pointer"):
        assert s["omit_" + k]["tp"] - tp <= h[k]
    b = c["correspondence"]
    keys(b, ["direct", "crossed", "neither", "both"])
    assert b["direct"] + b["both"] == tp + fp
    assert b["crossed"] == s["exchange"]["tp"] + s["exchange"]["fp"] - tp - fp
    assert sum(b.values()) == s["spacing"]["tp"] + s["spacing"]["fp"]
    assert c["ceiling"] == {"maximum": tp + fn, "min_clean": clean(tp, fp, fn)}
    if i:
        motion = c["movement"]
        keys(motion, FACTOR)
        for t in FACTOR:
            keys(motion[t], ["gain", "lost"])
            for k, key in enumerate(("tp", "fp")):
                gain, lost = motion[t]["gain"][k], motion[t]["lost"][k]
                assert 0 <= gain <= s[t][key] and 0 <= lost <= orig["tables"][t][key]
                assert gain - lost == s[t][key] - orig["tables"][t][key]


def check(a):
    keys(
        a,
        [
            "cells",
            "draws",
            "n",
            "seed",
            "patterns",
            "requests",
            "repeats",
            "effects",
            "majority",
            "training",
            "release",
        ],
    )
    assert (a["n"], a["seed"], a["draws"], a["repeats"]) == (344, 114, 50000, 80)
    assert a["requests"] == {"dino": 1408, "owl": 1408, "clip": 704}
    assert a["release"] is a["training"] is False
    keys(
        a["patterns"],
        [
            "shared_wrong_instance",
            "correct_pointer",
            "other_error",
            *[
                k + "_" + v
                for k in ("pointer", "detector")
                for v in ("aligned", "reversed", "collapsed", "one_out", "two_out", "missing")
            ],
        ],
    )
    assert all(type(v) == bool for v in a["patterns"].values())
    assert not a["patterns"]["detector_aligned"]
    keys(a["cells"], MODELS)
    keys(a["effects"], MODELS)
    for m in MODELS:
        z = a["cells"][m]
        keys(z, ORDERS)
        for i, o in enumerate(ORDERS):
            cell(z[o], m, i, z["original"])
        keys(a["effects"][m], ["useful", "false"])
        for k, tag in zip(("tp", "fp"), ("useful", "false"), strict=True):

            def gain(j):
                u, v, w = [z[o]["tables"][j][k] for o in ORDERS]
                return 50 * (v + w - 2 * u) / N

            zero, d, s, ds = map(gain, FACTOR)
            r = a["effects"][m][tag]
            keys(r, [*FACTOR, "D", "S", "interaction"])
            for name, expect in zip(
                [*FACTOR, "D", "S", "interaction"],
                [zero, d, s, ds, (ds - zero + d - s) / 2, (ds - zero + s - d) / 2, zero + ds - d - s],
                strict=True,
            ):
                v = r[name]
                keys(v, ["pp", "nominal", "adjusted", "constant", "sparse"])
                same(v["pp"], expect)
                assert v["adjusted"][0] <= v["nominal"][0] <= v["nominal"][1] <= v["adjusted"][1]
    assert a["majority"] == [
        k
        for k in ("missing", "distance", "spacing", "joint")
        if all(
            2 * a["cells"][m][o]["rejections"][k] > a["cells"][m][o]["tables"]["fixed"]["fn"]
            for m in MODELS
            for o in ORDERS[1:]
        )
    ]
    print("Verified six PR 113 cells, 42 rules, exact limits, ceilings, 28 effects and release fields")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    check(json.loads(Path(__file__).with_name("audit.json").read_text()))
