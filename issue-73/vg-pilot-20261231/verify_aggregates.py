"""Independent aggregate checks. No access to the underlying photographs or labels."""

import math
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom, hypergeom

root = Path(__file__).resolve().parent


def read(name):
    return json.loads((root / (name + ".json")).read_bytes())


def check_power():
    p = read("power")
    a = sum([read("trials-" + str(x)) for x in range(1, 4)], [])
    cells = read("limits")
    assert len(a) == 3393 and len(cells) == 324 and p["training"] is False
    assert [v["index"] for v in a] == list(range(3393))
    assert len(
        set(
            (x["blocks"], x["seed"], x["family"], tuple(x["delta_pp"]), x["coupling"], x["rho"])
            for x in a
        )
    ) == len(a)
    for name in ["bet", "normal", "hoeffding"]:
        null = []
        for row in a:
            hits = row["approvals"][name]
            trials = {44: 20000, 45: 200000}[row["seed"]]
            assert len(hits) == 5 and 0 <= hits[4] <= min(hits[:4]) <= max(hits[:4]) <= trials
            assert hits[4] >= sum(hits[:4]) - 3 * trials
            indices = [k for k, x in enumerate(row["delta_pp"]) if x <= 0]
            if indices:
                null.extend(hits[i] for i in indices + [4])
        assert len(null) == 8577
        tab = p["calibration"][name]
        assert sum(binom.cdf(null, 20000, 0.05) <= 0.05 / 8577) == tab["cleared"]
        assert sum(binom.sf(np.array(null) - 1, 20000, 0.05) < 0.05 / 8577) == tab["above"]
        for line in p["grid"]:
            group = [x for x in cells if x["method"] == name and x["blocks"] == line["blocks"]]
            assert len(group) == 12
            for cell in group:
                trial = a[cell["index"]]
                assert trial["seed"] == 45 and trial["blocks"] == line["blocks"]
                for k, l, u in zip(
                    trial["approvals"][name][:4], cell["lower"], cell["upper"], strict=True
                ):
                    if k:
                        assert abs(binom.sf(k - 1, 200000, l) - 0.05 / 432) < 1e-10
                    else:
                        assert l == 0
                    if k < 200000:
                        assert abs(binom.cdf(k, 200000, u) - 0.05 / 432) < 1e-10
                    else:
                        assert u == 1
                assert abs(cell["floor"] - max(0.0, 1 - sum(1 - x for x in cell["lower"]))) < 1e-12
            assert min(v["floor"] for v in group) == line[name]["floor"]
    assert min(x["blocks"] for x in p["grid"] if x["bet"]["floor"] >= 0.8) == p["first_passing"]
    print("Checked 8,577 null comparisons and 432 validation margins per method.")


def check_supply():
    q = read("qualification")
    table = read("residual")
    assert q["method"] == "automated_proxy_only" and not any(
        q[k] for k in ("enrollment", "training", "scientific_release")
    )
    assert set(q["models"]) == {"owl", "dino"}
    for z in q["models"].values():
        assert z["located"] + z["abstain"] + z["unavailable"] == z["attempts"] == 1600
        assert z["correct"] + z["wrong_target"] <= z["located"]
        assert 4 * z["all_four"] <= z["correct"]
    a = q["agreement"]
    assert a["both_hit"] <= min(z["correct"] for z in q["models"].values())
    assert a["both_models_four"] <= min(z["all_four"] for z in q["models"].values())
    v = q["supply"]
    assert v["confirmed"] + v["unresolved"] + v["failed"] == 400
    assert v["confirmed"] <= a["both_models_four"] <= a["fully_observed"] <= 400
    assert len(table["lower"]) == 401 and len(table["table"]) == 36
    for x, remaining in enumerate(table["lower"]):
        k = x + remaining
        assert hypergeom.cdf(x - 1, 17514, k, 400) < 0.95
        if k:
            assert hypergeom.cdf(x - 1, 17514, k - 1, 400) >= 0.95
    assert table["lower"][v["confirmed"]] == v["conservative_lower"]
    assert table["lower"][400 - v["failed"]] == v["optimistic_lower"]
    assert 17114 - table["lower"][v["failed"]] == v["optimistic_upper"]
    for case in table["table"]:
        n = case["minimum"]
        assert case["required"] == case["blocks"] + 128 + case["deductions"]
        assert table["lower"][n - 1] < case["required"] <= table["lower"][n]
    print("Checked 400 retained outcomes, 401 hypergeometric inversions and 36 reserve scenarios.")


if __name__ == "__main__":
    check_power()
    check_supply()
