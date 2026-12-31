"""Reconcile released PR 112 counts without access to the restricted masks."""

import json
import math
from pathlib import Path


def check(data):
    assert data["n"] == 450 and not data["training"] and not data["release"]
    priority = []
    advance = True
    for name, expected in (
        ("dino", [145, 4, 258, 43, 74, 71, 3, 302]),
        ("owl", [182, 7, 190, 71, 105, 77, 2, 266]),
    ):
        m = data["models"][name]
        r = m["reach"]
        f = m["verification"]
        t = m["trigger"]
        p = m["policies"]
        assert [r[k] for k in ("top", "reversed", "collapsed", "residual")] + [
            f[k] for k in ("fn", "tp", "fp", "tn")
        ] == expected
        a = r["top"]
        assert 2 * r["order_mean"] == a + r["reversed"]
        assert a <= r["assigned"] <= r["matching"] <= r["union"] <= 450
        assert a + r["reversed"] <= r["matching"]
        assert max(r["first_alt"], r["second_alt"], r["two_alt"]) <= r["assigned"]
        assert sum(r[k] for k in ("wrong_only", "right_only", "both_alt", "neither")) == r["collapsed"]
        assert r["collapsed_saved"] == r["wrong_only"] + r["both_alt"]
        assert r["collapsed_extra"] == r["right_only"]
        assert r["assigned"] - a >= r["collapsed_saved"]
        assert t["collapsed"] <= min(r["collapsed"], t["fired"])
        for result in p.values():
            assert all(2 * v == int(2 * v) and 0 <= v <= 900 for v in result.values())
            assert result["changed"] <= result["offered"] <= t["fired"]
            assert result["success"] == a + result["rescues"] - result["harms"]
            assert result["rescues"] + result["unchanged_failure"] == 450 - a
            assert result["rescued_collapse"] <= min(t["collapsed"], result["rescues"])
        repair = p["displaced"]["success"]
        assert repair <= r["assigned"] and f["tp"] + f["fn"] == a
        assert sum(f[k] for k in ("distance", "separation", "joint", "missing")) == f["fn"]
        assert f["pointer_correct"] <= f["fn"]
        assert max(f["extra_fp_without_distance"], f["extra_fp_without_separation"]) <= f["tn"]
        gain = r["assigned"] - a
        for label, raw in [
            ("priority", gain - f["fn"]),
            ("assigned_room", gain),
            ("rejected_valid", f["fn"]),
            ("repair_top", repair - a),
            ("repair_generic", repair - p["generic"]["success"]),
            ("exact_gain", a - r["order_mean"]),
        ]:
            values = m["estimates"][label]
            assert math.isclose(100 * raw / 450, values[0], abs_tol=1e-10)
            assert values[1] <= values[2]
            if len(values) == 5:
                assert values[3] <= values[1] <= values[2] <= values[4]
        priority.append(m["estimates"]["priority"])
        advance = advance and all(m["estimates"][k][3] > 0 for k in ("repair_top", "repair_generic"))
        groups = m["groups"]
        for part in [("small", "medium", "large"), ("other_labels", "pair_label_only")]:
            assert sum(groups[g]["n"] for g in part) == 450
            for key in ("collapse", "room", "fn", "fn_given_valid"):
                present = [groups[g][key] for g in part if groups[g][key] is not None]
                assert len(present) in (0, len(part)) and all(t % 5 == 0 for t in present)
                if present and key != "fn_given_valid":
                    actual = {"collapse": r["collapsed"], "room": gain, "fn": f["fn"]}[key]
                    assert (
                        abs(
                            sum(groups[g][key] * groups[g]["n"] for g in part) / 450
                            - 100 * actual / 450
                        )
                        <= 2.501
                    )
    action = (
        "proposals"
        if all(x[3] > 0 for x in priority)
        else ("verifier" if all(x[4] < 0 for x in priority) else "unresolved")
    )
    assert data["priority"] == action and data["advance"] == advance
    print(
        "Public arithmetic, reachability, repair accounting, subgroup rounding and registered decisions checked."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check(json.loads(Path(__file__).with_name("audit.json").read_bytes()))
