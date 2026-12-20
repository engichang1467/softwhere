"""Synthetic fixed-score geometry with hand-checked site and hit identities."""

import json

import numpy as np
import pytest

from choice_geometry import summarize


def _example():
    # Each row has its own component numbering. For the first three, the
    # original slot is zero. Y immediately to its right releases Z on the left.
    n = 6
    centers = (37*np.arange(2, 34, 4)[:, None] + np.arange(2, 35, 4)).ravel()
    orig = np.tile(centers, (n, 1))
    step = np.array([0, 0, 0, 1, 1, 1])
    x = orig[np.arange(n), step]
    alt = x+1
    old = orig.copy()
    old[np.arange(n), step] = alt
    old[np.arange(n), step+1] = x-1
    d = dict(step=step, orig=orig, alt=alt, prefer=np.array([1, 0, 0, 1, 0, 1], bool),
             crowd=np.array([1, 0, 0, 0, 1, 0], bool))
    labels = np.full((n, 1369), -1, np.int16)
    for i in (0, 4):
        # X, next original, Y, Z, two visits to one shared component,
        # and a sixth component missed by both branches.
        for k, site in enumerate((x[i], orig[i, step[i]+1], alt[i], x[i]-1)):
            labels[i, site+np.array([-37, 0, 37])] = k
        start = orig[i, step[i]+2]
        labels[i, start:start+5] = 4
        labels[i, 1300:1303] = 5
    # A single connected component spanning Z and U but bypassing X and Y.
    # Old Y gains Z. Fitted X gains U, while fitted Y covers neither.
    labels[1, [x[1]-1, x[1]+2]] = 0
    labels[1, x[1]-38:x[1]-34] = 0
    # A trade with positive net change under Y: lose one, gain two.
    for k, site in enumerate((orig[2, 1], alt[2], x[2]-1)):
        labels[2, site+np.array([-37, 0, 37])] = k
    actual = orig.copy()
    actual[1, 1:3] = [x[1]+2, orig[1, 1]]
    actual[2] = old[2]
    # Third-site winner with X and Y eligible. Forcing X only swaps the
    # slot order. The complete set is unchanged, but the suffix differs.
    actual[3, [1, 2]] = actual[3, [2, 1]]
    # Earlier X blocks both, then an earlier neighbor blocks only Y.
    actual[4, [0, 1]] = actual[4, [1, 0]]
    actual[5, 0] = x[5]+2
    forced = np.stack((orig, old), axis=1)
    forced[1, 0] = actual[1]
    forced[1, 1] = orig[1]
    forced[1, 1, 0] = alt[1]
    forced[3, 1] = orig[3]
    forced[3, 1, 1] = alt[3]
    forced[4:] = -1
    rank = np.array([[1, 2], [1, 2], [2, 1], [2, 3], [0, 0], [1, 0]])
    first = np.where(rank == 0, 0, -1)
    t = dict(rank=rank, first=first, forced=forced, pref=np.array([-1, -1, 1, -1, -1, -1]),
             oldrank=np.array([[1, 2], [1, 2], [2, 1], [2, 3], [2, 3], [1, 2]]))
    return d, actual, t, labels, old


def _rows(ix):
    d, a, t, labels, old = _example()
    return ({k: v[ix] for k, v in d.items()}, a[ix], {k: v[ix] for k, v in t.items()},
            labels[ix], old[ix])


def test_crowd_is_selected_before_eligibility_and_repeated_hits_count_once():
    out = summarize(*_example())
    p = out["all"]["pooled"]
    assert (p["n"], p["both"], p["targets"], p["site_slots"], p["suffix_slots"]) == (6, 4, 10, 288, 283)
    c = out["crowd"]["pooled"]
    assert (c["n"], c["both"], c["targets"], c["site_slots"], c["suffix_slots"]) == (2, 1, 6, 72, 71)
    r = c["comparisons"]["preferred_rival"]
    assert (r["left_hits"], r["right_hits"], r["joint_hits"]) == (3, 3, 1)
    assert (r["extra_hits"], r["lost_hits"], r["net_hits"], r["changed_hit_sets"]) == (2, 2, 0, 1)
    assert r["trades"] == r["balanced_turnover"] == r["flat"] == 1
    assert (r["shared_sites"], r["displaced_sites"], r["changed_slots"]) == (70, 2, 2)
    assert (r["suffix_displaced"], r["changed_suffix_sets"], r["changed_suffix_slots"]) == (1, 1, 1)
    for key in ("old_preferred_rival", "old_Y_X", "Y_X", "preferred_natural", "Y_natural"):
        assert c["comparisons"][key] == r
    assert c["comparisons"]["X_natural"]["shared_sites"] == 72
    assert c["survival"]["component_sign"] == {
        "lost": dict(lost=2, unchanged=0, gained=0),
        "unchanged": dict(lost=0, unchanged=2, gained=0),
        "gained": dict(lost=0, unchanged=0, gained=2),
    }
    assert c["survival"]["identical_nonempty_hit_changes"] == 1
    assert c["survival"]["kept_suffix_additions"] == c["survival"]["kept_suffix_removals"] == 1


def test_same_component_reverses_and_old_preference_stays_fixed():
    p = summarize(*_rows([1]))["all"]["X"]
    c = p["comparisons"]
    assert c["old_Y_X"]["net_hits"] == 1
    assert c["Y_X"]["net_hits"] == -1
    assert c["old_preferred_rival"]["net_hits"] == -1
    assert c["preferred_rival"]["net_hits"] == 1
    assert c["preferred_natural"]["net_hits"] == 0
    s = p["survival"]
    assert s["net_sign"]["more"]["fewer"] == 1
    assert s["preferred_net_sign"]["fewer"]["more"] == 1
    assert s["component_sign"]["gained"]["lost"] == 1
    assert s["changed_hit_sets_both"] == 1 and s["identical_nonempty_hit_changes"] == 0
    assert s["kept_suffix_additions"] == s["kept_suffix_removals"] == 0


def test_natural_y_and_unbalanced_identity_trade():
    c = summarize(*_rows([2]))["all"]["pooled"]["comparisons"]
    assert c["Y_natural"]["changed_slots"] == 0
    assert c["X_natural"] == c["preferred_natural"] == c["preferred_rival"]
    assert (c["Y_X"]["trades"], c["Y_X"]["balanced_turnover"]) == (1, 0)
    assert c["preferred_rival"]["fewer"] == 1
    assert c["preferred_rival"]["net_hits"] == -1


def test_other_winner_set_order_and_suffix_are_different_estimands():
    p = summarize(*_rows([3]))["all"]["pooled"]
    assert p["both"] == 1 and p["targets"] == 0
    c = p["comparisons"]
    x = c["X_natural"]
    assert (x["shared_sites"], x["order_only"], x["changed_slots"]) == (72, 1, 2)
    assert (x["changed_site_sets"], x["changed_suffix_sets"], x["suffix_displaced"]) == (0, 1, 1)
    assert c["Y_X"]["displaced_sites"] == 1 and c["Y_X"]["suffix_displaced"] == 0
    assert c["old_Y_X"]["suffix_displaced"] == 1
    assert sum(sum(row.values()) for row in p["survival"]["component_sign"].values()) == 0


def test_late_choice_uses_fitted_prefix_only_and_counts_one_suffix_slot():
    d, a, t, labels, old = _rows([3, 3])
    d["step"][:] = 70
    d["alt"][:] = d["orig"][:, 70] + 1
    old[:] = d["orig"]
    old[:, 70] = d["alt"]
    old[:, 71] = d["alt"] - 2
    a[:] = d["orig"]
    a[0, 1] += 1  # fitted prefix differs from original
    a[1, [68, 70]] = a[1, [70, 68]]
    t["oldrank"][:] = [1, 2]
    t["rank"][:] = [[1, 2], [0, 0]]
    t["first"][1] = 68
    t["forced"][0] = a[0]
    t["forced"][0, 1, 70] = d["alt"][0]
    t["forced"][1] = -1
    cell = summarize(d, a, t, labels, old)["all"]["pooled"]
    assert (cell["n"], cell["both"], cell["suffix_slots"]) == (2, 1, 1)
    assert cell["comparisons"]["old_Y_X"]["suffix_displaced"] == 1
    assert cell["comparisons"]["Y_X"]["suffix_displaced"] == 0
    t["forced"][0, 1, 1] = d["orig"][0, 1]
    with pytest.raises(ValueError, match="prefix"):
        summarize(d, a, t, labels, old)


def test_empty_eligible_and_empty_preference_strata_have_explicit_denominators():
    out = summarize(*_rows([4, 5]))
    assert out["all"]["pooled"]["n"] == 2
    assert out["crowd"]["Y"]["n"] == 0
    assert out["crowd"]["X"]["n"] == 1
    for base in out.values():
        for cell in base.values():
            assert cell["both"] == cell["site_slots"] == cell["targets"] == 0
            for r in cell["comparisons"].values():
                assert all(v == 0 for v in r.values())
            assert sum(sum(row.values()) for row in cell["survival"]["net_sign"].values()) == 0


def test_set_arithmetic_and_all_table_margins_with_private_rows_permuted():
    d, actual, t, labels, old = original = _example()
    before = json.dumps(summarize(*original), allow_nan=False, sort_keys=True)
    assert before == json.dumps(summarize(*_rows([4, 2, 1, 5, 0, 3])), allow_nan=False, sort_keys=True)
    def count_leaves(obj):
        if isinstance(obj, dict):
            for val in obj.values():
                count_leaves(val)
        else:
            assert type(obj) is int
    out = json.loads(before)
    count_leaves(out)
    for scope, base in out.items():
        for preference, row in base.items():
            selected = [i for i in range(len(actual)) if (scope == "all" or d["crowd"][i])
                        and (preference == "pooled" or (preference == "Y") == d["prefer"][i])
                        and min(t["rank"][i]) > 0]
            assert len(selected) == row["both"]
            for name, v in row["comparisons"].items():
                extra = lost = shared = slots = suffix = 0
                for i in selected:
                    x, y = t["forced"][i]
                    p, r = (y, x) if d["prefer"][i] else (x, y)
                    o = d["orig"][i]
                    op, other = (old[i], o) if d["prefer"][i] else (o, old[i])
                    a, b = {"preferred_rival": (p, r), "preferred_natural": (p, actual[i]),
                            "X_natural": (x, actual[i]), "Y_natural": (y, actual[i]),
                            "Y_X": (y, x), "old_Y_X": (old[i], o),
                            "old_preferred_rival": (op, other)}[name]
                    ah, bh = set(labels[i, a]) - {-1}, set(labels[i, b]) - {-1}
                    extra += len(ah - bh)
                    lost += len(bh - ah)
                    shared += len(set(a) & set(b))
                    slots += sum(j != k for j, k in zip(a, b))
                    after = d["step"][i]+1
                    suffix += len(set(a[after:]) - set(b[after:]))
                assert (v["extra_hits"], v["lost_hits"], v["net_hits"]) == (extra, lost, extra-lost)
                assert (v["shared_sites"], v["changed_slots"], v["suffix_displaced"]) == (shared, slots, suffix)
                assert v["displaced_sites"] + shared == row["site_slots"]
                assert v["more"] + v["flat"] + v["fewer"] == len(selected)
            for table, den in (("net_sign", row["both"]), ("preferred_net_sign", row["both"]),
                               ("component_sign", row["targets"])):
                cells = row["survival"][table]
                assert sum(sum(col.values()) for col in cells.values()) == den
                name = "preferred_rival" if table == "preferred_net_sign" else "Y_X"
                fields = ({"gained": "extra_hits", "lost": "lost_hits"} if table == "component_sign"
                          else {s: s for s in ("more", "flat", "fewer")})
                for sign, field in fields.items():
                    assert sum(cells[sign].values()) == row["comparisons"]["old_"+name][field]
                    assert sum(v[sign] for v in cells.values()) == row["comparisons"][name][field]


@pytest.mark.parametrize("case", [
    "missing", "dtype", "sentinel", "partial", "prefix", "swap", "old", "tie", "old_direct", "direct_conflict",
    "old_prefix", "adjacency", "blocker", "rank", "natural", "crowd", "component_gap", "label_range",
    "d2", "duplicate", "bad_step", "winner",
])
def test_invalid_probe_or_force_is_rejected(case):
    d, a, t, labels, old = _example()
    if case == "missing":
        del d["step"]
    elif case == "dtype":
        d["prefer"] = d["prefer"].astype(int)
    elif case == "sentinel":
        t["forced"][5, 0, 0] = 0
    elif case == "partial":
        t["forced"][1, 0, 0] = -1
    elif case == "prefix":
        t["forced"][3, 0, 0] += 1
    elif case == "swap":
        t["forced"][3] = t["forced"][3, ::-1].copy()
    elif case == "old":
        old[0, 0] -= 1
    elif case == "tie":
        t["rank"][3] = [2, 2]
    elif case == "old_direct":
        old[0] = d["orig"][0]
        old[0, 0] = d["alt"][0]
    elif case == "direct_conflict":
        d["orig"][0, 1] = d["alt"][0]+1
    elif case == "old_prefix":
        old[3, 0] -= 1
    elif case == "adjacency":
        d["alt"][0] = old[0, 0] = d["orig"][0, 0]+2
    elif case == "blocker":
        t["first"][4, 0] = -1
    elif case == "rank":
        t["rank"][5, 1] = 2
    elif case == "natural":
        t["forced"][0, 0, 1] += 1
    elif case == "crowd":
        d["crowd"][2] = True
    elif case == "component_gap":
        labels[2][labels[2] == 1] = 2
    elif case == "label_range":
        labels[0, 100] = -2
    elif case == "d2":
        t["forced"][1, 1, 4] = t["forced"][1, 1, 5]+38
    elif case == "duplicate":
        t["forced"][1, 1, 4] = t["forced"][1, 1, 5]
    elif case == "bad_step":
        d["step"][0] = -1
    elif case == "winner":
        t["rank"][3] = [1, 2]
    with pytest.raises(ValueError):
        summarize(d, a, t, labels, old)
