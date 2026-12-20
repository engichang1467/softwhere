"""Independent synthetic checks for the saved-decision spatial accounting."""

import json

import numpy as np
import pytest

from signal_space import measure


_FREE = np.array([37*r+c for r in range(14, 37, 2) for c in range(0, 37, 2)])


def _inputs(n=1, step=0):
    sites = np.tile(_FREE[:72], (n, 3, 1))
    slots = np.broadcast_to(step, (n,)).copy()
    sites[np.arange(n), 0, slots] = 0
    sites[np.arange(n), 1, slots] = 1
    sites[np.arange(n), 2, slots] = 1
    p = dict(sites=sites, step=slots, gain=np.zeros((n, 2), dtype=np.float64),
             ok=np.ones(n, dtype=bool), robust=np.zeros(n, dtype=bool))
    labels = np.full((n, 1369), -1, dtype=np.int16)
    for c in range(6):
        labels[:, 74*(c+1):74*(c+1)+3] = c
    return p, labels


def _hits(p, labels):
    return np.array([[len(set(row[sites].tolist()) - {-1}) for sites in triple]
                     for triple, row in zip(p["sites"], labels, strict=True)])


def _complex():
    p, labels = _inputs()
    labels.fill(-1)
    labels[0, [0, 37, 74]] = 0
    labels[0, [1, 38, 75]] = 1
    for c in range(2, 7):
        labels[0, 74*c:74*c+3] = c
    p["sites"][0, :2, 1:4] = [148, 222, 296]
    p["sites"][0, 2, 1:4] = [74, 222, 370]
    p["gain"][0] = [.002, -.001]
    p["robust"][0] = True
    return p, labels


def test_balanced_churn_and_suffix_recovery():
    p, labels = _complex()
    changes, counts = measure(p, labels, np.array([4]))
    assert changes.dtype == np.int64 and changes.tolist() == [[0, 0]]
    json.dumps(counts, allow_nan=False)
    row = counts["crowded_ok"]
    assert row == counts["crowded_robust"]
    assert row["images"] == row["ce_reversals"] == 1 and row["targets"] == 7
    assert row["original_hits"] == row["exchange_hits"] == row["replay_hits"] == 4
    assert row["component_patterns"] == {
        "000": 1, "001": 1, "010": 0, "011": 1, "100": 0, "101": 1, "110": 2, "111": 1}
    for name, n in (("exchange_original", 1), ("replay_exchange", 2), ("replay_original", 2)):
        s = row[name]
        assert s["changed_orders"] == s["changed_site_sets"] == s["changed_hit_sets"] == 1
        assert s["balanced_turnover"] == s["flat"] == 1 and s["net_hits"] == 0
        assert s["extra_hits"] == s["lost_hits"] == n
        assert s["joint_hits"] == 4 - n
    assert row["replay_exchange"]["changed_slots"] == 2
    assert all(x["flat_only"] == 1 for x in row["agreement"].values())


def test_both_directions_and_cross_preference_on_nonflat_counts():
    p, labels = _inputs(3)
    labels[:, [0, 37, 74]] = 0
    p["sites"][:, 2, 1:3] = [148, 222]
    p["gain"][:] = [[-.005, .003], [.005, -.003], [-.005, .003]]
    # The last raw reversal has no FP64 confirmation in this fixture.
    p["robust"][:2] = True
    changes, counts = measure(p, labels, np.ones(3, dtype=np.int64))
    assert changes.tolist() == [[-1, 1]] * 3
    assert counts["crowded_ok"]["ce_reversals"] == 3
    assert counts["crowded_ok"]["component_patterns"]["100"] == 3
    assert counts["crowded_robust"]["images"] == 2
    agreement = counts["crowded_ok"]["agreement"]
    assert agreement["exchange_ce_exchange_hits"]["agree"] == 2
    assert agreement["replay_ce_replay_hits"]["agree"] == 2
    assert agreement["exchange_ce_replay_hits"]["conflict"] == 2
    assert agreement["exchange_ce_replay_hits"]["cells"] == [[0, 0, 2], [0, 0, 0], [0, 0, 1]]


def test_every_cell_of_sign_table_and_inclusive_deadband_at_last_slot():
    p, labels = _inputs(9, step=71)
    labels[::3, [0, 37, 74]] = 0
    labels[2::3, [1, 38, 75]] = 0
    larger = np.nextafter(1e-6, np.inf)
    p["gain"][:] = np.array([-larger]*3 + [-1e-6, 0., 1e-6] + [larger]*3)[:, None]
    changes, counts = measure(p, labels, _hits(p, labels)[:, 0])
    assert changes.tolist() == [[-1, -1], [0, 0], [1, 1]] * 3
    assert counts["crowded_robust"]["images"] == 0
    assert counts["crowded_ok"]["replay_exchange"]["changed_orders"] == 0
    for s in counts["crowded_ok"]["agreement"].values():
        assert s == dict(agree=2, conflict=2, flat_only=2, tie_only=2, tie_and_flat=1,
                         decisive=4, ce_tie=3, hit_flat=3, cells=[[1, 1, 1]] * 3)


def test_non_crowded_rows_remain_aligned_exclusions_do_not_enter_tables():
    p, labels = _inputs(4, [0, 1, 70, 71])
    labels[:, [0, 37, 74]] = 0
    labels[1, labels[1] == 5] = -1
    labels[2, :] = -1
    p["ok"][3] = False
    p["sites"][3, 1:] = p["sites"][3, 0]
    changes, counts = measure(p, labels, np.array([1, 1, 0, 1]))
    assert changes.tolist() == [[-1, -1], [-1, -1], [0, 0], [0, 0]]
    assert counts["crowded_ok"]["images"] == counts["crowded_ok"]["original_hits"] == 1
    assert counts["crowded_ok"]["targets"] == 6
    assert counts["crowded_ok"]["agreement"]["exchange_ce_replay_hits"]["tie_only"] == 1
    assert counts["crowded_robust"]["targets"] == 0


def test_duplicate_visits_and_order_only_do_not_count_as_turnover():
    p, labels = _inputs()
    labels[0, [0, 37, 74]] = 0
    labels[0, [1, 38, 75]] = 1
    # Repeated visits retain the original and already cover the replacement.
    p["sites"][0, :, 1:3] = [74, 148]
    p["sites"][0, 2, 1:3] = [148, 74]
    p["gain"][0] = [0., .001]
    changes, counts = measure(p, labels, np.array([2]))
    assert not changes.any()
    row = counts["crowded_ok"]
    assert row["exchange_original"]["changed_site_sets"] == 1
    assert row["exchange_original"]["changed_hit_sets"] == 0
    assert row["replay_exchange"]["order_only"] == 1
    assert row["replay_exchange"]["changed_site_sets"] == 0
    assert row["agreement"]["exchange_ce_replay_hits"]["tie_and_flat"] == 1
    assert row["agreement"]["replay_ce_replay_hits"]["flat_only"] == 1


def test_empty_component_support_and_all_skipped_are_json_safe():
    p, labels = _inputs(2)
    labels.fill(-1)
    p["ok"][:] = False
    p["sites"][:, 1:] = p["sites"][:, :1]
    changes, counts = measure(p, labels, np.zeros(2, dtype=np.int32))
    assert not changes.any()
    for panel in counts.values():
        assert panel["images"] == panel["targets"] == 0
        assert panel["agreement"]["replay_ce_replay_hits"]["cells"] == [[0]*3]*3
    json.dumps(counts, allow_nan=False)


@pytest.mark.parametrize("fault", [
    "prefix", "wrong_forced", "exchange_suffix", "wrap", "duplicate", "spacing", "negative", "range",
    "step", "step_type", "mask_type", "gain_type", "gain_shape", "nan", "threshold", "equal_signs",
    "frozen", "gap", "negative_label", "skipped_gain", "skipped_layout", "skipped_robust",
    "equal_layout_loss", "robust_order_only", "robust_type", "site_type", "site_width",
])
def test_bad_panel_fails_closed(fault):
    p, labels = _complex()
    sites = p["sites"]
    frozen = np.array([4])
    if fault == "prefix":
        sites[0, :, [0, 2]] = sites[0, :, [2, 0]]
        p["step"][0] = 2
        sites[0, 2, 0] = 444
    elif fault == "wrong_forced":
        sites[0, 2, 0] = 37
    elif fault == "exchange_suffix":
        sites[0, 1, 1] = 444
    elif fault == "wrap":
        sites[0, :, 0] = [36, 37, 37]
    elif fault == "duplicate":
        sites[0, 2, -1] = 1
    elif fault == "spacing":
        sites[0, 2, 1] = 39
    elif fault == "negative":
        sites[0, 2, 1] = -1
    elif fault == "range":
        sites[0, 2, 1] = 1369
    elif fault == "step":
        p["step"][0] = 72
    elif fault == "step_type":
        p["step"] = p["step"].astype(float)
    elif fault == "mask_type":
        p["ok"] = p["ok"].astype(int)
    elif fault == "gain_type":
        p["gain"] = p["gain"].astype(np.float32)
    elif fault == "gain_shape":
        p["gain"] = p["gain"].T
    elif fault == "nan":
        p["gain"][0, 1] = np.nan
    elif fault == "threshold":
        p["gain"][0, 1] = -1e-4
    elif fault == "equal_signs":
        p["gain"][0, 1] = .001
    elif fault == "frozen":
        frozen[0] = 3
    elif fault == "gap":
        labels[labels == 2] = -1
    elif fault == "negative_label":
        labels[0, -1] = -2
    elif fault.startswith("skipped"):
        p["ok"][0] = False
        p["robust"][0] = fault == "skipped_robust"
        if fault != "skipped_gain":
            p["gain"].fill(0.)
        if fault != "skipped_layout":
            sites[:, 1:] = sites[:, :1]
    elif fault == "equal_layout_loss":
        sites[0, 2] = sites[0, 1]
        p["robust"][0] = False
    elif fault == "robust_order_only":
        sites[0, 2] = sites[0, 1]
        sites[0, 2, [1, 2]] = sites[0, 1, [2, 1]]
    elif fault == "robust_type":
        p["robust"] = p["robust"].astype(float)
    elif fault == "site_type":
        p["sites"] = sites.astype(float)
    elif fault == "site_width":
        p["sites"] = sites[:, :, :-1]
    with pytest.raises(ValueError):
        measure(p, labels, frozen)


def test_randomized_sets_match_all_counts_on_dependent_and_repeated_rows():
    rng = np.random.default_rng(42055)
    n = 137
    p, labels = _inputs(n, rng.integers(0, 72, n))
    labels.fill(-1)
    pool = np.array([37*y+x for y in range(4, 37, 2) for x in range(0, 37, 2)])
    p["ok"][::8] = False
    p["gain"][:] = rng.choice([-.002, -1e-6, 0., 1e-6, .003], size=(n, 2))
    for i, t in enumerate(p["step"]):
        sites = p["sites"][i]
        order = rng.permutation(pool)
        sites[:] = order[:72]
        sites[:, t] = 0
        if p["ok"][i]:
            sites[1:, t] = 1
            sites[2, t+1:] = order[72:72+71-t]
            if t == 71:
                p["gain"][i, 1] = p["gain"][i, 0]
            u, v = p["gain"][i]
            p["robust"][i] = min(abs(u), abs(v)) > 1e-4 and u*v < 0 and i % 3 != 0
        else:
            p["gain"][i] = 0
        for c in range(i % 26):
            if c == 0:
                labels[i, [i % 2, 37+i % 2, 74+i % 2]] = c
            else:
                x = (c+3)*37 + rng.integers(0, 25)
                labels[i, x:x+12] = c
    hits = _hits(p, labels)
    for arr in (*p.values(), labels, hits):
        arr.flags.writeable = False
    change, counts = measure(p, labels, hits[:, 0])
    np.testing.assert_array_equal(change, hits[:, 1:] - hits[:, :1])
    for panel, keep in (("crowded_ok", p["ok"]), ("crowded_robust", p["robust"])):
        row = counts[panel]
        selected = [i for i in range(n) if keep[i] and i % 26 >= 6]
        assert row["images"] == len(selected) > 0
        sets = [[set(labels[i, ids].tolist()) - {-1} for ids in p["sites"][i]] for i in selected]
        for name, a, b in (("exchange_original", 1, 0), ("replay_original", 2, 0), ("replay_exchange", 2, 1)):
            group = row[name]
            assert group["extra_hits"] == sum(len(s[a] - s[b]) for s in sets)
            assert group["lost_hits"] == sum(len(s[b] - s[a]) for s in sets)
            assert group["joint_hits"] == sum(len(s[b] & s[a]) for s in sets)
            assert group["changed_hit_sets"] == sum(s[b] != s[a] for s in sets)
            assert group["balanced_turnover"] == sum(s[b] != s[a] and len(s[b]) == len(s[a]) for s in sets)
            assert group["changed_site_sets"] == sum(
                set(p["sites"][i, a]) != set(p["sites"][i, b]) for i in selected)
        for name, a, b in (("exchange_ce_exchange_hits", 0, 1), ("replay_ce_replay_hits", 1, 2),
                           ("exchange_ce_replay_hits", 0, 2)):
            table = [[0]*3 for _ in range(3)]
            for i, seen in zip(selected, sets, strict=True):
                gain = p["gain"][i, a]
                delta = len(seen[b]) - len(seen[0])
                table[0 if gain < -1e-6 else 2 if gain > 1e-6 else 1][1 + (delta > 0) - (delta < 0)] += 1
            assert row["agreement"][name]["cells"] == table
    json.dumps(counts, allow_nan=False)
