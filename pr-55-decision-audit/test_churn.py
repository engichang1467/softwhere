"""Synthetic PR55 step counts only. Exercise the public analyze interface."""

from copy import deepcopy
import json

import numpy as np
import pytest

from churn import analyze


ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")


def _initial(n):
    # A live reversal is possible even when no label has changed over time.
    flip = int(n > 0)
    return dict(attempts=32, accepted=n, excluded=32-n, no_neighbor=32-n, conflict=0,
                fallback=0, void=0, tie=0, legal=n, scored=n, changed=flip, changed_order=flip,
                exchange_only=flip, replay_only=0, robust=0, flips=flip, both=n-flip, neither=0,
                changed_sites=flip, changed_slots=flip, frozen_accepted=n, fresh_accepted=n,
                original_eligible=n, alternative_eligible=n, both_eligible=n,
                original_same_slot=n, alternative_same_slot=0, original_same_map=n,
                alternative_same_map=0, original_anywhere=n, alternative_anywhere=0,
                same_pair=n, same_pair_accepted=n, exchange_flips=0, replay_flips=0,
                repriced_conflict=0, repriced_legal=n, repriced_void=0, repriced_tie=0,
                repriced_accepted=n, repriced_exchange_flips=0, repriced_replay_flips=0)


def _drift():
    # Of 20 cached acceptances, 12 draws still accepted, but just 3 on the old pair.
    return dict(attempts=32, accepted=19, excluded=13, no_neighbor=3, conflict=9,
                fallback=0, void=0, tie=1, legal=20, scored=20, changed=6, changed_order=7,
                exchange_only=1, replay_only=2, robust=2, flips=3, both=10, neither=6,
                changed_sites=9, changed_slots=13, frozen_accepted=20, fresh_accepted=12,
                original_eligible=14, alternative_eligible=11, both_eligible=9,
                original_same_slot=7, alternative_same_slot=1, original_same_map=9,
                alternative_same_map=2, original_anywhere=11, alternative_anywhere=4,
                same_pair=4, same_pair_accepted=3, exchange_flips=1, replay_flips=0,
                repriced_conflict=2, repriced_legal=7, repriced_void=0, repriced_tie=1,
                repriced_accepted=6, repriced_exchange_flips=2, repriced_replay_flips=3)


def _inputs(empty=False):
    history = {arm: [] for arm in ARMS}
    frozen = []
    for i in range(568):
        n = 0 if empty or i % 8 else 20 if i else 24
        frozen.append(n)
        for arm in ARMS:
            row = dict(index=i, step_matches=32, active=0 if arm == "control" else n)
            if arm.startswith("live_"):
                if i % 8:
                    row.update(dict.fromkeys(_initial(0), 0))
                elif not empty and i and arm == "live_exchange":
                    row.update(_drift(), step_matches=10, active=19)
                else:
                    row.update(_initial(n))
            history[arm].append(row)
    return history, frozen


def test_exposure_schedule_trajectory_and_privacy():
    history, frozen = _inputs()
    history["live_replay"][8].update(unix=1234567890, hidden="private_marker")
    history["control"][0].update(shadow_data="private_marker")
    before = deepcopy(history)
    result = analyze(history, np.asarray(frozen, dtype=np.int64))
    assert before == history
    serialized = json.dumps(result, allow_nan=False)
    assert all(v not in serialized for v in ("private_marker", "1234567890", "unix", "shadow_data"))
    assert json.loads(serialized) == result
    bins = result["bins"]
    assert [(x["first_update"], x["last_update"], x["updates"], x["audits"], x["attempts"])
            for x in (b["exposure"] for b in bins)] == [
        (0, 0, 1, 1, 32), (1, 141, 141, 17, 544), (142, 283, 142, 18, 576),
        (284, 425, 142, 18, 576), (426, 567, 142, 17, 544)]
    overall, later = result["overall"], result["post_initial"]
    assert overall["exposure"]["images"] == 18176
    assert overall["exposure"]["attempts"] == 2272
    assert later["exposure"]["attempts"] == 2240
    assert overall["exposure"]["frozen_accepted"] == 1424
    assert later["exposure"]["frozen_accepted"] == 1400
    assert set(overall["slots"]) == set(ARMS)
    assert set(overall["live"]) == {"live_exchange", "live_replay"}
    assert later["slots"]["control"]["matched_pct"] == 100
    assert later["slots"]["live_exchange"]["matched"] == 497*32 + 70*10
    assert later["slots"]["live_exchange"]["scheduled_matched_pct"] == 31.25
    assert later["live"]["live_replay"]["natural"]["accepted_pct"] == 100
    assert later["live"]["live_exchange"]["natural"]["accepted_pct"] == 15
    # Pool counts. A simple mean of the five bin percentages is wrong.
    assert overall["live"]["live_exchange"]["natural"]["accepted_pct"] == pytest.approx(23400/1424)
    assert bins[0]["live"]["live_exchange"]["acceptance"]["reversals"] == 1
    assert bins[0]["live"]["live_exchange"]["signs"]["exchange"]["natural_flip_pct"] == 0
    for key in ("images", "attempts", "updates", "audits", "frozen_accepted"):
        assert sum(b["exposure"][key] for b in bins) == overall["exposure"][key]


def test_overlap_and_two_accounting_paths():
    live = analyze(*_inputs())["bins"][1]["live"]["live_exchange"]
    a = live["acceptance"]
    assert [a[k] for k in ("both", "frozen_only", "live_only", "neither")] == [17*i for i in (12, 8, 7, 5)]
    assert a["live_minus_frozen_pp"] == -3.125
    assert a["jaccard_pct"] == pytest.approx(1200/27)
    assert a["both_pct_frozen"] == 60 and a["both_pct_live"] == pytest.approx(1200/19)
    assert a["same_pair_pct_both"] == 25 and a["other_pair_accepted"] == 17*9
    assert a["reversal_pct_accepted"] == pytest.approx(300/19)
    assert a["reversal_pct_attempts"] == pytest.approx(300/32)
    assert sum(a["exclusions"].values()) == a["excluded"] == 17*13
    e = live["eligibility"]
    assert [e[k+"_pct"] for k in ("both", "original_only", "alternative_only", "neither")] == [45, 25, 10, 20]
    o, alt = (live["membership"][k] for k in ("original", "alternative"))
    assert [o[k+"_pct"] for k in ("same_slot", "other_slot_same_map", "other_map", "absent")] == [35, 10, 10, 45]
    assert (alt["same_slot_pct"], alt["same_map_pct"], alt["anywhere_pct"]) == (5, 10, 20)
    n = live["natural"]
    assert [n[k+"_pct"] for k in ("original_blocked", "eligible_off_slot", "changed_or_missing_alternative",
                                  "proposal_rejected", "accepted")] == [30, 35, 15, 5, 15]
    assert n["slot_given_original_eligible_pct"] == 50
    assert n["proposed_given_slot_pct"] == pytest.approx(400/7)
    assert n["accepted_given_proposed_pct"] == 75
    f = live["forced"]
    assert [f[k+"_pct"] for k in ("prefix_blocked", "suffix_conflict", "void", "tie", "accepted")] == [55, 10, 0, 5, 30]
    assert f["legal_given_both_pct"] == pytest.approx(700/9)
    assert f["accepted_given_legal_pct"] == pytest.approx(600/7)
    assert f["unresolved"] == 17*14


def test_conditional_flips_and_sensitivity():
    live = analyze(*_inputs())["post_initial"]["live"]["live_exchange"]
    ex, rp = (live["signs"][k] for k in ("exchange", "replay"))
    assert ex["natural_flips"] == 70 and ex["natural_flip_pct"] == pytest.approx(100/3)
    assert rp["natural_flips"] == 0 and rp["natural_flip_pct"] == 0
    assert ex["repriced_unchanged"] == 280 and rp["repriced_flips"] == 210
    assert ex["repriced_flip_pct"] == pytest.approx(200/6) and rp["repriced_flip_pct"] == 50
    assert ex["sensitivity_pct"]["legal"] == pytest.approx([200/7, 300/7])
    assert ex["sensitivity_pct"]["both_eligible"] == pytest.approx([200/9, 500/9])
    assert ex["sensitivity_pct"]["frozen"] == [10, 80]
    assert rp["sensitivity_pct"]["frozen"] == [15, 85]


def test_null_support_no_live_acceptances_and_unscored_pairs():
    history, frozen = _inputs(empty=True)
    result = analyze(history, frozen)
    row = result["overall"]["live"]["live_replay"]
    assert row["acceptance"]["live_pct"] == 0 and row["acceptance"]["jaccard_pct"] is None
    assert row["natural"]["accepted_pct"] is None
    assert row["signs"]["exchange"]["sensitivity_pct"]["frozen"] is None
    assert row["membership"]["original"]["anywhere_pct"] is None
    assert result["overall"]["slots"]["control"]["matched_pct"] == 100
    json.dumps(result, allow_nan=False)

    # Same slot and proposal survive. Both signs are lost to the deadband.
    frozen[8] = 2
    for arm in ("exchange", "replay"):
        history[arm][8]["active"] = 2
    for arm in ("live_exchange", "live_replay"):
        history[arm][8].update(no_neighbor=30, legal=2, tie=2, scored=2, frozen_accepted=2,
                               original_same_slot=2, original_same_map=2, original_anywhere=2,
                               original_eligible=2, alternative_eligible=2, both_eligible=2,
                               same_pair=2, repriced_legal=2, repriced_tie=2)
    live = analyze(history, frozen)["overall"]["live"]["live_exchange"]
    assert live["membership"]["original"]["anywhere_pct"] == 100
    assert live["natural"]["accepted_given_proposed_pct"] == 0
    assert live["acceptance"]["both_pct_live"] is None
    for signs in live["signs"].values():
        assert signs["natural_flip_pct"] is signs["repriced_flip_pct"] is None
        assert all(v == [0, 100] for v in signs["sensitivity_pct"].values())


@pytest.mark.parametrize("arm,i,edits", [
    ("control", 7, {"active": 1}), ("replay", 8, {"active": 0}),
    ("exchange", 567, {"index": 568}), ("control", 0, {"step_matches": 31}),
    ("live_exchange", 0, {"exchange_flips": 1}), ("live_replay", 1, {"repriced_tie": 1}),
    ("live_exchange", 8, {"attempts": 31}), ("live_exchange", 8, {"active": 20}),
    ("live_exchange", 8, {"fresh_accepted": 6}), ("live_exchange", 8, {"frozen_accepted": 19}),
    ("live_exchange", 8, {"fresh_accepted": 20}), ("live_exchange", 8, {"scored": 18}),
    ("live_exchange", 8, {"both_eligible": 4, "repriced_conflict": 0, "repriced_legal": 4,
                          "repriced_accepted": 3}),
    ("live_exchange", 8, {"original_same_map": 6}), ("live_exchange", 8, {"original_anywhere": 17}),
    ("live_exchange", 8, {"alternative_same_slot": 4}), ("live_exchange", 8, {"step_matches": 6}),
    ("live_exchange", 8, {"same_pair": 8}), ("live_exchange", 8, {"repriced_legal": 8}),
    ("live_exchange", 8, {"repriced_tie": 0}), ("live_exchange", 8, {"repriced_exchange_flips": 7}),
    ("live_exchange", 8, {"replay_flips": 4}), ("live_exchange", 8, {"conflict": False}),
    ("live_exchange", 8, {"changed": 1.0}), ("live_exchange", 8, {"repriced_void": -1}),
])
def test_invalid_counts_fail_closed(arm, i, edits):
    history, frozen = _inputs()
    history[arm][i].update(edits)
    with pytest.raises(ValueError):
        analyze(history, frozen)


def test_require_full_unmodified_counter_support():
    history, frozen = _inputs()
    for invalid in (frozen[:-1], [24, 1] + frozen[2:]):
        with pytest.raises(ValueError):
            analyze(history, invalid)
    with pytest.raises(ValueError):
        analyze({**history, "control": history["control"][:-1]}, frozen)
    del history["live_replay"][8]["fresh_accepted"]
    with pytest.raises(ValueError):
        analyze(history, frozen)


def test_sparse_boundary_cadence_pools_signs_by_comparable_count():
    history, frozen = _inputs(empty=True)
    for index, n in [(136, 1), (144, 3), (280, 6), (288, 4), (424, 8), (432, 5), (560, 7)]:
        frozen[index] = n
        for arm in ARMS[1:]:
            history[arm][index]["active"] = n
            if arm.startswith("live_"):
                history[arm][index].update(_initial(n), exchange_flips=1, repriced_exchange_flips=1)
    t = analyze(history, frozen)
    assert [b["exposure"]["frozen_accepted"] for b in t["bins"]] == [0, 1, 9, 12, 12]
    arm = t["overall"]["live"]["live_exchange"]
    rate = 100 * 7 / 34
    assert arm["signs"]["exchange"]["natural_flip_pct"] == pytest.approx(rate)
    assert arm["signs"]["exchange"]["sensitivity_pct"]["frozen"] == pytest.approx([rate, rate])
    assert arm["signs"]["replay"]["repriced_flip_pct"] == 0


def test_blocked_by_prefix_despite_native_membership():
    history, frozen = _inputs(empty=True)
    frozen[8] = 12
    for arm in ("exchange", "replay"):
        history[arm][8]["active"] = 12
    for arm in ("live_exchange", "live_replay"):
        # Five old originals were already picked earlier in the prefix.
        history[arm][8].update(active=20, step_matches=20, frozen_accepted=12, original_anywhere=5,
                               accepted=20, both=20, scored=20, legal=20, excluded=12, no_neighbor=12)
    panel = analyze(history, frozen)["post_initial"]["live"]["live_exchange"]
    assert panel["acceptance"]["jaccard_pct"] == 0
    assert panel["membership"]["original"]["anywhere"] == 5
    assert panel["eligibility"]["neither_pct"] == panel["forced"]["prefix_blocked_pct"] == 100
    assert panel["natural"]["slot_given_original_eligible_pct"] is None
    assert panel["signs"]["replay"]["sensitivity_pct"] == {
        "frozen": [0, 100], "both_eligible": None, "legal": None,
    }


@pytest.mark.parametrize("branch", ["exchange", "replay"])
@pytest.mark.parametrize("forced", [0, 1, 4, 5])
def test_branch_flip_inclusion_checked_per_update(branch, forced):
    # Three accepted repeats, one flip. Three more accepted repricings
    # may add zero through three flips, never lose the shared one.
    history, frozen = _inputs()
    row = history["live_exchange"][8]
    row[branch + "_flips"] = 1
    row["repriced_" + branch + "_flips"] = forced
    if forced in (0, 5):
        # Cancel the invalid difference at update 16. Totals alone pass.
        other = history["live_exchange"][16]
        other[branch + "_flips"] = 1
        other["repriced_" + branch + "_flips"] = 5 - forced
        with pytest.raises(ValueError, match=f"Unmatched {branch} flips"):
            analyze(history, frozen)
    else:
        panel = analyze(history, frozen)["post_initial"]["live"]["live_exchange"]
        assert panel["natural"]["accepted"] == 70 * 3
        assert panel["forced"]["accepted"] == 70 * 6
        expected = 2 if branch == "exchange" else 3
        assert panel["signs"][branch]["repriced_flips"] == 69 * expected + forced


@pytest.mark.parametrize("edits,reason", [
    (dict(no_neighbor=2, fallback=1), "fallback"),
    (dict(repriced_tie=0, repriced_void=1), "repriced void"),
    (dict(changed=1), "geometry"),
    (dict(changed=2, changed_order=2), "geometry"),
    (dict(repriced_accepted=2, repriced_tie=5, repriced_replay_flips=1), "repricing"),
    (dict(same_pair=7), "repricing"),
])
def test_balanced_counts_still_require_forward_consistency(edits, reason):
    history, frozen = _inputs()
    history["live_exchange"][8].update(edits)
    with pytest.raises(ValueError, match=reason):
        analyze(history, frozen)


def test_identical_accepted_support_requires_identical_branch_flip_counts():
    history, frozen = _inputs()
    for i in range(8, 568, 8):
        row = history["live_exchange"][i]
        # Fresh attempts also include images outside the frozen cohort.
        # Order-only reversals are permitted when they are not robust.
        row.update(void=1, legal=21, conflict=8, changed=0, changed_sites=0,
                   changed_slots=14, robust=0, repriced_tie=4, repriced_accepted=3,
                   repriced_exchange_flips=1, repriced_replay_flips=0)
    arm = analyze(history, frozen)["post_initial"]["live"]["live_exchange"]
    assert arm["acceptance"]["exclusions"]["void"] == 70
    assert arm["acceptance"]["reversals"] == 210
    assert arm["forced"]["void"] == 0
    assert arm["forced"]["accepted"] == arm["natural"]["accepted"] == 210
    for branch in arm["signs"].values():
        assert branch["natural_flips"] == branch["repriced_flips"]
    history["live_exchange"][8]["repriced_replay_flips"] = 1
    with pytest.raises(ValueError, match="Unmatched replay flips"):
        analyze(history, frozen)
