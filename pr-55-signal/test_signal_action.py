"""Synthetic attribution checks. No saved probes, selectors or observations."""

import copy
import json

import numpy as np
import pytest

from signal_action import evaluate


SAFE = np.array([37 * y + x for y in range(0, 14, 2) for x in range(0, 37, 2)])
X = 20 * 37 + 20
Y = X + 1


def _scores(rows):
    scores = np.full((len(rows), 4, 1369), -100., dtype=np.float32)
    for i, row in enumerate(rows):
        for j, site in enumerate(row):
            scores[i, j // 18, site] = 100 - j
    return scores


def panel(n=1, t=19):
    original = np.tile(SAFE[:72], (n, 1))
    original[:, t] = X
    layouts = np.repeat(original[:, None, :], 3, axis=1)
    layouts[:, 1:, t] = Y
    layouts[:, 2, -1] = SAFE[90]
    P = dict(ok=np.ones(n, bool), robust=np.ones(n, bool), sites=layouts,
             step=np.full(n, t, dtype=np.int32), gain=np.tile([.2, -.3], (n, 1)))
    return P, _scores(original), original, np.ones(n, bool)


def test_score_agreement_through_reachability_and_action():
    P, _, rows, crowded = panel(6)
    # 0 strict match, 1 strict mismatch, 2 and 3 tied scores (X wins),
    # 4 and 5 a third site wins, with Y selected later only in row 4.
    rows[1, 19] = Y
    rows[4:, 19] = SAFE[19]
    rows[4, 20] = Y
    scores = _scores(rows)
    scores[2:4, 1, Y] = scores[2:4, 1, X]
    scores[5, 1, X] = -99
    P["gain"][3:] *= -1
    crowded[:] = [False, False, True, False, True, True]
    result = evaluate(P, scores, rows, crowded)
    assert set(result) == {"robust", "robust_crowded"}
    a, c = result["robust"], result["robust_crowded"]
    assert a["n"] == 6 and c["n"] == 3
    assert a["preference"] == dict(original=3, alternative=3)
    assert a["score"] == dict(original=2, alternative=2, match=2, mismatch=2, tie=2)
    assert a["anywhere"] == a["same_map"] == dict(
        original=3, alternative=2, neither=1, both=0, match=3, mismatch=2)
    assert a["at_step"] == dict(original=3, alternative=1, neither=2, both=0, match=2, mismatch=2)
    assert a["reachable"]["both"] == 6
    assert a["decision"] == dict(
        score_match=2, score_mismatch=2, score_tie=2, pair=4, other=2,
        original=3, alternative=1, match=2, mismatch=2,
        strict_match=1, strict_mismatch=1, tie_match=1, tie_mismatch=1)
    assert c["score"] == dict(original=1, alternative=1, match=1, mismatch=1, tie=1)
    assert c["decision"]["other"] == 2 and c["decision"]["tie_match"] == 1
    assert c["decision"]["strict_match"] == 0
    assert c["same_map"]["match"] == 2 and c["at_step"]["match"] == 1


def test_fitted_prefix_order_set_one_sided_blocks_prior_pick_and_later_map():
    P, _, rows, crowded = panel(7)
    rows[1, [0, 1]] = rows[1, [1, 0]]
    rows[2, 0], rows[2, 19] = X - 1, Y  # X blocked, Y at distance two.
    rows[3, 0] = Y + 1  # Only X remains eligible.
    rows[4:, 19] = SAFE[19]
    rows[4, 0] = X  # Both blocked by an earlier pick of X.
    rows[5, 0] = X + 37  # Both blocked without either being chosen.
    rows[6, 0], rows[6, 36] = SAFE[95], Y  # Eligible at step, chosen on a later map.
    scores = _scores(rows)
    scores[2, 1, X] = 220  # Higher original owner score for the unavailable site.
    scores[4, 1, Y] = 155  # Even an earlier map selecting X cannot change the owner.
    out = evaluate(P, scores, rows, crowded)["robust"]
    assert out["prefix"] == dict(ordered=1, set=2, set_only=1, changed_set=5)
    assert out["reachable"] == dict(both=3, original_only=1, alternative_only=1, neither=2)
    assert out["anywhere"] == dict(original=4, alternative=2, neither=1, both=0, match=4, mismatch=2)
    assert out["same_map"] == out["at_step"] == dict(
        original=3, alternative=1, neither=3, both=0, match=3, mismatch=1)
    assert out["decision"]["pair"] == 2 and out["decision"]["other"] == 1
    assert out["decision"]["match"] == out["decision"]["strict_match"] == 2
    assert out["score"] == dict(original=4, alternative=1, match=4, mismatch=1, tie=2)


@pytest.mark.parametrize("t", [0, 17, 18, 35, 36, 53, 54, 70])
def test_original_map_ownership_and_single_ulp_score_difference(t):
    P, scores, rows, crowded = panel(1, t)
    owner = t // 18
    for other in set(range(4)) - {owner}:
        scores[0, other, X], scores[0, other, Y] = -4., -3.
    scores[0, owner, Y] = np.nextafter(scores[0, owner, X], np.float32(-np.inf))
    out = evaluate(P, scores, rows.astype(np.int32), crowded)["robust"]
    assert out["prefix"]["ordered"] == out["reachable"]["both"] == 1
    assert out["score"]["match"] == out["decision"]["strict_match"] == 1


def test_signed_zero_tie_goes_to_lower_id_even_when_that_is_the_alternative():
    P, scores, rows, crowded = panel(1, 0)
    P["sites"][0, 0, 0] = Y
    P["sites"][0, 1:, 0] = X
    P["gain"] *= -1
    scores[0, 0] -= 100
    scores[0, 0, X], scores[0, 0, Y] = -0., 0.
    r = evaluate(P, scores, rows, crowded)["robust"]
    assert r["score"]["tie"] == r["decision"]["tie_match"] == 1
    assert r["decision"]["alternative"] == 1 and r["score"]["match"] == 0
    rows[0, 0] = Y
    with pytest.raises(ValueError, match="ranking"):
        evaluate(P, scores, rows, crowded)


def test_panel_is_fixed_nonrobust_or_skipped_excluded_and_no_private_output():
    P, scores, rows, crowded = panel(5)
    P["robust"][1:] = False
    P["gain"][1] = [-1e-6, 1e-6]
    P["gain"][2] = [1e-4, -.1]
    # Row 3 passes the numeric screen but lacks FP64 confirmation.
    P["ok"][4] = False
    P["gain"][4] = 0
    P["sites"][4, 1:] = P["sites"][4, 0]
    crowded[0] = False
    P["private"] = "NEVER EMIT"
    inputs = [scores, rows, crowded] + [v for v in P.values() if isinstance(v, np.ndarray)]
    before = copy.deepcopy(inputs)
    for a in inputs:
        a.flags.writeable = False
    report = evaluate(P, scores, rows, crowded)
    for a, b in zip(inputs, before, strict=True):
        np.testing.assert_array_equal(a, b)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert "private" not in str(report) and "NEVER EMIT" not in str(report)
    assert report["robust"]["n"] == 1

    def counts(item, empty):
        if isinstance(item, dict):
            for value in item.values():
                counts(value, empty)
        else:
            assert type(item) is int and (item == 0 if empty else 0 <= item <= 1)
    counts(report["robust_crowded"], True)
    counts(report["robust"], False)


def test_no_confirmed_reversals_returns_full_zero_schema():
    P, scores, rows, crowded = panel()
    P["robust"][:] = False
    empty = evaluate(P, scores, rows, crowded)
    assert empty == evaluate(*panel(0))
    assert empty["robust"]["decision"]["other"] == empty["robust_crowded"]["n"] == 0


@pytest.mark.parametrize("bad", [
    "margin", "weak", "direction", "nan", "same_suffix", "order_only", "skipped",
    "unconfirmed_skip_gain", "unconfirmed_skip_layout", "broken_prefix", "exchange_suffix",
    "wrong_forced_site", "distant", "d2", "both_selected", "invalid_step",
    "score_inf", "ranking", "range", "mask_dtype", "gain_dtype", "score_dtype",
    "float_site", "rank_shape", "crowded_dtype", "wrong_count", "missing"
])
def test_invalid_inputs_fail_closed(bad):
    P, scores, rows, crowded = panel()
    fixed = P["sites"]
    if bad == "margin":
        P["gain"][0, 1] = -1e-4
    elif bad == "weak":
        P["gain"][0, 0] = 1e-6
    elif bad == "direction":
        P["gain"][0, 1] = .3
    elif bad == "nan":
        P["gain"][0, 0] = np.nan
    elif bad == "same_suffix":
        fixed[0, 2] = fixed[0, 1]
    elif bad == "order_only":
        fixed[0, 2] = fixed[0, 1]
        fixed[0, 2, -2:] = fixed[0, 1, -2:][::-1]
    elif bad == "skipped":
        P["ok"][0] = False
        fixed[0, 1:] = fixed[0, 0]
        P["gain"][:] = 0
    elif bad.startswith("unconfirmed_skip"):
        P["ok"][0] = P["robust"][0] = False
        if bad.endswith("gain"):
            fixed[0, 1:] = fixed[0, 0]
        else:
            P["gain"][:] = 0
    elif bad == "broken_prefix":
        fixed[0, 2, 0] = SAFE[99]
    elif bad == "exchange_suffix":
        fixed[0, 1, 36] = SAFE[99]
    elif bad == "wrong_forced_site":
        fixed[0, 2, 19] = X
    elif bad == "distant":
        fixed[0, 1:, 19] = X + 2
    elif bad == "d2":
        fixed[0, 2, -1] = X
    elif bad == "both_selected":
        rows[0, 0] = Y
    elif bad == "invalid_step":
        P["step"][0] = 72
    elif bad == "score_inf":
        scores[0, -1, -1] = np.inf
    elif bad == "ranking":
        scores[0, 1, Y] = 90
    elif bad == "range":
        rows[0, 19] = -1
    elif bad == "mask_dtype":
        P["ok"] = P["ok"].astype(np.uint8)
    elif bad == "gain_dtype":
        P["gain"] = P["gain"].astype(np.float32)
    elif bad == "score_dtype":
        scores = scores.astype(np.float64)
    elif bad == "float_site":
        P["sites"] = fixed.astype(float)
    elif bad == "rank_shape":
        P["sites"] = fixed[0]
    elif bad == "crowded_dtype":
        crowded = crowded.astype(np.int32)
    elif bad == "wrong_count":
        scores = scores[:0]
    elif bad == "missing":
        del P["step"]
    with pytest.raises(ValueError):
        evaluate(P, scores, rows, crowded)
