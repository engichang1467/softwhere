"""The live cohort has different denominators from frozen slot survival."""

import pytest

from lookwhere.dense_live import COUNTERS
from lookwhere.dense_live_report import _SHADOW, _live, _shadow, verify_smoke


def _row(index):
    row = dict.fromkeys(COUNTERS, 0)
    row.update(index=index, price_s=0., audit_s=0., pixels=1000, active=0, task_ce=1., grad_norm=5.)
    if index % 8 == 0:
        row.update(attempts=32, accepted=18, active=18, both=17, neither=1, excluded=14,
                   conflict=14, legal=18, scored=18, frozen_accepted=18, fresh_accepted=18,
                   original_same_slot=18, original_same_map=18, original_anywhere=18,
                   original_eligible=18, alternative_eligible=18, both_eligible=18,
                   same_pair=18, same_pair_accepted=18, repriced_legal=18, repriced_accepted=18)
    if index == 0:
        shadow = dict.fromkeys(_SHADOW, 0)
        shadow.update(task_ce=1., task_pixels=1000, task_norm=3., live_replay_norm=4.,
                      live_exchange_norm=4., frozen_accepted=18, live_accepted=18,
                      state_unchanged=1, diagnostic_pixels=1200)
        row.update({"shadow_" + k: v for k, v in shadow.items()})
    return row


def test_task_only_and_smoke_use_different_gradient_checks():
    verify_smoke([_row(i) for i in range(10)])
    with pytest.raises(ValueError, match="Mismatched"):
        _shadow(_row(0), 0, 18, 1200)
    row = _row(0)
    row["grad_norm"] = 3.
    assert _shadow(row, 0, 18, 1200)["task_norm"] == 3.
    with pytest.raises(ValueError):
        verify_smoke([{**_row(i), "grad_norm": 3.} for i in range(10)])


@pytest.mark.parametrize("bad", [
    {"original_eligible": 16}, {"flips": 1}, {"no_neighbor": 2}, {"accepted": 10},
    {"repriced_exchange_flips": 19}, {"replay_flips": 19}, {"repriced_tie": 1},
    {"price_s": -2.}, {"audit_s": float("inf")}, {"same_pair_accepted": 19},
    {"original_same_map": 0}, {"attempts": 31}, {"fresh_accepted": 20},
])
def test_bad_denominators_are_rejected(bad):
    with pytest.raises(ValueError):
        _live({**_row(8), **bad}, 8, 18)


def test_lost_frozen_pairs_are_never_negative_examples():
    row = _row(8)
    row.update(frozen_accepted=31, fresh_accepted=17, original_same_slot=4,
               same_pair=2, same_pair_accepted=1, both_eligible=10,
               repriced_legal=6, repriced_accepted=5, repriced_conflict=4, repriced_tie=1,
               repriced_exchange_flips=2, repriced_replay_flips=3)
    observed = _live(row, 8, 31)
    assert observed["repriced_accepted"] == 5
    assert observed["accepted"] == 18


@pytest.mark.parametrize("bad", [
    {"shadow_task_pixels": 50}, {"shadow_task_norm": 40.}, {"shadow_frozen_reversals": 24},
    {"shadow_state_unchanged": 0}, {"shadow_diagnostic_pixels": 0}, {"shadow_extra": 1},
    {"shadow_live_replay_cosine": 1.5}, {"shadow_live_difference_norm": 1.},
])
def test_shadow_invariants(bad):
    with pytest.raises(ValueError):
        _shadow({**_row(0), **bad}, 0, 18, 1200, smoke=True)
