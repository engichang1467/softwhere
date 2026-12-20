"""Post hoc PR55 decision churn for one seed. Pure arithmetic on verified fit logs.

Call analyze(history, active["primary"]) before dense_live_report.diagnostics
removes live counters. Never pool arms or seeds. Each bin contains different
fit images observed pre-update, not repeat visits to the same decisions.
The two live heads follow different trajectories. No causal, matched-outcome
or fresh-versus-frozen conditional flip comparison is identified by these logs.

Output has bins (inclusive update bounds), overall and post_initial. Per window

* exposure counts all updates and the every-eighth-update audit separately.
  slots uses every frozen draw, regardless of acceptance, for all five arms.
  scheduled_* restricts that same statistic to the audited batches.
* live[arm].acceptance compares old vs new acceptance on the scheduled draws.
  'both' means the same draw, possibly a different pair. live_minus_frozen_pp
  is positive for more live acceptances. Reversals compare two branches on
  the CURRENT draw. They differ from changes of sign relative to the old label.
* membership, eligibility, natural and forced use ALL frozen acceptances,
  including live rejections. Unqualified percentages there divide by that
  frozen count. Eligibility means unblocked by the current prefix, not a
  matching prefix. Membership uses the natural layout, never the forced one.
* natural follows the original slot, then the ordered proposal before suffix
  rejection, then joint acceptance. forced instead requires both old sites
  prefix-eligible, forces the old original, completes the new suffix, and tests
  the old alternative against it. Natural acceptances are included
  in forced acceptances. Never add the two counts.
* signs[branch] compares that branch's frozen sign to its own current sign on
  the same ordered pair. Positive original minus branch CE favors replacement.
  Natural and forced denominators are natural.accepted and forced.accepted.
  Sensitivity endpoints assign every unavailable binary sign unchanged or
  flipped, including deadband ties. These are hypothetical completions, not
  observed signs, inferential intervals or identified effects of ineligibility.

On an identical live proposal, dense_live_survival._force reconstructs
the same ordered layouts as dense_live.price. Both use the same pre-update
scores, batch size eight, row position and per-image CE. We require stable
acceptance and signs across these separate forwards. Other batch rows may
differ. Aggregate checks can flag inconsistencies, but cannot prove per-row
BF16 reproducibility or rule out offsetting changes near the 1e-6 deadband.

All rates use pooled counts, in percent. Undefined rates and bounds are None.
No changes to the registered decision. No per-observation outputs.
"""

from collections.abc import Mapping
from numbers import Integral


_ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
_LIVE = _ARMS[3:]
_BRANCHES = ("exchange", "replay")
_STEPS, _BATCH, _PERIOD = 568, 32, 8
_BINS = ((0, 0), (1, 141), (142, 283), (284, 425), (426, 567))
_REJECTIONS = ("no_neighbor", "conflict", "void", "fallback", "tie")
# Explicit allowlist from dense_live.step and dense_live_survival.audit.
_FIELDS = (
    "attempts accepted excluded legal scored no_neighbor conflict void fallback tie "
    "flips exchange_only replay_only both neither robust changed changed_order changed_slots changed_sites "
    "frozen_accepted fresh_accepted original_eligible alternative_eligible both_eligible "
    "original_same_slot original_same_map original_anywhere alternative_same_slot "
    "alternative_same_map alternative_anywhere same_pair same_pair_accepted exchange_flips replay_flips "
    "repriced_conflict repriced_legal repriced_void repriced_tie repriced_accepted "
    "repriced_exchange_flips repriced_replay_flips"
).split()


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _count(x, limit=_BATCH):
    _check(isinstance(x, Integral) and not isinstance(x, bool) and 0 <= x <= limit,
           "Expected an in-range integer count")
    return int(x)


def _pct(n, d):
    return 100 * n / d if d else None


def _shares(total, **counts):
    """Suffix _pct always refers to total within this call."""
    return {**counts, **{k + "_pct": _pct(n, total) for k, n in counts.items()}}


def _live_counts(row, i, frozen, active, matched):
    c = {k: _count(row.get(k), _BATCH * (72 if k in ("changed_slots", "changed_sites") else 1))
         for k in _FIELDS}
    if i % _PERIOD:
        _check(not active and not any(c.values()), "Live counts outside schedule")
        return c
    _check(c["attempts"] == _BATCH == active + c["excluded"] and c["accepted"] == active
           and c["excluded"] == sum(c[k] for k in _REJECTIONS)
           and c["legal"] == c["scored"] + c["void"] and c["scored"] == active + c["tie"]
           and c["robust"] <= c["flips"] == c["exchange_only"] + c["replay_only"]
           and active == c["flips"] + c["both"] + c["neither"]
           and c["changed"] <= c["changed_order"] <= c["legal"]
           and c["changed"] <= c["changed_sites"] <= c["changed_slots"]
           and c["changed_order"] <= c["changed_slots"], "Inconsistent live decisions")
    # K72 cannot exhaust 1,369 sites with 71 D2 footprints of at most 9.
    # Frozen acceptance already established positive valid-pixel support.
    _check(not c["fallback"] and not c["repriced_void"], "Unexpected fallback or repriced void")
    _check(c["robust"] <= c["changed"] and c["flips"] <= c["changed_order"],
           "Reversals exceed supporting geometry")
    joint, pair, same = c["fresh_accepted"], c["same_pair"], c["same_pair_accepted"]
    _check(c["frozen_accepted"] == frozen and joint <= min(frozen, active)
           and frozen + active - joint <= _BATCH
           and same <= min(joint, pair) and pair - same <= frozen - joint,
           "Impossible acceptance overlap")
    x, y, both = (c[k + "_eligible"] for k in ("original", "alternative", "both"))
    _check(pair <= both <= min(x, y) and x + y - both <= frozen,
           "Impossible prefix eligibility partition")
    for site in ("original", "alternative"):
        slot = c[site + "_same_slot"]
        _check(slot <= c[site + "_same_map"] <= c[site + "_anywhere"] <= frozen
               and slot <= c[site + "_eligible"], "Inconsistent natural site membership")
    # Adjacent old sites cannot coexist anywhere in a greedy D2 layout.
    _check(c["original_anywhere"] + c["alternative_anywhere"] <= frozen
           and pair <= c["original_same_slot"]
           and 0 <= matched - c["original_same_slot"] <= _BATCH - frozen,
           "Inconsistent layout or scheduled slot count")
    priced = c["repriced_accepted"]
    _check(both == c["repriced_conflict"] + c["repriced_legal"]
           and c["repriced_legal"] == priced + c["repriced_void"] + c["repriced_tie"]
           and 0 <= priced - same <= both - pair, "Inconsistent repricing")
    for b in _BRANCHES:
        n, r = c[b + "_flips"], c["repriced_" + b + "_flips"]
        _check(n <= same and r <= priced, "More sign changes than observed signs")
        # The extra forced acceptances can add at most one flip each.
        _check(0 <= r - n <= priced - same, f"Unmatched {b} flips on the same pair")
        _check(i or not (n or r), "Nonzero initial sign changes")
    _check(i or same == active == frozen == priced, "Step-zero decisions differ")
    return c


def _signs(c, branch):
    same, priced = c["same_pair_accepted"], c["repriced_accepted"]
    n, r = c[branch + "_flips"], c["repriced_" + branch + "_flips"]

    def bounds(total):
        if not total:
            return None
        return [_pct(r, total), _pct(r + total - priced, total)]

    return dict(natural_flips=n, natural_flip_pct=_pct(n, same), natural_unchanged=same-n,
                repriced_flips=r, repriced_flip_pct=_pct(r, priced), repriced_unchanged=priced-r,
                sensitivity_pct=dict(legal=bounds(c["repriced_legal"]),
                                     both_eligible=bounds(c["both_eligible"]),
                                     frozen=bounds(c["frozen_accepted"])))


def _live_summary(c):
    attempts, frozen, live = c["attempts"], c["frozen_accepted"], c["accepted"]
    # K72 cannot exhaust 1,369 sites with 71 D2 footprints of at most 9.
    # Frozen acceptance already established positive valid-pixel support.
    _check(not c["fallback"] and not c["repriced_void"], "Unexpected fallback or repriced void")
    _check(c["robust"] <= c["changed"] and c["flips"] <= c["changed_order"],
           "Reversals exceed supporting geometry")
    joint, pair, same = c["fresh_accepted"], c["same_pair"], c["same_pair_accepted"]
    union = frozen + live - joint
    acceptance = dict(
        live=live, live_pct=_pct(live, attempts), live_minus_frozen_pp=_pct(live-frozen, attempts),
        both=joint, frozen_only=frozen-joint, live_only=live-joint, neither=attempts-union,
        union=union, jaccard_pct=_pct(joint, union), both_pct_frozen=_pct(joint, frozen),
        both_pct_live=_pct(joint, live), other_pair_accepted=joint-same, same_pair_pct_both=_pct(same, joint),
        excluded=c["excluded"], exclusions={k: c[k] for k in _REJECTIONS},
        reversals=c["flips"], reversal_pct_accepted=_pct(c["flips"], live),
        reversal_pct_attempts=_pct(c["flips"], attempts),
    )
    membership = {}
    for site in ("original", "alternative"):
        slot, owner, kept = (c[site + "_" + key] for key in ("same_slot", "same_map", "anywhere"))
        membership[site] = _shares(frozen, same_slot=slot, same_map=owner, anywhere=kept,
                                   other_slot_same_map=owner-slot, other_map=kept-owner, absent=frozen-kept)
    x, y, both = (c[k + "_eligible"] for k in ("original", "alternative", "both"))
    eligibility = _shares(frozen, original=x, alternative=y, both=both,
                          original_only=x-both, alternative_only=y-both, neither=frozen-x-y+both)

    # Two different, mutually exclusive loss partitions within the frozen cohort.
    slot = c["original_same_slot"]
    natural = _shares(frozen, original_blocked=frozen-x, eligible_off_slot=x-slot,
                      changed_or_missing_alternative=slot-pair, proposal_rejected=pair-same,
                      accepted=same)
    natural.update(proposed=pair, proposed_pct=_pct(pair, frozen),
                   slot_given_original_eligible_pct=_pct(slot, x),
                   proposed_given_slot_pct=_pct(pair, slot), accepted_given_proposed_pct=_pct(same, pair))
    legal, priced = c["repriced_legal"], c["repriced_accepted"]
    forced = _shares(frozen, prefix_blocked=frozen-both, suffix_conflict=c["repriced_conflict"],
                     void=c["repriced_void"], tie=c["repriced_tie"], accepted=priced)
    forced.update(legal=legal, legal_pct=_pct(legal, frozen), legal_given_both_pct=_pct(legal, both),
                  accepted_given_legal_pct=_pct(priced, legal), unresolved=frozen-priced)
    return dict(acceptance=acceptance, membership=membership, eligibility=eligibility,
                natural=natural, forced=forced, signs={b: _signs(c, b) for b in _BRANCHES})


def _window(first, last, slots, live, frozen):
    all_steps = range(first, last + 1)
    scheduled = [i for i in all_steps if i % _PERIOD == 0]
    images, attempts = len(all_steps) * _BATCH, len(scheduled) * _BATCH
    accepted = sum(frozen[i] for i in scheduled)
    exposure = dict(first_update=first, last_update=last, updates=len(all_steps), images=images,
                    audits=len(scheduled), attempts=attempts, frozen_accepted=accepted,
                    frozen_accepted_pct=_pct(accepted, attempts))
    retention = {}
    for arm in _ARMS:
        total = sum(slots[arm][i] for i in all_steps)
        audited = sum(slots[arm][i] for i in scheduled)
        retention[arm] = dict(matched=total, matched_pct=_pct(total, images),
                              scheduled_matched=audited, scheduled_matched_pct=_pct(audited, attempts))
    summaries = {}
    for arm in _LIVE:
        c = {k: sum(live[arm][i][k] for i in scheduled) for k in _FIELDS}
        _check(c["frozen_accepted"] == accepted and c["attempts"] == attempts, "Wrong audit exposure")
        summaries[arm] = _live_summary(c)
    return dict(exposure=exposure, slots=retention, live=summaries)


def analyze(history, frozen_active) -> dict:
    """Validate the five original 568-row histories and return aggregate windows.

    frozen_active is the scheduled (primary) count vector, zero off cadence.
    Bounds are inclusive and use zero-based pre-update indices. Exposures
    are per arm, not summed across fitted heads. Inputs are never mutated.
    """
    _check(isinstance(history, Mapping) and set(history) == set(_ARMS)
           and len(frozen_active) == _STEPS and all(len(history[a]) == _STEPS for a in _ARMS),
           "Expected all five full fits and the scheduled frozen counts")
    frozen = [_count(v) for v in frozen_active]
    slots = {a: [] for a in _ARMS}
    live = {a: [] for a in _LIVE}
    for i, f in enumerate(frozen):
        _check(i % _PERIOD == 0 or not f, "Frozen acceptance outside schedule")
        for arm in _ARMS:
            row = history[arm][i]
            _check(isinstance(row, Mapping) and _count(row.get("index"), _STEPS-1) == i,
                   "Invalid or out-of-order update")
            matched, active = _count(row.get("step_matches")), _count(row.get("active"))
            _check(i or matched == _BATCH, "Invalid initial slot retention")
            slots[arm].append(matched)
            if arm in live:
                live[arm].append(_live_counts(row, i, f, active, matched))
            else:
                _check(active == (0 if arm == "control" else f), "Control or frozen support changed")
    _check(live["live_exchange"][0] == live["live_replay"][0], "Initial audit counts differ")
    bins = [_window(a, b, slots, live, frozen) for a, b in _BINS]
    return dict(bins=bins, post_initial=_window(1, _STEPS-1, slots, live, frozen),
                overall=_window(0, _STEPS-1, slots, live, frozen))
