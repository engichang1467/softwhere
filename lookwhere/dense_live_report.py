"""Reduce verified PR55 logs to public counts and common-state diagnostics."""

from math import isclose, isfinite

from .dense_credit import BATCH, STEPS
from .dense_live import ARMS, COUNTERS
from .dense_live_shadow import SHADOW_STEPS

_TIMES = ("price_s", "audit_s")
_SHADOW = {"update", "seconds", "wall_s", "state_unchanged", "task_ce", "task_pixels",
           "task_norm", "diagnostic_pixels", "diagnostic_before_ce", "diagnostic_control_ce",
           "diagnostic_live_exchange_ce", "diagnostic_live_replay_ce"}
for _source in ("frozen", "live"):
    _SHADOW.update(f"{_source}_{k}" for k in ("accepted", "reversals", "exchange_loss", "replay_loss"))
    for _branch in ("exchange", "replay", "difference"):
        _SHADOW.update(f"{_source}_{_branch}_{k}" for k in ("norm", "dot", "cosine", "cosine_valid"))


def _require(condition, error):
    if not condition:
        raise ValueError(error)


def _live(row, index, frozen):
    """Consume only the counters defined by the measured live step."""
    counts = {k: row.pop(k) for k in COUNTERS + _TIMES}
    _require(all(type(counts[k]) is int and 0 <= counts[k] <= BATCH * (
        72 if k in ("changed_slots", "changed_sites") else 1) for k in COUNTERS)
        and all(type(counts[k]) in (float, int) and 0 <= counts[k] < float("inf") for k in _TIMES),
        "Invalid audit counters or timings")
    if index % 8:
        _require(not row["active"] and not any(counts.values()), "Off-cadence decisions")
        return counts
    c = counts
    _require(c["attempts"] == BATCH == c["accepted"] + c["excluded"]
             and c["accepted"] == row["active"]
             and c["frozen_accepted"] == frozen
             and c["excluded"] == sum(c[k] for k in ("no_neighbor", "conflict", "void", "fallback", "tie"))
             and c["legal"] == c["accepted"] + c["void"] + c["tie"]
             and c["scored"] == c["accepted"] + c["tie"]
             and c["robust"] <= c["flips"] == c["exchange_only"] + c["replay_only"]
             and c["accepted"] == c["flips"] + c["both"] + c["neither"]
             and c["changed"] <= c["changed_order"] <= c["legal"]
             and c["changed"] <= c["changed_sites"] <= c["changed_slots"]
             and c["changed_order"] <= c["changed_slots"], "Inconsistent live cohort")
    _require(c["fresh_accepted"] <= min(frozen, c["accepted"])
             and c["same_pair_accepted"] <= min(c["same_pair"], c["fresh_accepted"])
             and c["same_pair"] <= c["original_same_slot"]
             and c["both_eligible"] == c["repriced_legal"] + c["repriced_conflict"]
             and c["repriced_legal"] == c["repriced_accepted"] + c["repriced_void"] + c["repriced_tie"]
             and c["same_pair_accepted"] <= c["repriced_accepted"]
             and c["original_same_slot"] + c["alternative_same_slot"] <= frozen,
             "Wrong conditional denominator")
    for site in ("original", "alternative"):
        _require(c["both_eligible"] <= c[site + "_eligible"] <= frozen
                 and c[site + "_same_slot"] <= c[site + "_eligible"]
                 and c[site + "_same_slot"] <= c[site + "_same_map"] <= c[site + "_anywhere"] <= frozen,
                 "Inconsistent site eligibility or map allocation")
    for branch in ("exchange", "replay"):
        _require(c[branch + "_flips"] <= c["same_pair_accepted"]
                 and c["repriced_" + branch + "_flips"] <= c["repriced_accepted"],
                 "More sign flips than comparable pairs")
    if not index:
        _require(c["same_pair_accepted"] == frozen == c["accepted"] == c["repriced_accepted"]
                 and not any(v for k, v in c.items() if k.endswith("_flips")), "Different initial decisions")
    return counts


def _shadow(row, i, frozen, last_pixels, *, smoke=False):
    values = {k.removeprefix("shadow_"): row.pop(k) for k in list(row) if k.startswith("shadow_")}
    _require(set(values) == _SHADOW and all(type(v) in (int, float) and isfinite(v)
                                              for v in values.values()), "Unexpected shadow fields")
    norm = values["task_norm"]
    if smoke:
        # The ten-update smoke arm exercises live replay. Its optimizer sees
        # the sum of the task and auxiliary gradients, unlike the control.
        norm = max(0., norm**2 + values["live_replay_norm"]**2 + 2 * values["live_replay_dot"])**0.5
    _require(values["state_unchanged"] == 1 and values["update"] == i
             and values["task_pixels"] == row["pixels"] and values["diagnostic_pixels"] == last_pixels
             and values["frozen_accepted"] == frozen
             and isclose(values["task_ce"], row["task_ce"], rel_tol=1e-5)
             and isclose(norm, row["grad_norm"], rel_tol=1e-4, abs_tol=1e-7),
             "Mismatched shadow state or examples")
    for key, value in values.items():
        if key.endswith("_cosine"):
            _require(-1.000001 <= value <= 1.000001 and values[key + "_valid"] in (0, 1),
                     "Invalid gradient alignment")
        elif not key.endswith("_dot"):
            _require(value >= 0, "Negative shadow magnitude or loss")
    for source in ("frozen", "live"):
        _require(0 <= values[source + "_reversals"] <= values[source + "_accepted"] <= BATCH,
                 "Wrong shadow denominator")
        if not values[source + "_reversals"]:
            _require(values[source + "_difference_norm"] < 1e-7, "Different gradients on equal signs")
    return dict(index=i, **values)


def diagnostics(history, frozen_active):
    """Check denominators against the frozen cache and remove absolute times upstream."""
    _require(set(history) == set(ARMS) and len(frozen_active) == STEPS
             and all(len(curve) == STEPS for curve in history.values()), "Incomplete study")
    curves, live, shadow = {}, {}, []
    for arm, rows in history.items():
        curves[arm] = []
        if arm.startswith("live_"):
            live[arm] = dict.fromkeys(COUNTERS + _TIMES, 0)
        for i, raw in enumerate(rows):
            row = dict(raw)
            if arm in live:
                for k, v in _live(row, i, frozen_active[i]).items():
                    live[arm][k] += v
            if arm == "control" and i in SHADOW_STEPS:
                shadow.append(_shadow(row, i, frozen_active[i], rows[-1]["pixels"]))
            curves[arm].append(row)
    return curves, dict(live=live, shadow=shadow)


def verify_smoke(history):
    """Confirm step-zero pricing, the combined gradient and a refreshed update."""
    _require(len(history) == 10, "Incomplete live smoke run")
    for i, raw in enumerate(history):
        row = dict(raw)
        _require(row["index"] == i, "Out-of-order smoke step")
        frozen = row["frozen_accepted"]
        _live(row, i, frozen)
        if i == 0:
            _shadow(row, i, frozen, row["shadow_diagnostic_pixels"], smoke=True)
        _require(not any(k.startswith("shadow_") for k in row), "Unexpected shadow update")
