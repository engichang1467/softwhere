"""Matched unprofiled context for the five PR55 XProf annotations.

Pass one seed's authenticated panel.history, before the live counters and
control shadow fields are stripped. In dense_credit_fit.profile, input 0
primes the loop, so markers 3..7 correspond to input indices 4..8. Use
that window separately. For each later multiple k of eight, compare k to
the median of k-4..k-1. Include the same windows for every arm, regardless
of observed durations and accepted counts. Control has no pricing, so
'scheduled' there denotes the matched index only.

The synchronized rank-zero step timer spans reader fetch through _log's
synchronization. The recorded reader wait is a subinterval, not additional
elapsed time. Live price_s and audit_s are sequential rank-zero wall spans.
Profiling disables the survival audit. Subtracting audit_s is algebraic
only: removing it could change waits, communication and device overlap.

Summaries are descriptive within a seed. The five fits are separate runs.
No independence of successive updates or equivalence to trace time is
assumed. Durations are rounded to nearest ns before calculating paired
statistics. No absolute timestamps or individual training rows are returned.
"""

from collections.abc import Mapping
from math import fsum, isfinite, nextafter
from numbers import Real

import numpy as np


_ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
_STEPS, _PERIOD, _PRIOR, _RECOVERY = 568, 8, 4, 142
_SHADOW = (0, 136, 280, 424, 560)


def _wall(row, field):
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"Invalid duration or clock field {field}")
    return float(value)


def _read(history):
    if not isinstance(history, Mapping) or set(history) != set(_ARMS):
        raise ValueError("Expected exactly the five PR55 fit histories")
    clocks = {}
    for name in _ARMS:
        rows = history[name]
        if not isinstance(rows, (list, tuple)) or len(rows) != _STEPS:
            raise ValueError("Incomplete training history")
        live = name.startswith("live_")
        values = np.empty((_STEPS, 4))
        last = 0.
        for i, row in enumerate(rows):
            if not isinstance(row, Mapping) or type(row.get("index")) is not int or row["index"] != i:
                raise ValueError("Missing or reordered step")
            pixels, active = row.get("pixels"), row.get("active")
            if (type(pixels) is not int or pixels <= 0 or pixels != history["control"][i]["pixels"]
                    or type(active) is not int or not 0 <= active <= 32
                    or ((i % _PERIOD or name == "control") and active)):
                raise ValueError("Unmatched valid pixels or invalid active count")
            if name == "replay" and active != history["exchange"][i]["active"]:
                raise ValueError("Different frozen acceptance")
            stamp, elapsed, wait = (_wall(row, k) for k in ("unix", "seconds", "wait"))
            if stamp <= last or elapsed <= 0:
                raise ValueError("Non-increasing end clock or nonpositive step duration")
            last = stamp  # Never difference civil timestamps to measure duration.
            price = audit = shadow = 0.
            if live:
                price, audit = _wall(row, "price_s"), _wall(row, "audit_s")
                if (row.get("attempts") != (0 if i % _PERIOD else 32)
                        or row.get("accepted") != active
                        or row.get("frozen_accepted") != history["exchange"][i]["active"]
                        or (i % _PERIOD and (price or audit))):
                    raise ValueError("Unmatched live pricing or decision cadence")
            elif "price_s" in row or "audit_s" in row:
                raise ValueError("Unexpected pricing or audit field outside live fit")
            if name == "control" and i in _SHADOW:
                shadow = _wall(row, "shadow_wall_s")
                if row.get("shadow_update") != i:
                    raise ValueError("Mismatched control diagnostic")
            elif any(k.startswith("shadow_") for k in row):
                raise ValueError("Unexpected control diagnostic")
            # These timers run serially inside the perf_counter step. Allow
            # the final floating-point addition to round up by one ulp.
            if fsum((wait, price, audit, shadow)) > nextafter(elapsed, np.inf):
                raise ValueError("Reader or timed subintervals exceed the step")
            values[i] = elapsed, wait, price, audit
        clocks[name] = np.rint(values * 1e9)
    return clocks


def _windows():
    # Recovery is AFTER logging cursor-1. A window beginning at the cursor
    # is entirely on the new side. In particular 284..288 is retained.
    end = np.arange(_PERIOD, _STEPS, _PERIOD)
    rows = end[:, None] + np.arange(-_PRIOR, 1)
    crossing = rows[:, 0] // _RECOVERY != end // _RECOVERY
    diagnostic = np.isin(rows, _SHADOW).any(axis=1)
    retained = rows[~(crossing | diagnostic)]
    counts = dict(steps_per_arm=_STEPS, cadence=_PERIOD, preceding_steps=_PRIOR,
                  candidates=len(end), first=1, warm=len(retained)-1,
                  skipped_checkpoint=int(crossing.sum()), skipped_diagnostic=int(diagnostic.sum()))
    return retained, counts


def _arm(x):
    preceding = np.median(x[:, :-1], axis=1)
    scheduled = x[:, -1]
    return dict(scheduled=scheduled, preceding=preceding, excess=scheduled-preceding)


def _pair(live, base):
    """Distinguish a difference of medians from a median of slot differences."""
    scheduled = live[:, -1] - base[:, -1]
    preceding = np.median(live[:, :-1], axis=1) - np.median(base[:, :-1], axis=1)
    matched = np.median(live[:, :-1] - base[:, :-1], axis=1)
    return dict(scheduled=scheduled, preceding=preceding, did=scheduled-preceding,
                matched_preceding=matched, matched_did=scheduled-matched)


def _report(series, warm):
    if isinstance(series, dict):
        return {k: _report(v, warm) for k, v in series.items()}
    if not warm:
        return float(series[0])
    q1, median, q3 = np.quantile(series[1:], [.25, .5, .75]).tolist()
    return dict(q25=q1, median=median, q75=q3, iqr=q3-q1)


def _split(fields):
    return dict(first=_report(fields, False), warm=_report(fields, True))


def summarize(history):
    """Return windows, arms and pairs for one seed, with first and warm views.

    step_ns and wait_ns use scheduled, preceding and excess within each arm.
    Live arms also have scheduled price_ns, audit_ns and the algebraic
    step-minus-audit view. Pair keys live_exchange-exchange and
    live_replay-replay always mean live minus frozen. For each paired window,
    did is the difference of the two arm excesses. matched_did instead uses
    the median of the four same-index live-minus-frozen preceding differences.
    First leaves are durations. Warm leaves summarize the window-level values
    by q25, median, q75 and iqr (linear sample quantiles), in ns.
    """
    clocks = _read(history)
    rows, counts = _windows()
    arms, pairs = {}, {}
    for name, series in clocks.items():
        step, wait, price, audit = series[rows].transpose(2, 0, 1)
        fields = dict(step_ns=_arm(step), wait_ns=_arm(wait))
        if name.startswith("live_"):
            base = name.removeprefix("live_")
            ref_step, ref_wait = clocks[base][rows].transpose(2, 0, 1)[:2]
            fields.update(price_ns=price[:, -1], audit_ns=audit[:, -1],
                          algebraic_step_minus_audit_ns=_arm(step-audit))
            pairs[name+"-"+base] = _split(dict(
                step_ns=_pair(step, ref_step), wait_ns=_pair(wait, ref_wait),
                algebraic_step_minus_audit_ns=_pair(step-audit, ref_step)))
        arms[name] = _split(fields)
    return dict(windows=counts, arms=arms, pairs=pairs)
