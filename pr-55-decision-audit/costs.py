"""Post hoc PR55 costs for one seed. No I/O, step records or clock origins in the result.

Use raw verify_fit curves, before the reporting reduction, and prep/wall_s
for the one shared, full-epoch target generator. The clock definitions are
those of dense_credit_fit._log, _times, targets and fit, dense_loader.MeasuredLoader
and dense_live.step. No profiler, calibration or trial time is included.

* step_s is the sum from before fetch through rank-zero device synchronization.
  wait_s measures the local iterator boundary, including first initialization.
  price_s covers current paired pricing after selector preparation. audit_s is
  the separate survival/repricing call. shadow_s is the control's outer wall
  timer, which already contains shadow_seconds. All are rank-zero intervals
  inside step_s. residual_s includes training, host work and synchronization.
  None of these is a four-device work total or an isolated kernel cost.
* elapsed_s spans first reconstructed start to final synchronized end, adding
  intervening gaps. Recovery follows logging, so checkpoint_gap_s includes
  logging and other pauses too. The final checkpoint and closing barrier are
  outside this span. As in dense_credit_windows._phase, use the clock
  endpoints directly. Rounding means step_s plus between_step_s may differ
  slightly. The full train/wall_s cannot be recovered from history.
  Step rates use summed step seconds, matching the original warm convention.
* A block has one scheduled position followed by seven ordinary positions.
  The control has the same calendar but no auxiliary updates. Contrast the
  first duration with the arithmetic mean of the other seven. Pair arms by
  global update, never by accepted examples. Positive time differences mean
  longer for scheduled vs ordinary or live vs corresponding frozen. The
  interaction subtracts the frozen within-block difference from the live one.
  Blocks are ordered, potentially dependent observations, not replicates.
* Sensitivity endpoints remove none or all of the measured audit and shadow
  intervals while holding every other duration fixed. Keep live pricing,
  Ray waits and the entire cache. The arithmetic range cannot bound actual
  speedups if scheduling, overlap, prefetch or synchronization changes.
"""

from collections.abc import Mapping
import math
from numbers import Real

import numpy as np


_ARMS = ("control", "exchange", "replay", "live_exchange", "live_replay")
_STEPS, _BATCH, _PERIOD = 568, 32, 8
_SHADOW = (0, 136, 280, 424, 560)
_CHECKPOINTS = np.arange(142, _STEPS + 1, 142)
_CLEAN = np.ones(_STEPS // _PERIOD, dtype=bool)
_CLEAN[0] = False
_CLEAN[(_CHECKPOINTS - 1) // _PERIOD] = False
_COLUMNS = ("step_s", "wait_s", "price_s", "audit_s", "shadow_s", "residual_s")
_STEP, _WAIT, _PRICE, _AUDIT, _SHADOW_TIME, _RESIDUAL = range(len(_COLUMNS))


def _seconds(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not 0 <= value < 253402300800 or not math.isfinite(value)):
        raise ValueError("Invalid clock or timing field")
    return float(value)


def _read(rows, arm):
    if not isinstance(rows, (list, tuple)) or len(rows) != _STEPS:
        raise ValueError("Expected a complete 568-step fit")
    live = arm.startswith("live_")
    times = np.empty((_STEPS, len(_COLUMNS)), dtype=np.float64)
    ends = np.empty(_STEPS, dtype=np.float64)
    for i, row in enumerate(rows):
        if (not isinstance(row, Mapping) or type(row.get("index")) is not int
                or row["index"] != i):
            raise ValueError("Missing or reordered training step")
        ends[i] = _seconds(row.get("unix"))
        step, wait = _seconds(row.get("seconds")), _seconds(row.get("wait"))
        if type(row.get("pixels")) is not int or row["pixels"] <= 0:
            raise ValueError("Missing or invalid valid-pixel count")
        # dense_live.step emits all three fields even on ordinary steps.
        if any((k in row) != live for k in ("attempts", "price_s", "audit_s")):
            raise ValueError("Missing or unexpected live counters or timers")
        price = audit = 0.
        if live:
            scheduled = i % _PERIOD == 0
            if type(row["attempts"]) is not int or row["attempts"] != _BATCH * scheduled:
                raise ValueError("Wrong live attempt count")
            price, audit = _seconds(row["price_s"]), _seconds(row["audit_s"])
            if (price > 0) != scheduled or (audit > 0) != scheduled:
                raise ValueError("Pricing or audit off the live schedule")
        # dense_credit_fit.fit adds this group only at the five control probes.
        probe = arm == "control" and i in _SHADOW
        if any((k in row) != probe for k in ("shadow_wall_s", "shadow_seconds", "shadow_update")):
            raise ValueError("Missing or unexpected control shadow fields")
        shadow = 0.
        if probe:
            shadow = _seconds(row["shadow_wall_s"])
            if (shadow <= 0 or _seconds(row["shadow_seconds"]) > shadow
                    or type(row["shadow_update"]) is not int or row["shadow_update"] != i):
                raise ValueError("Wrong control shadow schedule or nested timer")
        residual = step - math.fsum((wait, price, audit, shadow))
        if step <= 0 or residual < -1e-9:
            raise ValueError("Invalid step or overlapping timer accounting")
        times[i] = step, wait, price, audit, shadow, max(0., residual)
    starts = ends - times[:, _STEP]
    if starts[0] <= 0 or (starts >= ends).any() or (starts[1:] < ends[:-1]).any():
        raise ValueError("Overlapping or nonmonotone training clocks")
    return times, starts, ends


def _interval(times, starts, ends, start, stop):
    # gaps[i] follows update i. No inter-step evidence follows the last update.
    gaps = starts[1:] - ends[:-1]
    x = times[start:stop]
    window = gaps[start:stop-1]
    recovery = _CHECKPOINTS[(_CHECKPOINTS > start) & (_CHECKPOINTS < stop)]
    values = dict(zip(_COLUMNS, map(math.fsum, x.T), strict=True))
    total = values["step_s"]
    return dict(**values, steps=len(x), scheduled_slots=len(x) // _PERIOD,
                scheduled_step_s=float(x[::_PERIOD, _STEP].sum()),
                ordinary_step_s=float(x.reshape(-1, _PERIOD, len(_COLUMNS))[:, 1:, _STEP].sum()),
                step_images_s=len(x) * _BATCH / total,
                wait_pct=100 * values["wait_s"] / total,
                between_step_s=math.fsum(window), elapsed_s=float(ends[stop - 1] - starts[start]),
                checkpoint_gaps=len(recovery), checkpoint_gap_s=math.fsum(gaps[recovery - 1]))


def _distribution(seconds):
    """Population SD and linear empirical quantiles, all in milliseconds."""
    ms = 1000 * seconds
    p10, median, p90 = np.quantile(ms, [.1, .5, .9]).tolist()
    return dict(n=int(ms.size), mean=float(ms.mean()), sd=float(ms.std()),
                p10=p10, median=median, p90=p90, positive=int((ms > 0).sum()))


def _blocks(times):
    """Also accepts paired differences. Each distribution has 66 block observations."""
    x = times.reshape(-1, _PERIOD, len(_COLUMNS))[_CLEAN]
    on, off = x[:, 0], x[:, 1:].mean(axis=1)
    difference = on - off
    return dict(
        scheduled_ms=_distribution(on[:, _STEP]),
        ordinary_mean_ms=_distribution(off[:, _STEP]),
        block_total_ms=_distribution(x[:, :, _STEP].sum(axis=1)),
        scheduled_minus_ordinary_ms=_distribution(difference[:, _STEP]),
        wait_difference_ms=_distribution(difference[:, _WAIT]),
        price_difference_ms=_distribution(difference[:, _PRICE]),
        audit_difference_ms=_distribution(difference[:, _AUDIT]),
        residual_difference_ms=_distribution(difference[:, _RESIDUAL]),
        difference_without_audit_ms=_distribution(difference[:, _STEP] - difference[:, _AUDIT]),
    )


def _arm(times, starts, ends):
    full = _interval(times, starts, ends, 0, _STEPS)
    startup = _interval(times, starts, ends, 0, _PERIOD)
    warm = _interval(times, starts, ends, _PERIOD, _STEPS)
    startup.update(first_step_s=float(times[0, _STEP]), first_wait_s=float(times[0, _WAIT]),
                   gap_to_warm_s=float(starts[_PERIOD] - ends[_PERIOD - 1]))
    removable = full["audit_s"] + full["shadow_s"]
    net = full["step_s"] - removable
    if net <= 0:
        raise ValueError("No step time left outside measured diagnostics")
    return dict(full=full, startup=startup, warm=warm, clean_blocks=_blocks(times),
                sensitivity=dict(diagnostic_s=removable, diagnostic_pct=100 * removable / full["step_s"],
                                 step_s_if_removed=net, step_images_s_if_removed=_STEPS * _BATCH / net))


def _difference(live, frozen):
    """Totals are signed seconds. Percentage uses the corresponding frozen sum."""
    fields = (*_COLUMNS, "scheduled_step_s", "ordinary_step_s", "between_step_s", "elapsed_s")
    delta = {k: live[k] - frozen[k] for k in fields}
    delta["step_pct"] = 100 * delta["step_s"] / frozen["step_s"]
    delta["step_s_without_audit"] = delta["step_s"] - delta["audit_s"]
    return delta


def analyze(history, targets_s) -> dict:
    """Return aggregate PR55 cost diagnostics for the five raw histories of one seed.

    Arms have full, startup (first eight), warm (remaining 560), clean_blocks
    and sensitivity. Drop whole blocks containing startup or a recovery
    boundary, including the final one. This excludes all five shadow probes
    and the first step following each intermediate checkpoint. Each clean
    block contributes one scheduled value and one mean of seven ordinary
    values. In pairs, apply the same operations to live minus frozen times.
    The scheduled_minus_ordinary_ms field in pairs is the interaction.

    Shared accounts for prep/wall_s exactly once across the five fits.
    elapsed_plus_targets_s is a partial ledger, not total job wall time.
    Original live runs also loaded the frozen cache for checks, retention
    and repricing. No per-arm split of cache preparation is identified.
    """
    if not isinstance(history, Mapping) or set(history) != set(_ARMS):
        raise ValueError("Expected exactly the five PR55 arms")
    targets = _seconds(targets_s)
    if not targets:
        raise ValueError("Expected positive shared cache time")
    data = {name: _read(history[name], name) for name in _ARMS}
    control = history["control"]
    if any(row["pixels"] != control[i]["pixels"]
           for rows in history.values() for i, row in enumerate(rows)):
        raise ValueError("Unpaired valid pixel totals")
    arms = {name: _arm(*values) for name, values in data.items()}
    pairs = {}
    for frozen in ("exchange", "replay"):
        live = "live_" + frozen
        pair = {phase: _difference(arms[live][phase], arms[frozen][phase])
                for phase in ("full", "startup", "warm")}
        pair["clean_blocks"] = _blocks(data[live][0] - data[frozen][0])
        pairs[live + "-" + frozen] = pair

    totals = {k: math.fsum(a["full"][k] for a in arms.values()) for k in (*_COLUMNS, "elapsed_s")}
    measured = totals["elapsed_s"] + targets
    diagnostic = totals["shadow_s"] + totals["audit_s"]
    shared = dict(**totals, targets_s=targets, elapsed_plus_targets_s=measured,
                  diagnostic_s=diagnostic, elapsed_plus_targets_s_if_removed=measured - diagnostic)
    clean = int(_CLEAN.sum())
    schedule = dict(steps=_STEPS, batch=_BATCH, images=_STEPS * _BATCH,
                    scheduled_slots=_STEPS // _PERIOD, scheduled_images=_STEPS // _PERIOD * _BATCH,
                    startup_blocks=1, checkpoint_blocks=len(_CHECKPOINTS), shadow_probes=len(_SHADOW),
                    clean_blocks=clean, clean_scheduled=clean, clean_ordinary=clean * (_PERIOD - 1))
    return dict(schedule=schedule, arms=arms, pairs=pairs, shared=shared)
