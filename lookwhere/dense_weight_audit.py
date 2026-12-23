"""Offline audit of the seven PR56 arms against the full frozen label cache."""

from collections.abc import Mapping, Sequence
from math import isclose, isfinite

import numpy as np

from .dense_credit import BATCH, CLIP, STEPS


# Register the expected matrix independently of the training implementation.
ARMS = ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay",
        "flip_exchange", "flip_replay")
WEIGHT_FIELDS = frozenset(("weight_accepted", "weight_flips", "weight_mass",
                           "weight_raw", "weight_displacement"))
_REL = 2e-6  # FP32 products and sums can round differently in the two loss paths.


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _series(values):
    return isinstance(values, (list, tuple)) and len(values) == STEPS


def _number(value):
    return type(value) in (int, float) and 0 <= value <= float(np.finfo(np.float32).max)


def _check(row, i, arm, n, d):
    control, uniform, flip = arm == "control", arm.startswith("uniform_"), arm.startswith("flip_")
    active = 0 if control else n
    mass = d if uniform or flip else active
    _require(isinstance(row, Mapping) and
             {k for k in row if isinstance(k, str) and k.startswith("weight_")} == WEIGHT_FIELDS,
             "Wrong weight history schema")
    for key, expected in (("index", i), ("active", active), ("weight_accepted", n), ("weight_flips", d)):
        _require(type(row.get(key)) is int and row[key] == expected, "Unmatched step or frozen counts")
    _require(_number(row["weight_mass"]) and row["weight_mass"] == mass, "Wrong pair weight mass")
    _require(all(_number(row.get(k)) for k in ("grad_norm", "weight_displacement", "pair_loss", "weight_raw")),
             "Invalid gradient, displacement or pair loss")
    raw, loss = row["weight_raw"], row["pair_loss"]
    if not active:
        _require(raw == 0, "Nonzero raw loss without active pairs")
    if not mass:
        _require(loss == 0, "Nonzero auxiliary loss with zero mass")
    elif flip and d < n:
        # Aggregate history alone cannot recover the individual flip losses.
        _require(loss <= raw or isclose(loss, raw, rel_tol=_REL), "Flip loss exceeds raw loss")
    else:
        expected = raw * d / n if uniform else raw
        _require(isclose(loss, expected, rel_tol=_REL), "Incorrect auxiliary scaling")


def _check_initial(history):
    # Only pre-update step zero has common weights across all treatments.
    residuals, scale = [], 0.
    for branch in ("exchange", "replay"):
        raw = history[branch + "1"][0]["weight_raw"]
        uniform = history["uniform_" + branch][0]
        flip = history["flip_" + branch][0]
        _require(all(isclose(raw, r["weight_raw"], rel_tol=_REL) for r in (uniform, flip)),
                 "Initial unweighted branch losses disagree")
        residuals.append(raw - flip["pair_loss"])
        scale = max(scale, raw)
    _require(abs(residuals[0] - residuals[1]) <= _REL * scale,
             "Initial agreement losses disagree")


def _summary(arm, rows, accepted, flips):
    def column(key):
        return np.asarray([row[key] for row in rows], dtype=np.float64)

    active, mass = column("active"), column("weight_mass")
    raw, loss = column("weight_raw"), column("pair_loss")
    gradients, displacement = column("grad_norm"), column("weight_displacement")
    denom = np.maximum(accepted, 1)
    dose = mass / denom
    # Each update contributes its own normalized sum, including zero-dose steps.
    flip_only = arm.startswith("flip_")
    flip_dose = dose if flip_only else dose * flips / denom
    support = mass if flip_only else np.where(mass > 0, accepted, 0)
    # Reconstruct the training clip factor from the logged global FP32 norm.
    factors = np.minimum(1., np.float32(CLIP) / (gradients.astype(np.float32) + np.float32(1e-6)))
    clipped = int(np.count_nonzero(factors < 1))
    out = dict(
        steps=STEPS, accepted=int(accepted.sum()), flips=int(flips.sum()), active=int(active.sum()),
        zero_flip_steps=int(np.count_nonzero(flips == 0)), zero_accepted_steps=int(np.count_nonzero(accepted == 0)),
        mass=int(mass.sum()), positive_weight_steps=int(np.count_nonzero(mass)),
        positive_weight_pairs=int(support.sum()), dose_sum=float(dose.sum()), dose_mean=float(dose.mean()),
        flip_dose_sum=float(flip_dose.sum()), raw_mean=float(raw.mean()), pair_loss_mean=float(loss.mean()),
        pair_loss_per_accepted=float((loss * active).sum() / max(1, active.sum())),
        clipped_steps=clipped, clipped_pct=100 * clipped / STEPS,
        clip_scale_mean=float(factors.mean(dtype=np.float64)), displacement_sum=float(displacement.sum()),
    )
    for name, values in (("grad", gradients), ("displacement", displacement)):
        out[name + "_mean"] = float(values.mean())
        out[name + "_median"] = float(np.median(values))
        out[name + "_p95"] = float(np.percentile(values, 95))
        out[name + "_max"] = float(values.max())
    _require(all(isfinite(v) for v in out.values()), "Nonfinite weight summary")
    return out


def diagnostics(history: Mapping[str, Sequence[dict]], active: Sequence[int],
                flips: Sequence[int]) -> dict[str, dict[str, int | float]]:
    """Validate all updates without changing the raw rows. Return public scalars by arm.

    active and flips are the full frozen per-update N and D, even for control.
    Dose is mass / max(N, 1). Loss means weight updates equally. The separate
    pair_loss_per_accepted matches the training summary. grad_* is pre-clip,
    and displacement_sum is AdamW path length, including task-only updates.
    """
    _require(isinstance(history, Mapping) and set(history) == set(ARMS)
             and all(_series(rows) for rows in history.values()), "Incomplete weight study")
    _require(_series(active) and _series(flips), "Incomplete frozen counts")
    for i, (n, d) in enumerate(zip(active, flips, strict=True)):
        _require(type(n) is type(d) is int and 0 <= d <= n <= BATCH, "Invalid frozen counts")
        for arm in ARMS:
            _check(history[arm][i], i, arm, n, d)
    _check_initial(history)
    accepted, reversed_counts = np.asarray(active), np.asarray(flips)
    return {arm: _summary(arm, history[arm], accepted, reversed_counts) for arm in ARMS}
