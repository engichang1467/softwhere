"""Paired descriptive coverage under fixed PR53 decisions, one seed per call.

E changes just the forced site. R also rebuilds the suffix. In E_sign_R the
physical intervention is E and the decision uses the R cross-entropy gain.
A gain is original CE minus branch CE, so only a value strictly above 1e-6
selects the alternative. A tie in one branch does not veto the other.
Always applies the intervention to all in-scope crowded rows. Spatial uses
the labels to select only a strict hit increase, an unattainable-in-general
oracle for that intervention. Neither CE nor spatial decisions are deployed.

For each scope the denominator is ALL eligible crowded components, including
rejected and out-of-scope rows. No intervention means no change. Estimates
and nominal 95% scene percentile limits are percentage points relative to
staying put. Net is the signed number of additional distinct hits. Selected
counts crowded images taking the alternative, including zero-hit changes.
A-B differences subtract both counts left minus right. Their intervals use
paired differences, never subtraction of interval endpoints.

These fixed-head, post hoc diagnostics do not establish a training benefit,
causal mediation or the effect of live supervision. The caller authenticates
the aligned full panel, count changes and independent FP64 confirmations.
"""

from collections.abc import Mapping

import numpy as np


_SCOPES = ("ok", "robust")
_RULES = ("sign_E", "sign_R", "always", "spatial")
_PAIRS = (("E_sign_R", "E_sign_E"), ("R_sign_R", "R_sign_E"),
          ("R_sign_R", "E_sign_E"), ("R_spatial", "R_sign_R"))
_TIE, _ROBUST = 1e-6, 1e-4


def _integers(array, shape, low, high, name):
    if (not isinstance(array, np.ndarray) or array.shape != shape
            or array.dtype.kind not in "iu" or array.min() < low or array.max() > high):
        raise ValueError(f"Invalid {name} counts or indices")
    return array.astype(np.int64, copy=False)


def _layouts(sites, step, ok, robust, changes):
    """Audit geometry and necessary bounds on hit changes without loading labels."""
    n = len(ok)
    original, exchange, replay = sites.transpose(1, 0, 2)
    col = np.arange(72)[None, :]
    if (not np.array_equal(original != exchange, ok[:, None] & (col == step[:, None]))
            or np.any((exchange != replay) & ((col <= step[:, None]) | ~ok[:, None]))):
        raise ValueError("Altered prefix, direct suffix, forced site or skipped layout")
    rows = np.arange(n)
    a, b = original[rows, step], exchange[rows, step]
    distance = np.maximum(abs(a // 37 - b // 37), abs(a % 37 - b % 37))
    if (distance != ok.astype(np.int64)).any():
        raise ValueError("Expected an adjacent alternative")

    occupied = np.zeros((n, 3, 37**2), dtype=bool)
    np.put_along_axis(occupied, sites, True, axis=2)
    grid = occupied.reshape(-1, 37, 37)
    if ((occupied.sum(axis=2) != 72).any()
            or (grid[:, 1:] & grid[:, :-1]).any()
            or (grid[:, :, 1:] & grid[:, :, :-1]).any()
            or (grid[:, 1:, 1:] & grid[:, :-1, :-1]).any()
            or (grid[:, 1:, :-1] & grid[:, :-1, 1:]).any()):
        raise ValueError("Repeated site or D2 violation")
    # A replacement can gain or lose at most one distinct component per
    # substituted site. Reordering an unchanged set cannot change coverage.
    replaced = (~np.take_along_axis(occupied[:, :1], sites[:, 1:], axis=2)).sum(axis=2)
    different = (~np.take_along_axis(occupied[:, 1], replay, axis=1)).sum(axis=1)
    if ((np.abs(changes) > replaced).any()
            or (np.abs(changes[:, 1] - changes[:, 0]) > different).any()
            or (robust & (different == 0)).any()):
        raise ValueError("Inconsistent site sets, robust status or component changes")


def _validate(P, changes, targets, scenes):
    if (not isinstance(P, Mapping) or not isinstance(targets, np.ndarray)
            or targets.ndim != 1 or not targets.size):
        raise ValueError("Missing full probe panel")
    n = len(targets)
    targets = _integers(targets, (n,), 0, 37**2 // 3, "target")
    changes = _integers(changes, (n, 2), -72, 72, "change")
    step = _integers(P.get("step"), (n,), 0, 71, "step")
    sites = _integers(P.get("sites"), (n, 3, 72), 0, 37**2 - 1, "site")
    for scope in _SCOPES:
        flag = P.get(scope)
        if not isinstance(flag, np.ndarray) or flag.shape != (n,) or flag.dtype != bool:
            raise ValueError("Expected boolean probe scopes")
    ok, robust, gain = P["ok"], P["robust"], P.get("gain")
    if (not isinstance(gain, np.ndarray) or gain.dtype != np.float64 or gain.shape != (n, 2)
            or not np.isfinite(gain).all() or gain[~ok].any() or changes[~ok].any()):
        raise ValueError("Invalid CE gains or nonzero excluded outcomes")
    reversal = ((np.abs(gain) > _ROBUST).all(axis=1)
                & (np.signbit(gain[:, 0]) != np.signbit(gain[:, 1])))
    if (robust & ~(ok & reversal)).any():
        raise ValueError("Inconsistent robust reversal")
    span = np.maximum(changes.max(axis=1), 0) - np.minimum(changes.min(axis=1), 0)
    if (span > np.minimum(72, targets)).any():
        raise ValueError("Hit changes exceed the component population")
    _layouts(sites, step, ok, robust, changes)

    ids = np.asarray(scenes, dtype=object)
    if ids.shape != (n,) or any(not isinstance(k, str) or not k.strip() for k in ids):
        raise ValueError("Expected one nonempty scene key per image")
    unique, group = np.unique(ids, return_inverse=True)
    crowded = targets >= 6
    population = n, len(unique), int(crowded.sum()), int(targets[crowded].sum())
    if not population[-1]:
        raise ValueError("Empty crowded denominator")
    # Any panel large enough to contain the 810 crowded images must
    # match the full calibration frame, even if some crowded rows were lost.
    # Smaller panels are supported only as synthetic fixtures.
    if n >= 810 and population != (2019, 2010, 810, 8489):
        raise ValueError("Expected the complete PR55 calibration population")
    return targets, changes, crowded, group, len(unique)


def _policies(P, changes, crowded):
    """Construct all paired row contributions before grouping by scene."""
    columns = {}
    sign_e, sign_r = (P["gain"] > _TIE).T
    for scope in _SCOPES:
        eligible = crowded & P[scope]
        for method, delta in zip(("E", "R"), changes.T, strict=True):
            for rule, test in zip(_RULES, (sign_e, sign_r, eligible, delta > 0), strict=True):
                take = eligible & test
                columns[scope, method + "_" + rule] = (take * delta, int(take.sum()))
        for left, right in _PAIRS:
            a, na = columns[scope, left]
            b, nb = columns[scope, right]
            columns[scope, left + "-" + right] = (a - b, na - nb)
    return columns


def _intervals(table, draws, seed):
    """Draw all scenes, including zero-contributors, once per paired replicate."""
    rng = np.random.Generator(np.random.PCG64(seed))
    g = len(table)
    samples = np.empty((draws, table.shape[1] - 1))
    for start in range(0, draws, 128):
        n = min(draws - start, 128)
        indices = rng.integers(g, size=(n, g))
        indices += g * np.arange(n)[:, None]
        w = np.bincount(indices.ravel(), minlength=n*g).reshape(n, g).astype(np.float64)
        pooled = w @ table
        if (pooled[:, 0] <= 0).any():
            raise ValueError("Empty crowded bootstrap denominator")
        samples[start:start+n] = 100 * pooled[:, 1:] / pooled[:, :1]
    return np.quantile(samples, [.025, .975], axis=0, overwrite_input=True)


def infer(P, changes, targets, scenes, draws=20_000, seed=42):
    """Return result[ok|robust][policy] with estimate, lower, upper, net, selected.

    Policy names are {E,R}_{sign_E,sign_R,always,spatial} plus the four
    left-minus-right pairs in _PAIRS. Input order is original, E, R for
    sites and E, R for CE gains and hit changes. Pass full aligned rows.
    Seed controls only the paired bootstrap, independently of the fit seed.
    """
    if (any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in (draws, seed))
            or draws < 1 or seed < 0):
        raise ValueError("Expected positive draws and a nonnegative integer seed")
    targets, changes, crowded, group, groups = _validate(P, changes, targets, scenes)
    columns = _policies(P, changes, crowded)
    rows = np.column_stack([targets * crowded, *(v[0] for v in columns.values())])
    table = np.zeros((groups, rows.shape[1]), dtype=np.float64)
    np.add.at(table, group, rows)
    totals = rows.sum(axis=0)
    if not np.array_equal(table.sum(axis=0), totals):
        raise ArithmeticError("Linked-scene aggregation changed the pooled counts")
    lower, upper = _intervals(table, int(draws), int(seed))
    result = {k: {} for k in _SCOPES}
    for j, ((scope, name), (_, selected)) in enumerate(columns.items()):
        net = int(totals[j+1])
        result[scope][name] = dict(estimate=100 * net / int(totals[0]),
                                   lower=float(lower[j]), upper=float(upper[j]),
                                   net=net, selected=selected)
    return result
