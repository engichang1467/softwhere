"""Post hoc spatial support of fixed PR53 CE preferences for a single seed.

All changes count distinct eligible components within the same recipient.
E is a direct exchange, R forces the same alternative and replays the suffix.
E-O is the swap, R-E isolates the changed suffix and R-O is the total.
The component grid and FP64 confirmations must be authenticated upstream.
This describes fixed decisions and cannot establish live exposure, mediation
or the cause of any fitted model's performance.
"""

from collections.abc import Mapping

import numpy as np


_K = 72
_N = 37**2
_TIE = 1e-6
_ROBUST = 1e-4
_PAIRS = {"exchange_original": (1, 0), "replay_exchange": (2, 1), "replay_original": (2, 0)}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _array(x, shape, dtype, name):
    _require(isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x) and x.shape == shape
             and (x.dtype.kind in "iu" if dtype is int else x.dtype == dtype),
             f"Unexpected shape or dtype for {name}")
    return x


def _layouts(P, n, ok, robust, gain):
    sites = _array(P.get("sites"), (n, 3, _K), int, "sites")
    step = _array(P.get("step"), (n,), int, "step")
    _require((sites >= 0).all() and (sites < _N).all() and (step >= 0).all()
             and (step < _K).all(), "Invalid site or forced step")
    sites = sites.astype(np.int64, copy=False)
    # Two neighboring sites occur together in at least one 2x2 square.
    for ids in sites.transpose(1, 0, 2):
        taken = np.zeros((n, _N), dtype=np.uint8)
        taken[np.arange(n)[:, None], ids] = 1
        grid = taken.reshape(n, 37, 37)
        pairs = grid[:, 1:] + grid[:, :-1]
        _require((taken.sum(1) == _K).all() and (pairs[:, :, 1:] + pairs[:, :, :-1] <= 1).all(),
                 "Duplicate site or D2 conflict")

    o, e, r = sites.transpose(1, 0, 2)
    slots = np.arange(_K)
    _require(np.array_equal(e != o, ok[:, None] & (slots == step[:, None])),
             "Exchange must change only the forced slot")
    _require(not ((r != e) & ((slots <= step[:, None]) | ~ok[:, None])).any(),
             "Replay prefix, forced site or skipped layout changed")
    i = np.arange(n)
    old, new = o[i, step], e[i, step]
    distance = np.maximum(abs(old // 37 - new // 37), abs(old % 37 - new % 37))
    _require(np.array_equal(distance, ok.astype(np.int64)), "Nonadjacent forced alternative")
    _require(not ((e == r).all(1) & (gain[:, 0] != gain[:, 1])).any(),
             "Identical ordered layouts must have identical gains")
    ordered = np.sort(sites, axis=2)
    changed = (ordered[:, 1] != ordered[:, 2]).any(1)
    opposite = (gain[:, 0] > 0) != (gain[:, 1] > 0)
    _require(not (robust & ~(ok & changed & opposite & (np.abs(gain) > _ROBUST).all(1))).any(),
             "Invalid confirmed reversal")
    return sites, ordered, step


def _coverage(labels, sites, frozen_hits):
    """Encode the eight possible coverage patterns per component, local to an image."""
    n = len(labels)
    _require((labels >= -1).all() and (labels < _N).all(), "Invalid component labels")
    labels = labels.astype(np.int64, copy=False)
    targets = labels.max(1) + 1
    start = targets.cumsum() - targets
    image = np.repeat(np.arange(n), targets)
    i, j = np.nonzero(labels >= 0)
    _require((np.bincount(start[i] + labels[i, j], minlength=len(image)) > 0).all(),
             "Component IDs must be consecutive within each image")
    picked = np.take_along_axis(labels[:, None, :], sites, axis=2)
    hit = np.zeros((3, len(image)), dtype=bool)
    i, arm, slot = np.nonzero(picked >= 0)
    hit[arm, start[i] + picked[i, arm, slot]] = True
    totals = np.column_stack([np.bincount(image[seen], minlength=n) for seen in hit])
    _require(np.array_equal(totals[:, 0], frozen_hits), "Original hit count disagrees with frozen arm")
    # Bit order O,E,R. Count each component once, even with multiple visits.
    codes = 4*hit[0] + 2*hit[1] + hit[2]
    patterns = np.bincount(8*image + codes, minlength=8*n).reshape(n, 8)
    _require(np.array_equal(patterns.sum(1), targets), "Component partition failed")
    return picked, targets, totals, patterns


def _effects(sites, ordered, picked, step, totals, patterns):
    """Reconcile direct losses, suffix recoveries and final identities per row."""
    effects = {}
    codes = np.arange(8)
    for name, (a, b) in _PAIRS.items():
        new = (codes & (4 >> a)) != 0
        ref = (codes & (4 >> b)) != 0
        extra = patterns[:, new & ~ref].sum(1)
        lost = patterns[:, ref & ~new].sum(1)
        joint = patterns[:, ref & new].sum(1)
        net = totals[:, a] - totals[:, b]
        changed = (ordered[:, a] != ordered[:, b]).any(1)
        slots = (sites[:, a] != sites[:, b]).sum(1)
        turnover = (extra + lost) > 0
        _require(np.array_equal(joint + extra, totals[:, a])
                 and np.array_equal(joint + lost, totals[:, b])
                 and np.array_equal(extra - lost, net), "Hit identity accounting failed")
        _require(not (turnover & ~changed).any() and not (changed & (slots == 0)).any(),
                 "Reordering alone changed component membership")
        effects[name] = dict(changed_slots=slots, changed_orders=slots > 0,
                             changed_site_sets=changed, order_only=(slots > 0) & ~changed,
                             changed_hit_sets=turnover, balanced_turnover=turnover & (net == 0),
                             more=net > 0, fewer=net < 0, flat=net == 0, joint_hits=joint,
                             extra_hits=extra, lost_hits=lost, net_hits=net)

    direct = effects["exchange_original"]
    suffix = effects["replay_exchange"]
    total = effects["replay_original"]
    row = np.arange(len(sites))
    old, new = picked[row, 0, step], picked[row, 1, step]
    # A single swap loses only the last visit and adds only the first one.
    removed = (old >= 0) & ~(picked[:, 1] == old[:, None]).any(1)
    added = (new >= 0) & ~(picked[:, 0] == new[:, None]).any(1)
    _require(np.array_equal(direct["extra_hits"], added) and np.array_equal(direct["lost_hits"], removed),
             "Swap disagrees with direct site identities")
    # All E-only additions come from the forced site, which R also visits.
    # Hence 010 is impossible. A direct loss recovered by R (101) cancels
    # once from both gross additions and removals when composing contrasts.
    _require(not patterns[:, 2].any(), "Replay erased a shared forced-site gain")
    cancelled = patterns[:, 5]
    for key in ("extra_hits", "lost_hits"):
        _require(np.array_equal(direct[key] + suffix[key] - cancelled, total[key]),
                 "Direct and suffix changes do not reconcile")
    _require(np.array_equal(direct["net_hits"] + suffix["net_hits"], total["net_hits"]),
             "Net coverage changes do not telescope")
    return effects


def _agreement(sign, delta):
    """CE and hit preferences for the alternative relative to the original."""
    cells = np.bincount((sign+1)*3 + (np.sign(delta)+1), minlength=9).reshape(3, 3)
    agree = int(cells[0, 0] + cells[2, 2])
    conflict = int(cells[0, 2] + cells[2, 0])
    flat_only = int(cells[0, 1] + cells[2, 1])
    tie_only = int(cells[1, 0] + cells[1, 2])
    both = int(cells[1, 1])
    _require(agree + conflict + flat_only + tie_only + both == len(sign), "Incomplete sign table")
    return dict(agree=agree, conflict=conflict, flat_only=flat_only, tie_only=tie_only,
                tie_and_flat=both, decisive=agree+conflict, hit_flat=flat_only+both,
                ce_tie=tie_only+both, cells=cells.tolist())


def _panel(keep, targets, totals, patterns, effects, signs, changes):
    ce_e, ce_r = signs[keep].T
    hit_e, hit_r = changes[keep].T
    stats = {name: {k: int(v[keep].sum()) for k, v in group.items()} for name, group in effects.items()}
    return dict(images=int(keep.sum()), targets=int(targets[keep].sum()),
                original_hits=int(totals[keep, 0].sum()), exchange_hits=int(totals[keep, 1].sum()),
                replay_hits=int(totals[keep, 2].sum()), ce_reversals=int((ce_e * ce_r < 0).sum()),
                component_patterns={f"{j:03b}": int(c) for j, c in enumerate(patterns[keep].sum(0))},
                agreement=dict(exchange_ce_exchange_hits=_agreement(ce_e, hit_e),
                               replay_ce_replay_hits=_agreement(ce_r, hit_r),
                               exchange_ce_replay_hits=_agreement(ce_e, hit_r)), **stats)


def measure(P, labels, frozen_hits):
    """Return private int64 [N,2] changes and JSON-safe crowded count panels.

    Columns are E-O and R-O covered components on legal nonvoid rows, zero
    elsewhere. CE gains are original minus branch CE. A positive CE gain and
    positive hit change both favor the alternative. Gains with absolute value
    <= 1e-6 are ties. Count a tie separately for each CE axis. The supplied
    robust flag must imply opposite strict margins > 1e-4 and different E/R
    sets. The converse need not hold because FP64 confirmation is upstream.

    crowded_ok and its subset crowded_robust require >=6 eligible components
    before selection. component_patterns uses one presence bit each for O,E,R
    in that order. changed_orders includes any changed ordered vector,
    changed_slots sums positions, and balanced_turnover counts equal hit totals
    with changed identities. extra_hits and lost_hits are gross components.
    agreement.cells is 3x3 with CE rows (original, tie, alternative) and hit
    columns (fewer, flat, more). The disjoint outcomes are agree, conflict,
    flat_only, tie_only, tie_and_flat. decisive, ce_tie and hit_flat are margins.
    """
    _require(isinstance(P, Mapping) and isinstance(labels, np.ndarray) and labels.ndim == 2
             and len(labels) > 0, "Expected a nonempty probe panel")
    n = len(labels)
    _array(labels, (n, _N), int, "labels")
    _array(frozen_hits, (n,), int, "frozen_hits")
    ok = _array(P.get("ok"), (n,), bool, "ok")
    robust = _array(P.get("robust"), (n,), bool, "robust")
    gain = _array(P.get("gain"), (n, 2), np.float64, "gain")
    _require(np.isfinite(gain).all() and not gain[~ok].any(), "Invalid or nonzero excluded CE gains")
    sites, ordered, step = _layouts(P, n, ok, robust, gain)
    picked, targets, totals, patterns = _coverage(labels, sites, frozen_hits)
    effects = _effects(sites, ordered, picked, step, totals, patterns)
    changes = (totals[:, 1:] - totals[:, :1]).astype(np.int64, copy=False)
    _require(not changes[~ok].any(), "Excluded row changed coverage")
    signs = (gain > _TIE).astype(np.int64) - (gain < -_TIE).astype(np.int64)
    counts = {name: _panel(flag & (targets >= 6), targets, totals, patterns, effects, signs, changes)
              for name, flag in (("crowded_ok", ok), ("crowded_robust", robust))}
    return changes, counts
