"""Spatial accounting on the fixed PR53 robust panel, one PR55 fit and seed.

X is the old selected site. Y is its adjacent alternative. Preferred means
the old replay CE preference in D, never a fitted score preference. Inputs
are authenticated upstream, including the FP64 confirmation, component grid
and an independent score-based reconstruction of T. This module sees no
scores. It checks geometry but cannot establish the fitted ranking itself.

Count only rows where both sites are eligible at the old slot after the
fitted prefix, including slots naturally won by a third site. This subset
depends on the fit. Compare the old and fitted contrasts on exactly these
same rows. Blocked cases have unknown force effects. These descriptive
counts imply no new CE, accuracy, live exposure or causal effect.
"""

from collections.abc import Mapping
from typing import NamedTuple

import numpy as np


_K, _SIDE, _N = 72, 37, 37**2
_SLOT = np.arange(_K)


def _integer(x, shape, lo, hi):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.shape != shape
            or x.dtype.kind not in "iu" or (x < lo).any() or (x > hi).any()):
        raise ValueError("Invalid integer panel column")
    return x.astype(np.int64, copy=False)


def _flag(x, n):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.shape != (n,) or x.dtype != np.bool_):
        raise ValueError("Expected aligned preference and crowd flags")
    return x


def _set(ids):
    # The extra bin absorbs -1 padding/background. IDs are local to a row.
    mask = np.zeros((len(ids), _N+1), dtype=bool)
    np.put_along_axis(mask, ids+1, True, axis=1)
    return mask[:, 1:]


def _check_layout(sites):
    occupied = _set(sites)
    grid = occupied.reshape(-1, _SIDE, _SIDE)
    stripe = grid[:, 1:].astype(np.uint8) + grid[:, :-1]
    if (occupied.sum(1) != _K).any() or (stripe[:, :, 1:] + stripe[:, :, :-1] > 1).any():
        raise ValueError("Duplicate or D2-conflicting sites")


def _distance(x, y):
    return np.maximum(abs(x // _SIDE - y // _SIDE), abs(x % _SIDE - y % _SIDE))


def _validate(D, A, T, labels, oldreplay):
    if (not isinstance(D, Mapping) or not isinstance(T, Mapping) or not isinstance(A, np.ndarray)
            or A.ndim != 2 or not len(A)):
        raise ValueError("Expected a nonempty aligned probe panel")
    n = len(A)
    row = np.arange(n)
    step = _integer(D.get("step"), (n,), 0, _K-1)
    orig = _integer(D.get("orig"), (n, _K), 0, _N-1)
    alt = _integer(D.get("alt"), (n,), 0, _N-1)
    pref, crowd = (_flag(D.get(k), n) for k in ("prefer", "crowd"))
    actual = _integer(A, (n, _K), 0, _N-1)
    old = _integer(oldreplay, (n, _K), 0, _N-1)
    labels = _integer(labels, (n, _N), -1, _N-1)
    targets = labels.max(axis=1) + 1
    if (not np.array_equal(_set(labels).sum(1), targets)
            or not np.array_equal(crowd, targets >= 6)):
        raise ValueError("Nonconsecutive components or inconsistent crowded status")

    pair = np.column_stack((orig[row, step], alt))
    direct = orig.copy()
    direct[row, step] = alt
    before = _SLOT < step[:, None]
    for layout in (orig, direct, old, actual):
        _check_layout(layout)
    if ((_distance(pair[:, 0], alt) != 1).any() or ((old != orig) & before).any()
            or not np.array_equal(old[row, step], alt)
            or (np.sort(old, axis=1) == np.sort(direct, axis=1)).all(axis=1).any()):
        raise ValueError("Invalid old forced choice or unchanged robust suffix set")

    rank = _integer(T.get("rank"), (n, 2), 0, _N)
    first = _integer(T.get("first"), (n, 2), -1, _K-1)
    forced = _integer(T.get("forced"), (n, 2, _K), -1, _N-1)
    blocked = before[:, None, :] & (_distance(actual[:, None, :], pair[:, :, None]) < 2)
    expected = np.where(blocked.any(axis=2), blocked.argmax(axis=2), -1)
    both = (expected < 0).all(axis=1)
    natural = actual[row, step, None] == pair
    if (not np.array_equal(first, expected) or not np.array_equal(rank == 0, expected >= 0)
            or not np.array_equal(rank == 1, natural) or (both & (rank[:, 0] == rank[:, 1])).any()):
        raise ValueError("Fitted prefix, eligibility or winner mismatch")
    if (forced[~both] != -1).any() or (forced[both] < 0).any():
        raise ValueError("Forces require both sites, otherwise all entries must be -1")
    for j in range(2):
        branch = forced[:, j]
        _check_layout(branch[both])
        if (((branch != actual) & before & both[:, None]).any()
                or (branch[row, step][both] != pair[both, j]).any()
                or ((branch != actual) & (both & natural[:, j])[:, None]).any()):
            raise ValueError("Invalid forced prefix, pick or reproduction of the natural layout")
    return step, orig, old, pref, crowd, actual, labels, targets, both, forced


class _Layout(NamedTuple):
    ordered: np.ndarray
    sites: np.ndarray
    suffix: np.ndarray
    hits: np.ndarray


def _layout(sites, after, labels):
    return _Layout(sites, _set(sites), _set(np.where(after, sites, -1)),
                   _set(np.take_along_axis(labels, sites, axis=1)))


def _compare(a, b, after):
    """Left minus right. Displacement is one-sided set difference, not XOR."""
    mismatch = a.ordered != b.ordered
    replaced = (a.sites & ~b.sites).sum(1)
    suffix = (a.suffix & ~b.suffix).sum(1)
    extra, lost = (a.hits & ~b.hits).sum(1), (b.hits & ~a.hits).sum(1)
    net = extra - lost
    turnover = extra + lost > 0
    if (np.any(np.maximum(extra, lost) > replaced)
            or not np.array_equal(net, a.hits.sum(1) - b.hits.sum(1))):
        raise ArithmeticError("Hit changes disagree with layout differences")
    return dict(left_hits=a.hits.sum(1), right_hits=b.hits.sum(1),
                joint_hits=(a.hits & b.hits).sum(1), extra_hits=extra, lost_hits=lost, net_hits=net,
                more=net > 0, fewer=net < 0, flat=net == 0, changed_hit_sets=turnover,
                trades=(extra > 0) & (lost > 0), balanced_turnover=turnover & (net == 0),
                shared_sites=_K-replaced, displaced_sites=replaced, changed_site_sets=replaced > 0,
                changed_slots=mismatch.sum(1), order_only=mismatch.any(1) & (replaced == 0),
                suffix_displaced=suffix, changed_suffix_sets=suffix > 0,
                changed_suffix_slots=(mismatch & after).sum(1))


def _table(old, new, names):
    cells = np.bincount((old+1)*3 + (new+1), minlength=9).reshape(3, 3)
    return {r: {c: int(cells[i, j]) for j, c in enumerate(names)} for i, r in enumerate(names)}


def _survival(x0, y0, x, y, targets, prefer):
    """Pairs of old and final Y-X transitions on the same component identities."""
    old = y0.hits.astype(np.int8) - x0.hits
    new = y.hits.astype(np.int8) - x.hits
    valid = np.arange(_N) < targets[:, None]
    left, right = np.sign(old.sum(1)), np.sign(new.sum(1))
    names = ("fewer", "flat", "more")
    direction = np.where(prefer, 1, -1)
    return dict(
        net_sign=_table(left, right, names),
        preferred_net_sign=_table(left * direction, right * direction, names),
        component_sign=_table(old[valid], new[valid], ("lost", "unchanged", "gained")),
        changed_hit_sets_both=int((old.any(1) & new.any(1)).sum()),
        identical_nonempty_hit_changes=int((old.any(1) & (old == new).all(1)).sum()),
        kept_suffix_additions=int((y0.suffix & ~x0.suffix & y.suffix & ~x.suffix).sum()),
        kept_suffix_removals=int((x0.suffix & ~y0.suffix & x.suffix & ~y.suffix).sum()))


def summarize(D, A, T, labels, oldreplay):
    """Return all/crowd, each with pooled and original preference strata X/Y.

    n counts the full stratum. Only both (eligible at the fitted prefix)
    contributes to targets, site_slots, suffix_slots and all comparisons.
    Comparisons are left minus right. Counts of more/fewer/flat, trades
    (both gain and loss), balanced_turnover (equal-count trade), changed
    sets and order_only are numbers of images. Hit, site and slot counts
    sum over images. Suffix sets and slots strictly exclude the forced step.

    Survival tables use old rows, final columns. net_sign is Y-X by image,
    preferred_net_sign is preferred-rival by image. component_sign counts
    each eligible component once within its image in the Y-X direction.
    Unchanged includes both covered twice and missed twice. The diagonal
    gained/gained and lost/lost counts preserve direction AND identity.
    For old and fitted Y-X, kept_suffix_additions and kept_suffix_removals
    count the same site additions or removals strictly after the slot.
    Each has old_Y_X.suffix_displaced opportunities. Full-site and suffix
    displacements count one side of an equal-size set difference.
    """
    step, orig, old, pref, crowd, actual, labels, targets, both, forced = _validate(
        D, A, T, labels, oldreplay)
    after = _SLOT > step[both, None]
    selected = labels[both]
    choose_y = pref[both, None]

    def layouts(a, b):
        return tuple(_layout(sites, after, selected) for sites in
                     (a, b, np.where(choose_y, b, a), np.where(choose_y, a, b)))

    x, y, p, r = layouts(forced[both, 0], forced[both, 1])
    x0, y0, p0, r0 = layouts(orig[both], old[both])
    natural = _layout(actual[both], after, selected)
    pairs = dict(preferred_rival=(p, r), preferred_natural=(p, natural),
                 X_natural=(x, natural), Y_natural=(y, natural),
                 Y_X=(y, x), old_Y_X=(y0, x0), old_preferred_rival=(p0, r0))
    stats = {k: _compare(a, b, after) for k, (a, b) in pairs.items()}
    # Adjacent X and Y exclude each other, so their only nonsuffix
    # displacement must be exactly one, irrespective of later reordering.
    for key in ("Y_X", "old_Y_X"):
        v = stats[key]
        if not np.array_equal(v["displaced_sites"], 1 + v["suffix_displaced"]):
            raise ArithmeticError("Forced pick and suffix do not reconcile")

    def cell(mask):
        keep = mask[both]
        comparisons = {k: {f: int(x[keep].sum()) for f, x in fields.items()} for k, fields in stats.items()}
        subset = (_Layout(*(field[keep] for field in z)) for z in (x0, y0, x, y))
        survival = _survival(*subset, targets[both][keep], pref[both][keep])
        return dict(n=int(mask.sum()), both=int(keep.sum()), targets=int(targets[both][keep].sum()),
                    site_slots=_K*int(keep.sum()), suffix_slots=int(after[keep].sum()),
                    comparisons=comparisons, survival=survival)

    full = np.ones(len(step), dtype=bool)
    return {k: dict(pooled=cell(base), X=cell(base & ~pref), Y=cell(base & pref))
            for k, base in (("all", full), ("crowd", crowd))}
