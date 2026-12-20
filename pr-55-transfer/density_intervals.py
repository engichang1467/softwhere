"""PR55 descriptive whole-scene uncertainty for a three-group mIoU game.

An image's target count fixes its group before any replacement. A subset
uses the candidate's counts on the indicated groups and the base elsewhere.
Always recompute the original whole-panel macro IoU, never an average of
group scores. The interaction is the live game minus the initial-label game
on identical draws. Here 'frozen' labels a contrast, not the frozen head.

Mask values are percentages (pp for the interaction). All differences,
effects and intervals are pp. The equal mean of the four marginal changes
per group is descriptive and need not sum to the gap. The exact Shapley
effects do sum to the gap. Cancellation is the smaller of positive and
absolute negative Shapley mass. The 98.75% limits reuse PR55's percentile
levels and do not confer simultaneous coverage on these post hoc analyses.
These label-defined mixtures are accounting devices, not deployable policies
or evidence that changing coverage caused a change in dense predictions.
"""

from collections.abc import Mapping

import numpy as np

from density_game import allocate


_REQUIRED = {"live": ("live_replay", "live_exchange"), "frozen": ("replay", "exchange")}
_Q = (.025, .975, .00625, .99375)
_CHUNK = 128


def _design(arms, pairs):
    if not isinstance(arms, Mapping) or not isinstance(pairs, Mapping) or "interaction" in pairs:
        raise ValueError("Expected arm and contrast mappings, reserving interaction")
    for key, pair in pairs.items():
        if (not isinstance(key, str) or not key.strip() or not isinstance(pair, (tuple, list))
                or len(pair) != 2 or any(not isinstance(a, str) or a not in arms for a in pair)):
            raise ValueError("Each named contrast needs a candidate and base arm")
    if any(key not in pairs or tuple(pairs[key]) != val for key, val in _REQUIRED.items()):
        raise ValueError("Missing or reversed PR55 live or frozen pair")
    names = tuple(dict.fromkeys(a for pair in pairs.values() for a in pair))
    return names, {k: (names.index(a), names.index(b)) for k, (a, b) in pairs.items()}


def _counts(arm, key, shape, limit):
    v = arm.get(key) if isinstance(arm, Mapping) else None
    if (not isinstance(v, np.ndarray) or np.ma.isMaskedArray(v) or v.shape != shape or v.dtype.kind not in "iu"
            or v.min() < 0 or v.max() > limit):
        raise ValueError(f"Invalid {key} count array")
    return v


def _panel(arms, names, scenes):
    ids = np.asarray(scenes, dtype=object)
    if ids.ndim != 1 or not ids.size or any(not isinstance(s, str) or not s.strip() for s in ids):
        raise ValueError("Expected a nonempty string scene key per image")
    n = len(ids)
    first = arms[names[0]]
    raw = first.get("intersection") if isinstance(first, Mapping) else None
    if not isinstance(raw, np.ndarray) or raw.ndim != 2 or not raw.shape[1]:
        raise ValueError("Expected image by class counts")
    c = raw.shape[1]
    targets = _counts(first, "targets", (n,), 37**2 // 3)
    support = None
    for name in names:
        arm = arms[name]
        if not np.array_equal(_counts(arm, "targets", (n,), 37**2 // 3), targets):
            raise ValueError("Unpaired target counts")
        i = _counts(arm, "intersection", (n, c), 518**2)
        u = _counts(arm, "union", (n, c), 518**2)
        if (i > u).any():
            raise ValueError("Intersection exceeds union")
        # Sites, scores and other private evidence never enter the game.
        # Cross-check the redundant count fields when supplied by Panel.
        correct = i.sum(axis=1, dtype=np.int64)
        twice = correct + u.sum(axis=1, dtype=np.int64)
        if (twice % 2).any() or (twice > 2 * 518**2).any() or (u > (twice // 2)[:, None]).any():
            raise ValueError("Impossible pixel support in an image")
        if support is None:
            support = twice
        if not np.array_equal(twice, support):
            raise ValueError("Unpaired valid pixel support")
        if "pixels" in arm:
            pixels = _counts(arm, "pixels", (n,), 518**2).astype(np.int64)
            if not np.array_equal(twice, 2*pixels):
                raise ValueError("Inconsistent valid pixel counts")
        if "correct" in arm and not np.array_equal(_counts(arm, "correct", (n,), 518**2), correct):
            raise ValueError("Inconsistent correct pixel counts")
        if "hits" in arm and (_counts(arm, "hits", (n,), 72) > targets).any():
            raise ValueError("More hits than targets")
    labels, index = np.unique(ids, return_inverse=True)
    return len(labels), index, np.searchsorted([3, 6], targets, side="right"), c


def _tables(arms, names, index, group, c):
    # A linked scene can have rows in multiple groups. Store only active
    # scene/group combinations and nonempty columns, reusing the same draw.
    for g in range(3):
        rows = np.flatnonzero(group == g)
        active, slot = np.unique(index[rows], return_inverse=True)
        pool = np.zeros((len(active), len(names), 2, c), dtype=np.float64)
        for j, name in enumerate(names):
            for k, field in enumerate(("intersection", "union")):
                np.add.at(pool[:, j, k], slot, arms[name][field][rows])
        flat = pool.reshape(len(active), len(names)*2*c)
        columns = np.flatnonzero(flat.any(axis=0))
        yield active, columns, np.ascontiguousarray(flat[:, columns])


def _weights(n, draws, seed):
    # First row is the original panel. PCG64 draws start after it.
    yield np.ones((1, n), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    for start in range(0, draws, _CHUNK):
        length = min(_CHUNK, draws-start)
        sample = rng.integers(n, size=(length, n))
        sample += n * np.arange(length)[:, None]
        yield np.bincount(sample.ravel(), minlength=length*n).reshape(length, n).astype(np.float64)


def _games(w, tables, n_arms, c, pairs):
    counts = np.zeros((len(w), 3, n_arms*2*c), dtype=np.float64)
    for g, (active, columns, flat) in enumerate(tables):
        if len(columns):
            counts[:, g, columns] = w[:, active] @ flat
    counts = counts.reshape(len(w), 3, n_arms, 2, c)
    # Independent endpoint check against the original pooled score formula.
    total = counts.sum(axis=1)
    i, u = total[:, :, 0], total[:, :, 1]
    denom = (u > 0).sum(axis=-1)
    if (denom == 0).any():
        raise ValueError("Undefined whole-panel mIoU on a point or scene draw")
    ratios = np.divide(i, u, out=np.zeros_like(i), where=u > 0)
    score = 100 * (ratios.sum(axis=-1) / denom)
    curves, masks = {}, {}
    for name, (a, b) in pairs.items():
        game = allocate(counts[:, :, a], counts[:, :, b])
        v, e, d = (np.asarray(game[k]) for k in ("values", "effects", "gap"))
        if (v.shape != (len(w), 8) or e.shape != (len(w), 3) or d.shape != (len(w),)
                or not np.isfinite(v).all() or not np.isfinite(e).all() or not np.isfinite(d).all()):
            raise ValueError("Invalid batched allocation")
        if (np.max(np.abs(v[:, 0]-score[:, b])) > 1e-10
                or np.max(np.abs(v[:, 7]-score[:, a])) > 1e-10
                or np.max(np.abs(d-(score[:, a]-score[:, b]))) > 1e-10
                or np.max(np.abs(e.sum(axis=1)-d)) > 1e-10):
            raise ArithmeticError("Density allocation disagrees with pooled endpoints")
        curves[name] = np.column_stack((d, e))
        masks[name] = v
    curves["interaction"] = curves["live"] - curves["frozen"]
    masks["interaction"] = masks["live"] - masks["frozen"]
    return np.stack(list(curves.values()), axis=1), masks


def _summary(point, bounds, values):
    def interval(j):
        low, high, adj_low, adj_high = bounds[:, j].tolist()
        return dict(estimate=float(point[j]), low=low, high=high, adj_low=adj_low, adj_high=adj_high)

    marginal = []
    for bit in (1, 2, 4):
        before = [m for m in range(8) if not m & bit]
        marginal.append(float(np.mean([values[m | bit] - values[m] for m in before])))
    effects = point[1:]
    cancellation = min(np.maximum(effects, 0).sum(), np.maximum(-effects, 0).sum())
    return dict(values=values.tolist(), gap=interval(0), effects=[interval(j) for j in range(1, 4)],
                mean_marginal=marginal, cancellation_pp=float(cancellation))


def infer(arms, scenes, pairs, draws=20_000, seed=42):
    """Return per-pair and interaction summaries from one authenticated seed.

    Pairs map names to (candidate, base). Each values list is in mask order
    0..7, with bit 1<<g selecting candidate counts for target bins 0–2, 3–5,
    6+ respectively. Effects and mean_marginal follow that same group order.
    Each gap/effect has estimate, low/high (95%) and adj_low/adj_high (98.75%).
    The caller authenticates common row identities and the calibration split.
    """
    if (any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in (draws, seed))
            or draws < 1 or seed < 0):
        raise ValueError("Expected positive draws and a nonnegative integer seed")
    names, contrasts = _design(arms, pairs)
    n, index, group, c = _panel(arms, names, scenes)
    tables = list(_tables(arms, names, index, group, c))
    estimates = np.empty((int(draws)+1, len(contrasts)+1, 4), dtype=np.float64)
    cursor = 0
    for w in _weights(n, int(draws), int(seed)):
        curves, masks = _games(w, tables, len(names), c, contrasts)
        if cursor == 0:
            values = {k: v[0].copy() for k, v in masks.items()}
        estimates[cursor:cursor+len(w)] = curves
        cursor += len(w)
    if cursor != len(estimates):
        raise ArithmeticError("Incomplete paired bootstrap")
    limits = np.quantile(estimates[1:], _Q, axis=0, overwrite_input=True)
    return {name: _summary(estimates[0, j], limits[:, j], v)
            for j, (name, v) in enumerate(values.items())}
