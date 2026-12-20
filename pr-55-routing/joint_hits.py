"""Exact joint crowded-hit frontier for two seeds of saved PR55 outputs.

The caller aligns both unit and arm order. Each unit contributes one whole
arm, shared across seeds. A point is dominated if a feasible pair matches
or exceeds both counts and strictly improves at least one. Only aggregate
counts leave this function. This label-aware feasibility calculation does
not define a deployable router or demonstrate generalization.
"""

import numpy as np


_LIMIT = 10_000


def _deficits(hits):
    if (not isinstance(hits, np.ndarray) or np.ma.isMaskedArray(hits)
            or hits.ndim != 2 or hits.shape[1] not in (2, 5) or hits.dtype != np.int64):
        raise ValueError("Expected an int64 hit matrix with two or five arms")
    hits = np.asarray(hits)
    if (hits < 0).any() or (hits > 144).any():
        raise ValueError("Unit hit count outside [0, 144]")
    maxima = hits.max(axis=1)
    total = int(maxima.sum())
    if total >= _LIMIT:
        raise ValueError("Sum of unit maxima must be less than 10000")
    return total, maxima[:, None] - hits


def frontier(H0, H1) -> np.ndarray:
    """Return all distinct nondominated achievable totals, int64 [k,2].

    H0 and H1 are aligned [units,arms] integer hit matrices, one per seed.
    Columns in the result are seed 0 and seed 1, in strictly increasing
    first-count and strictly decreasing second-count order. Zero units give
    the single empty assignment (0,0). A joint target is attainable iff a
    single row meets both minimum counts. No interpolation is valid.
    """
    total0, d0 = _deficits(H0)
    total1, d1 = _deficits(H1)
    if d0.shape != d1.shape:
        raise ValueError("Both seeds must have identical matrix shapes")

    # Express both objectives as deficits from their separate maxima.
    # A simultaneous row maximum dominates every other choice on that row.
    trade = ~((d0 == 0) & (d1 == 0)).any(axis=1)
    best = np.zeros(1, dtype=np.int64)
    for x, y in zip(d0[trade], d1[trade], strict=True):
        # best[t] is the minimum seed-1 deficit at exact seed-0 deficit t.
        # Read only the previous table so each unit contributes exactly once.
        # Deficits are nonnegative, so the unreachable sentinel can never
        # produce a reachable value. Every real partial sum is below it.
        nxt = np.full(best.size + int(x.max()), _LIMIT, dtype=np.int64)
        for shift, loss in zip(x, y, strict=True):
            dest = nxt[shift:shift + best.size]
            np.minimum(dest, best + loss, out=dest)
        best = nxt

    # Keep strict record minima as the first deficit increases. Reversing
    # these indices orders the resulting pairs by increasing first hits.
    running = np.minimum.accumulate(best)
    keep = np.flatnonzero(np.r_[True, running[1:] < running[:-1]])[::-1]
    pairs = np.column_stack((total0 - keep, total1 - best[keep]))
    if (pairs[-1, 0] != total0 or pairs[0, 1] != total1 or (pairs < 0).any()
            or (np.diff(pairs[:, 0]) <= 0).any() or (np.diff(pairs[:, 1]) >= 0).any()):
        raise ArithmeticError("Joint frontier failed endpoint or dominance checks")
    return pairs
