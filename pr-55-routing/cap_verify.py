"""Independent exact PR55 check of one budget-constrained routing certificate.

A route picks the same single arm for both seeds at every unit. D0 and D1
measure losses of distinct crowded hits relative to each seed's per-unit
maximum. Smaller C is better. The supplied nonnegative integer cost bounds
a weighted metric through a separate relaxation. Its optimum is not an
exact optimization of pooled mIoU. This check uses no predictions, weights,
labels, denominators or solver code. The caller authenticates unit alignment,
the cost construction and the mapping from recall floors to budgets.
"""

import numpy as np


_MAX_ROWS = 2019
_MAX_COST = 1_200_000_000_000_000
_INF = 2_500_000_000_000_000_000


def _inputs(D0, D1, C, b0, b1):
    if any(type(b) is not int or not 0 <= b <= 100 for b in (b0, b1)):
        raise ValueError("Budgets must be ordinary integers in range")
    arrays = (D0, D1, C)
    if any(type(x) is not np.ndarray or x.dtype != np.int64 for x in arrays):
        raise ValueError("Expected int64 count and cost arrays")
    if (D0.ndim != 2 or D1.shape != D0.shape or C.shape != D0.shape
            or not 1 <= len(D0) <= _MAX_ROWS or not 2 <= D0.shape[1] <= 5):
        raise ValueError("Invalid or unaligned routing dimensions")
    for x, bound in zip(arrays, (144, 144, _MAX_COST), strict=True):
        if x.min() < 0 or x.max() > bound:
            raise ValueError("Deficit or cost outside its allowed range")


def _minimum(D0, D1, C, b0, b1):
    """Return the exact minimum or None. No traceback or routing table."""
    # Every feasible partial cost is <= 2019*1.2e15 < _INF. Even adding
    # the largest single fee to _INF stays below 2**63 - 1. Nonnegative
    # fees ensure those additions cannot become competitive.
    free = (D0.max(axis=1) == 0) & (D1.max(axis=1) == 0)
    base = int(C.min(axis=1)[free].sum(dtype=np.int64))
    height, width = b0 + 1, b1 + 1
    previous = np.full((height, width), base, dtype=np.int64)
    current = np.empty_like(previous)
    scratch = np.empty_like(previous)

    # previous[p,q] is the minimum for all processed units with total
    # deficits AT MOST p,q. Each transition reads only the preceding row
    # of the recurrence, so no unit is skipped or used twice.
    for j in np.flatnonzero(~free):
        current.fill(_INF)
        for dx, dy, fee in zip(D0[j], D1[j], C[j], strict=True):
            if dx > b0 or dy > b1:
                continue
            h, w = height - int(dx), width - int(dy)
            candidate = scratch[:h, :w]
            np.add(previous[:h, :w], fee, out=candidate)
            target = current[dx:, dy:]
            np.minimum(target, candidate, out=target)
        if current[-1, -1] == _INF:
            # Nonnegative future deficits cannot repair this prefix.
            return None
        previous, current = current, previous
    return int(previous[-1, -1])


def verify(D0, D1, C, b0, b1, result) -> None:
    """Raise ValueError on malformed inputs, incorrect optimum or bad witness.

    Inputs are aligned int64 [n,a] arrays, 1..2019 units and 2..5 arms.
    result is None iff infeasible, otherwise (Python int, int64[n] route).
    Any minimizing route is valid, including ties. Check its two deficits
    and objective separately with Python integers before comparing it with
    the independent optimum. No input is mutated and no route is returned.
    """
    _inputs(D0, D1, C, b0, b1)
    claimed = None
    if result is not None:
        if type(result) is not tuple or len(result) != 2 or type(result[0]) is not int:
            raise ValueError("Expected an integer objective and an arm vector")
        claimed, route = result
        n, arms = C.shape
        if (type(route) is not np.ndarray or route.dtype != np.int64
                or route.shape != (n,) or route.min() < 0 or route.max() >= arms):
            raise ValueError("Invalid arm vector")
        # Index only after the entire route has passed its domain check.
        rows = np.arange(n)
        d0, d1, value = (sum(map(int, x[rows, route])) for x in (D0, D1, C))
        if d0 > b0 or d1 > b1:
            raise ValueError("Selected route violates a deficit budget")
        if value != claimed:
            raise ValueError("Claimed objective disagrees with selected route")

    if _minimum(D0, D1, C, b0, b1) != claimed:
        raise ValueError("Incorrect constrained optimum or infeasibility claim")
