"""Exact two-cap routing of saved, aligned PR55 counts.

Use the same complete arm for both seeds of each unit. The caller supplies
nonnegative deficits from the separate seed maxima and an additive integer
cost. The route stays private. This label-aware optimization certifies the
minimum surrogate cost. Score the selected whole-arm counts separately for
attained mIoU. Neither quantity demonstrates generalization.
"""

import numpy as np


_MAX_COST = 1_200_000_000_000_000
# Every feasible sum is <= 2019 * _MAX_COST = 2.4228e18. Even adding one
# maximum cost to an unreachable state stays strictly below int64 max.
_INF = 2_500_000_000_000_000_000
_MISSING = 255


def _matrix(x, bound):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x) or x.ndim != 2
            or x.dtype != np.int64 or not 1 <= x.shape[0] <= 2019
            or not 2 <= x.shape[1] <= 5):
        raise ValueError("Expected an int64 matrix with 1..2019 units and 2..5 arms")
    x = np.asarray(x)
    if x.min() < 0 or x.max() > bound:
        raise ValueError("Negative or oversized matrix entry")
    return x


def solve(D0, D1, C, b0, b1) -> tuple[int, np.ndarray] | None:
    """Minimize (sum C, sum D0, sum D1, route) in lexicographic order.

    The three int64 [n,a] matrices must share unit and arm order. Each
    route entry is a zero-based arm index. Both deficit caps are inclusive
    plain ints in [0,100]. Return (Python int cost, int64 [n] route), or
    None iff no common assignment meets both caps. Inputs are read only.
    """
    if any(type(b) is not int or not 0 <= b <= 100 for b in (b0, b1)):
        raise ValueError("Expected integer caps from 0 through 100")
    d0, d1, cost = _matrix(D0, 144), _matrix(D1, 144), _matrix(C, _MAX_COST)
    if d0.shape != d1.shape or d0.shape != cost.shape:
        raise ValueError("Mismatched routing matrices")
    n, arms = cost.shape
    height, width = b0 + 1, b1 + 1

    # The empty suffix has only one achievable exact pair of deficits.
    best = np.full((height, width), _INF, dtype=np.int64)
    best[0, 0] = 0
    work = np.empty_like(best)
    # At most 2019 * 101 * 101 bytes. Only two cost layers are retained.
    back = np.full((n, height, width), _MISSING, dtype=np.uint8)
    for i in range(n-1, -1, -1):
        work.fill(_INF)
        # For an exact deficit pair, lower current arm precedes any suffix
        # difference. Ascending arms and strict improvement preserve that tie.
        for arm in range(arms):
            x, y = int(d0[i, arm]), int(d1[i, arm])
            if x > b0 or y > b1:
                continue
            trial = best[:height-x, :width-y] + cost[i, arm]
            target = work[x:, y:]
            improve = trial < target
            np.copyto(target, trial, where=improve)
            back[i, x:, y:][improve] = arm
        if work.min() == _INF:
            return None
        best, work = work, best

    # C order breaks exact cost ties by smaller total D0, then total D1.
    x, y = totals = divmod(int(best.argmin()), width)
    objective = int(best[x, y])
    route = np.empty(n, dtype=np.int64)
    for i in range(n):
        arm = int(back[i, x, y])
        if arm >= arms:
            raise ArithmeticError("Missing suffix decision")
        route[i] = arm
        x -= int(d0[i, arm])
        y -= int(d1[i, arm])
        if x < 0 or y < 0:
            raise ArithmeticError("Invalid suffix deficits")

    rows = np.arange(n)
    actual = tuple(int(data[rows, route].sum()) for data in (d0, d1, cost))
    if (x, y) != (0, 0) or actual != (*totals, objective):
        raise ArithmeticError("Recovered route does not reconcile with the optimum")
    return objective, route
