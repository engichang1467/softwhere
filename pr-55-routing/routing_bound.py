"""Post hoc, label-aware bounds on pooling saved PR55 counts.

Use one seed, unit definition and fixed arm ordering per call. A routing
takes a complete arm per unit across all classes. Independent class optima
can choose incompatible arms. The joint bound charges a conservative cost
for that incompatibility. Neither the bound nor a label-assisted witness
is a deployable selector or evidence of generalization. Keep arrays private.
"""

from fractions import Fraction

import numpy as np


_SCALE = 10**12
_LIMIT = 1_200_000_000
_I64_MAX = int(np.iinfo(np.int64).max)


def _counts(x):
    if (not isinstance(x, np.ndarray) or np.ma.isMaskedArray(x)
            or x.ndim != 3 or x.dtype.kind not in "iu"):
        raise ValueError("Expected integer counts [units, arms, classes]")
    n, arms, c = x.shape
    if not (1 <= n <= 2500 and 2 <= arms <= 5 and 1 <= c <= 150):
        raise ValueError("Unsupported routing dimensions")
    # Check unsigned inputs before casting, including values above 2**63.
    if int(x.min()) < 0 or int(x.max()) > _LIMIT:
        raise ValueError("Count outside the supported range")
    return np.asarray(x, dtype=np.int64)


def _optimum(i, u, rows):
    """Exact Dinkelbach iteration for one class, starting at zero.

    At each strictly increasing ratio the previous assignment has residual
    zero. A finite set of assignments therefore gives finite termination.
    Recompute totals even on the last tie to return the first winning arm.
    """
    a, b = 0, 1
    while True:
        score = b*i - a*u
        action = score.argmax(axis=1)
        new_a = int(i[rows, action].sum())
        new_b = int(u[rows, action].sum())
        gain = b*new_a - a*new_b
        if gain < 0 or not 0 <= new_a <= new_b or new_b == 0:
            raise ArithmeticError("Invalid class assignment or ratio step")
        a, b = new_a, new_b
        if gain == 0:
            break

    # For h_i=max_arm U, each score lies in [-a*h_i, (b-a)*h_i].
    # Its absolute value and the opportunity loss are <= b*h_i.
    # Even their sums over units are <= H**2 <= 1.44e18.
    score = b*i - a*u
    best = score.max(axis=1)
    if int(best.sum()) != 0 or not np.array_equal(score[rows, action], best):
        raise ArithmeticError("Class optimum failed its zero-residual certificate")
    loss = best[:, None] - score
    if (loss < 0).any() or (loss > b*u.max(axis=1, keepdims=True)).any():
        raise ArithmeticError("Opportunity loss outside its integer bounds")
    return a, b, action, loss


def _mean(i, u):
    return Fraction(100, len(i)) * sum(Fraction(int(x), int(y)) for x, y in zip(i, u))


def construct(I, U) -> dict:
    """Return exact pooled-mIoU bounds for paired integer counts [n,a,c].

    A and B [c] are the total intersection and union at each independent
    optimum. classes [n,c] gives its zero-based arm choices, ties to the
    first arm. independent is their mean IoU in percent. For one class
    and any route z, the gap from A/B is sum_i loss[i,z_i] / (B*U_z).
    Since L <= U_z <= H, substituting H and flooring each scaled term
    before summing across classes gives a lower bound on this gap.

    cost and lower_cost [n,a] sum those per-class floors at scale 10**12
    using H and L respectively. upper subtracts the minimum H-cost per
    unit from the independent bound after rescaling to percent. For a
    feasible witness take lower_cost.argmin(1) and score its actual pooled
    counts. The floored L-cost alone does not certify an achieved value.

    All five arrays are int64. An unrepresentable L-cost raises OverflowError.
    Both percentages are unrounded fractions.Fraction values.
    """
    i, u = _counts(I), _counts(U)
    if i.shape != u.shape or (i > u).any():
        raise ValueError("Expected aligned counts with intersection <= union")
    n, arms, c = i.shape
    # Before enforcing the overall cap, even 2500*150*1.2e9 fits int64.
    high = u.max(axis=1).sum(axis=0)
    low = u.min(axis=1).sum(axis=0)
    if int(high.sum()) > _LIMIT or (low <= 0).any():
        raise ValueError("Excess total union or missing guaranteed class support")

    rows = np.arange(n)
    A, B = np.empty(c, np.int64), np.empty(c, np.int64)
    classes = np.empty((n, c), np.int64)
    cost = [0] * (n * arms)
    lower_cost = [0] * (n * arms)
    for k in range(c):
        a, b, action, loss = _optimum(i[:, :, k], u[:, :, k], rows)
        A[k], B[k], classes[:, k] = a, b, action
        high_den, low_den = b*int(high[k]), b*int(low[k])
        # tolist() supplies Python ints, including for scaled products and
        # sums. A small L can make the latter exceed even signed int64.
        for j, d in enumerate(loss.ravel().tolist()):
            if d:
                scaled = _SCALE*d
                cost[j] += scaled // high_den
                lower_cost[j] += scaled // low_den

    if max(lower_cost) > _I64_MAX:
        raise OverflowError("Exact lower_cost entry exceeds int64")
    cost = np.asarray(cost, dtype=np.int64).reshape(n, arms)
    lower_cost = np.asarray(lower_cost, dtype=np.int64).reshape(n, arms)
    if (cost > lower_cost).any() or (cost > c*_SCALE).any():
        raise ArithmeticError("Inconsistent class cost bounds")
    independent = _mean(A, B)
    penalty = sum(map(int, cost.min(axis=1)))
    upper = independent - Fraction(100*penalty, c*_SCALE)

    # Evaluate actual feasible complete-arm routings, keeping every unit.
    for table in (cost, lower_cost):
        z = table.argmin(axis=1)
        achieved = _mean(i[rows, z].sum(axis=0), u[rows, z].sum(axis=0))
        if not 0 <= achieved <= upper <= independent <= 100:
            raise ArithmeticError("Routing witness contradicts certified bounds")
    return dict(A=A, B=B, classes=classes, cost=cost, lower_cost=lower_cost,
                upper=upper, independent=independent)
