"""Exact, independent PR55 certificate check for one aligned routing panel.

I and U are paired [unit, arm, class] counts for a single seed. The caller
aggregates linked scenes before this check, and supplies a separate panel
for any image-level sensitivity. A feasible route selects one complete arm
per unit, simultaneously for all classes. The independent percentage lets
each class choose separately. The joint upper subtracts an unavoidable loss
from that relaxation. Neither label-assisted calculation is a predictor.

No solver, optimized routing module, observation files or model are used.
All signed products, scaled floors and ratio arithmetic use Python integers
or Fractions. The verifier emits no choices, per-class data or input values.
"""

from collections.abc import Mapping
from fractions import Fraction

import numpy as np


_LIMIT = 1_200_000_000
_SCALE = 10**12
_MAX = 2**63 - 1
_KEYS = {"A", "B", "classes", "cost", "lower_cost", "upper", "independent"}


def _counts(I, U):
    if (type(I) is not np.ndarray or type(U) is not np.ndarray
            or I.ndim != 3 or U.shape != I.shape):
        raise ValueError("Expected paired unit by arm by class count arrays")
    n, arms, classes = I.shape
    if not (1 <= n <= 2500 and 2 <= arms <= 5 and 1 <= classes <= 150):
        raise ValueError("Routing dimensions outside the specified range")
    for x in (I, U):
        if x.dtype.kind not in "iu" or int(x.min()) < 0 or int(x.max()) > _LIMIT:
            raise ValueError("Counts must be bounded nonnegative integers")
    # Validate before narrowing. Even the pre-check reduction over all
    # unit/class maxima is at most 2500 * 150 * 1.2e9 < 2**63.
    I, U = (v.astype(np.int64, copy=False) for v in (I, U))
    if (I > U).any():
        raise ValueError("Intersection exceeds union")
    high = U.max(axis=1).sum(axis=0).tolist()
    low = U.min(axis=1).sum(axis=0).tolist()
    if sum(high) > _LIMIT or min(low) <= 0:
        raise ValueError("Exceeded total union budget or empty minimum class support")
    return I, U, high, low


def _schema(cert, n, arms, classes):
    if not isinstance(cert, Mapping) or set(cert) != _KEYS:
        raise ValueError("Unexpected routing certificate fields")
    shapes = dict(A=(classes,), B=(classes,), classes=(n, classes),
                  cost=(n, arms), lower_cost=(n, arms))
    for key, shape in shapes.items():
        x = cert[key]
        if type(x) is not np.ndarray or x.dtype != np.int64 or x.shape != shape:
            raise ValueError("Invalid int64 certificate array: " + key)
    actions = cert["classes"]
    if int(actions.min()) < 0 or int(actions.max()) >= arms:
        raise ValueError("Class witness selected an invalid arm")
    if (cert["cost"] < 0).any() or (cert["lower_cost"] < 0).any():
        raise ValueError("Opportunity costs cannot be negative")
    for key in ("independent", "upper"):
        if type(cert[key]) is not Fraction:
            raise ValueError("Expected an exact Fraction percentage: " + key)


def _witness(I, U, table):
    """Exact percentage for a feasible route induced by one floor table."""
    n, arms, classes = I.shape
    # min keeps the lowest arm index on a tie. Each choice applies to
    # every class. The two reductions are bounded by the union budget.
    route = [min(range(arms), key=row.__getitem__) for row in table]
    i, u = (x[np.arange(n), route].sum(axis=0).tolist() for x in (I, U))
    return Fraction(100, classes) * sum(Fraction(a, b) for a, b in zip(i, u, strict=True))


def _percentage(value, exact, name):
    # Keep NumPy scalar arithmetic out of Fraction comparisons as well.
    for got, want in ((value.numerator, exact.numerator), (value.denominator, exact.denominator)):
        if (not isinstance(got, (int, np.integer)) or isinstance(got, (bool, np.bool_))
                or int(got) != want):
            raise ValueError("Incorrect unrounded percentage: " + name)


def verify(I: np.ndarray, U: np.ndarray, cert: Mapping) -> None:
    """Return None for a valid certificate, otherwise raise ValueError.

    A, B are feasible class totals from classes[n,c]. For each class the
    sum of minimum residuals A*U - B*I must be zero, equivalently the sum
    of maximum gains B*I - A*U must be zero. This certifies optimality
    without rerunning a fractional optimizer. Any feasible class optimum
    is acceptable, including ties.

    cost and lower_cost sum individual class floors at H and L respectively.
    Only H determines the joint upper. L supplies another feasible routing
    candidate. Both percentages must be exact Fractions before publication
    rounding. An exact cost exceeding the int64 schema fails closed.
    """
    I, U, high, low = _counts(I, U)
    n, arms, classes = I.shape
    _schema(cert, n, arms, classes)
    costs = [[0] * arms for _ in range(n)]
    lower = [[0] * arms for _ in range(n)]
    ratios = Fraction(0)
    for c in range(classes):
        a, b = int(cert["A"][c]), int(cert["B"][c])
        if not (0 <= a <= b and low[c] <= b <= high[c]):
            raise ValueError("Impossible class witness totals")
        picks = cert["classes"][:, c].tolist()
        intersections, unions = I[:, :, c].tolist(), U[:, :, c].tolist()
        if (sum(row[k] for row, k in zip(intersections, picks, strict=True)) != a
                or sum(row[k] for row, k in zip(unions, picks, strict=True)) != b):
            raise ValueError("Class totals do not match the supplied witness")

        high_den, low_den = b * high[c], b * low[c]
        residual = 0
        for j, (ix, ux) in enumerate(zip(intersections, unions, strict=True)):
            values = [a * u - b * i for i, u in zip(ix, ux, strict=True)]
            best = min(values)
            residual += best
            for k, v in enumerate(values):
                scaled = (v - best) * _SCALE
                costs[j][k] += scaled // high_den
                lower[j][k] += scaled // low_den
        if residual != 0:
            raise ValueError("Class witness fails the exact optimality condition")
        ratios += Fraction(a, b)

    for key, expected in (("cost", costs), ("lower_cost", lower)):
        if max(map(max, expected)) > _MAX:
            raise ValueError("Exact cost cannot fit the int64 certificate: " + key)
        if cert[key].tolist() != expected:
            raise ValueError("Incorrect per-action sum of class floors: " + key)

    independent = Fraction(100, classes) * ratios
    penalty = Fraction(100 * sum(map(min, costs)), classes * _SCALE)
    upper = independent - penalty
    _percentage(cert["independent"], independent, "independent")
    _percentage(cert["upper"], upper, "upper")
    feasible = max(_witness(I, U, costs), _witness(I, U, lower))
    if not 0 <= feasible <= upper <= independent <= 100:
        raise ValueError("Inconsistent feasible and relaxed percentages")
