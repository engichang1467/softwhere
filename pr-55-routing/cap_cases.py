"""Post hoc shared-choice caps on previously verified PR55 routing counts.

Use one common unit and arm order across the two seeds. The caller authenticates
that order and both full certificates. No optimizer, observations or model
calls here. These label-aware arithmetic constraints do not define a predictor.
"""

from collections.abc import Mapping
from fractions import Fraction

import numpy as np

from routing_cohorts import _checked, _ints


_SCALE = 10**12
_UNION = 1_200_000_000
_MAX_COST = 8*150*_SCALE


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _percent(i, u):
    _require(np.all(u > 0), "Missing pooled class support")
    return Fraction(100, len(u)) * sum(Fraction(int(x), int(y)) for x, y in zip(i, u, strict=True))


def exact_grid(panel) -> Fraction:
    """Grid mIoU in exact percent. Pool counts before division over all classes."""
    arms = getattr(panel, "arms", None)
    _require(isinstance(arms, Mapping) and isinstance(arms.get("grid"), Mapping), "Missing grid")
    grid = arms["grid"]
    x = grid.get("intersection")
    _require(isinstance(x, np.ndarray) and x.ndim == 2
             and 1 <= x.shape[0] <= 2019 and 1 <= x.shape[1] <= 150, "Invalid grid dimensions")
    i, u = (_ints(grid.get(k), x.shape, _UNION) for k in ("intersection", "union"))
    # Even before checking total mass, 2019*150*_UNION fits int64.
    _require(np.all(i <= u) and int(u.sum()) <= _UNION, "Invalid grid counts")
    return _percent(i.sum(0), u.sum(0))


def _cost(batch, cert):
    """Bind the upper-bound table to these unit and arm rows, one class at a time."""
    i, u = batch["I"], batch["U"]
    n, a, c = i.shape
    _require(isinstance(cert, Mapping), "Missing certificate")
    for key, shape in (("A", (c,)), ("B", (c,)), ("classes", (n, c)),
                       ("cost", (n, a)), ("lower_cost", (n, a))):
        x = cert.get(key)
        _require(type(x) is np.ndarray and x.dtype == np.int64 and x.shape == shape,
                 "Invalid int64 certificate table")
    A, B, picks, cost = (cert[k] for k in ("A", "B", "classes", "cost"))
    _require(np.all((0 <= A) & (A <= B) & (0 < B) & (B <= _UNION))
             and 0 <= int(picks.min()) <= int(picks.max()) < a
             and 0 <= int(cost.min()) <= int(cost.max()) <= c*_SCALE
             and np.all(cost <= cert["lower_cost"]), "Invalid certificate domain")
    independent = _percent(A, B)
    upper = independent - Fraction(100*int(cost.min(1).sum()), c*_SCALE)
    _require(type(cert.get("independent")) is Fraction and type(cert.get("upper")) is Fraction
             and cert["independent"] == independent and cert["upper"] == upper
             and 0 <= upper <= independent <= 100, "Inconsistent certificate percentages")

    rows = np.arange(n)
    expected = np.zeros((n, a), dtype=np.int64)
    for k in range(c):
        p, q = int(A[k]), int(B[k])
        x, y, z = i[:, :, k], u[:, :, k], picks[:, k]
        _require(int(x[rows, z].sum()) == p and int(y[rows, z].sum()) == q,
                 "Class witness belongs to different counts")
        # Per row with h=max U, scores lie in [-p*h,(q-p)*h].
        # Thus scores, gaps and residual sums fit q*H <= _UNION**2.
        score = q*x - p*y
        best = score.max(1)
        _require(int(best.sum()) == 0, "Class witness fails optimality")
        high = int(y.max(1).sum())
        gap = best[:, None] - score
        # Use Python ints for the scaled numerator. Each resulting floor
        # is <= 10**12. Only one [units,arms] object array is needed at a time.
        scaled = gap.astype(object)
        scaled *= _SCALE
        scaled //= q*high
        expected += scaled.astype(np.int64)
    _require(np.array_equal(cost, expected), "Upper costs do not match aligned counts")
    return cost


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _deficits(hits, floor):
    _require(_integer(floor) and 0 <= int(floor) <= 2**63-1, "Invalid hit floor")
    best = hits.max(1)
    total = int(best.sum())
    _require(int(best.max()) <= 144 and total < 10_000, "Outside hit bounds")
    limit = total - int(floor)
    _require(limit <= 100, "Deficit limit exceeds solver domain")
    return best[:, None] - hits, limit


def case(b0, b1, c0, c1, floor0, floor1, w):
    """Return private (D0, D1, C, limit0, limit1) for seeds 42 and 43.

    Inputs are the aligned cohort batches and their already verified routing
    certificates. D0, D1 and C are int64 [units,arms]. D is the loss of
    crowded hits versus that seed's best arm in each unit. A shared route
    meets both floors iff each sum of deficits <= its integer limit. A
    negative limit proves infeasibility. Nonnegative limits must be <=100.

    Minimize C = w*cost0 + (8-w)*cost1 subject to both limits, even at
    w=0 or w=8. For minimum total m the weighted mean mIoU upper in percent
    is (w*independent0 + (8-w)*independent1 - 100*m/(classes*10**12))/8.
    Use exact fractions. An attained lower requires scoring the same chosen
    route on each seed's actual pooled counts. Neither quantity generalizes.
    """
    _require(_integer(w) and 0 <= int(w) <= 8, "Expected integer weight in 0..8")
    w = int(w)
    left, right = _checked(b0), _checked(b1)
    _require(left["I"].shape == right["I"].shape and len(left["I"]) <= 2019
             and all(np.array_equal(left[k], right[k]) for k in ("unit", "targets", "pixels")),
             "Unpaired unit, arm, class or support dimensions")
    lo = np.maximum(left["I"].max(1), right["I"].max(1))
    hi = np.minimum(left["U"].min(1), right["U"].min(1))
    pixels = left["pixels"][:, 0]
    _require(np.all(lo <= hi) and np.all(lo.sum(1) <= pixels) and np.all(hi.sum(1) >= pixels),
             "Incompatible shared class support")
    d0, limit0 = _deficits(left["hits"], floor0)
    d1, limit1 = _deficits(right["hits"], floor1)
    # Each weighted entry <= 8*150*10**12. A route's maximum total
    # <= 2019*_MAX_COST = 2.4228e18, including the endpoint weights.
    cost = w*_cost(left, c0) + (8-w)*_cost(right, c1)
    _require(0 <= int(cost.min()) <= int(cost.max()) <= _MAX_COST
             and int(cost.max(1).sum()) < 2_500_000_000_000_000_000, "Weighted cost outside bounds")
    return d0, d1, cost, limit0, limit1
