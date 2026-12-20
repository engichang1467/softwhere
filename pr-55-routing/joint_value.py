"""Post hoc label-assisted average mIoU for one common arm per routing unit.

The caller authenticates unit and arm order. Counts can catch inconsistent
panels but cannot prove identity. Each seed pools its own intersections and
unions before taking the mean over classes. Average the two percentages
with equal weight. Sharing an assignment across seeds uses the same images,
so transfer of a label-assisted choice is no generalization test.

This envelope has no coverage constraint. Report both hit totals separately.
A qualifying witness establishes feasibility on the saved panel. Failure of
these few witnesses to clear two hit thresholds cannot prove infeasibility.
"""

from fractions import Fraction

import numpy as np

from routing_cohorts import _checked
from routing_verify import verify


_SCALE = 10**12
_PLACES = 10**8


def _aligned(b0, b1):
    a, b = _checked(b0), _checked(b1)
    if (a["I"].shape != b["I"].shape or a["I"].shape[1] not in (2, 5)
            or any(not np.array_equal(a[k], b[k]) for k in ("unit", "pixels", "targets"))):
        raise ValueError("Incompatible seed panels or routing units")
    for batch in (a, b):
        high = batch["hits"].max(axis=1)
        if high.max() > 144 or high.sum() >= 10_000:
            raise ValueError("Crowded hit counts outside the routing domain")
    # Each class's shared truth count must be between all intersections
    # and all unions. Together they must admit the same valid pixel total.
    low = np.maximum(a["I"].max(1), b["I"].max(1))
    high = np.minimum(a["U"].min(1), b["U"].min(1))
    pixels = a["pixels"][:, 0]
    if (low > high).any() or (low.sum(1) > pixels).any() or (high.sum(1) < pixels).any():
        raise ValueError("Incompatible cross-seed truth counts")
    return a, b


def _choose(cost, hits):
    # argmax takes the first arm on an exact hit tie among cost minimizers.
    return np.where(cost == cost.min(1, keepdims=True), hits, -1).argmax(1)


def _exact(x):
    return Fraction(int(x.numerator), int(x.denominator))


def _evaluate(batch, cert, ix, factor):
    i, u = (batch[k][ix].sum(0).tolist() for k in ("I", "U"))
    score = Fraction(100, len(i)) * sum(Fraction(x, y) for x, y in zip(i, u, strict=True))
    hits = int(batch["hits"][ix].sum())
    penalty = int(cert["cost"][ix].sum())
    ceiling = _exact(cert["independent"]) - penalty * factor
    if not (0 <= score <= ceiling <= _exact(cert["upper"])
            and 0 <= hits <= int(batch["targets"].sum())):
        raise ArithmeticError("Inconsistent seed witness or certificate")
    return score, hits


def envelope(b0, b1, c0, c1):
    """Return upper, witness, best_key and evaluations as JSON-safe aggregates.

    joint minimizes the sum of certified H-costs. first and second minimize
    their respective seed costs. Ties favor more corresponding covered
    components (combined hits for joint), then lower arm. constant_k fixes
    arm k on all units. Each route is applied unchanged to both seeds.

    best_key maximizes exact average mIoU among these feasible witnesses.
    Ties favor more combined hits, then lexicographically smaller choices,
    then the first equivalent key. Only the published endpoints are rounded
    outward at 1e-8 percentage points. No assignments leave this function.
    """
    b0, b1 = _aligned(b0, b1)
    for batch, cert in ((b0, c0), (b1, c1)):
        verify(batch["I"], batch["U"], cert)
    n, arms, classes = b0["I"].shape
    # Verification bounds each H-cost by classes * 10**12. Even a summed
    # pair over 2500 units is <= 7.5e17. Scale by 100 only in Python.
    cost = c0["cost"] + c1["cost"]
    factor = Fraction(100, classes * _SCALE)
    penalty = int(cost.min(1).sum())
    independent = _exact(c0["independent"]) + _exact(c1["independent"])
    upper = (independent - factor * penalty) / 2
    separate = (_exact(c0["upper"]) + _exact(c1["upper"])) / 2
    if not 0 <= upper <= separate <= 100:
        raise ArithmeticError("Shared ceiling contradicts independent seed bounds")

    routes = dict(joint=_choose(cost, b0["hits"] + b1["hits"]),
                  first=_choose(c0["cost"], b0["hits"]),
                  second=_choose(c1["cost"], b1["hits"]))
    routes.update({f"constant_{j}": np.full(n, j, dtype=np.int64) for j in range(arms)})
    row = np.arange(n)
    if int(cost[row, routes["joint"]].sum()) != penalty:
        raise ArithmeticError("Joint assignment fails minimum cost check")

    evaluations, order = {}, {}
    for key, route in routes.items():
        ix = row, route
        m0, h0 = _evaluate(b0, c0, ix, factor)
        m1, h1 = _evaluate(b1, c1, ix, factor)
        avg = (m0 + m1) / 2
        if avg > upper:
            raise ArithmeticError("Feasible average exceeds shared ceiling")
        order[key] = (-avg, -h0-h1, tuple(route.tolist()))
        evaluations[key] = dict(miou0=float(m0), miou1=float(m1),
                                hits0=h0, hits1=h1, avg=float(avg))
    best_key = min(order, key=order.get)
    best = -order[best_key][0]
    return dict(upper=-((-upper * _PLACES) // 1) / _PLACES,
                witness=((best * _PLACES) // 1) / _PLACES,
                evaluations=evaluations, best_key=best_key)
