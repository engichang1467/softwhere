"""Exact supported routes for the post hoc, label-assisted PR55 cost bound.

One choice uses a whole fitted arm for a unit. For total floored opportunity
cost C and crowded hits H, minimize C - price * H. A positive price rewards
hits. Cost is a surrogate derived from labels, so a route's achieved mIoU
must be computed separately from its pooled counts. These witnesses imply
neither a deployable selector nor performance beyond the supplied panel.
"""

from collections import defaultdict
from fractions import Fraction

import numpy as np


def _rows(values, limit):
    if (not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values)
            or values.ndim != 2 or values.dtype.kind not in "iu"
            or not 1 <= values.shape[0] <= 2500 or not 2 <= values.shape[1] <= 5
            or int(values.min()) < 0 or int(values.max()) > limit):
        raise ValueError("Expected a bounded integer routing matrix")
    # Convert before negation, subtraction or cross-products, even for uint64.
    return np.asarray(values).tolist()


def _path(cost, hits):
    """Yield a shared mutable route and its exact totals at each switch."""
    costs = _rows(cost, 150 * 10**12)
    counts = _rows(hits, 144)
    if cost.shape != hits.shape:
        raise ValueError("Cost and hit matrices must align")

    route = np.empty(len(costs), dtype=np.int64)
    changes = defaultdict(list)
    total_cost = total_hits = 0
    arms = range(cost.shape[1])
    for i, (c, h) in enumerate(zip(costs, counts, strict=True)):
        j = min(arms, key=lambda k: (c[k], -h[k], k))
        route[i] = j
        total_cost += c[j]
        total_hits += h[j]
        # The local winner stays optimal until a higher-hit line meets it.
        # At a multiway crossing the highest-hit tied line wins immediately.
        # This makes the next crossing strictly later and skips collinear arms.
        while True:
            crossings = ((Fraction(c[k] - c[j], h[k] - h[j]), -h[k], k)
                         for k in arms if h[k] > h[j])
            event = min(crossings, default=None)
            if event is None:
                break
            price, _, k = event
            changes[price].append((i, k, c[k] - c[j], h[k] - h[j]))
            j = k

    yield Fraction(0), route, total_cost, total_hits
    for price in sorted(changes):
        for i, k, dc, dh in changes[price]:
            route[i] = k
            total_cost += dc
            total_hits += dh
        yield price, route, total_cost, total_hits


def frontier(cost, hits):
    """Return private int64 routes and reduced rational prices in matching order.

    The first penalty is (0, 1). Each inclusive switch favors more hits and
    then the smaller arm index within each unit. Equal prices switch together.
    Total hits strictly increase through the cheapest maximum-hit route.
    Endpoints omit unsupported Pareto points and intermediate tied choices.
    """
    routes, penalties = [], []
    for price, route, _, _ in _path(cost, hits):
        routes.append(route.copy())
        penalties.append((price.numerator, price.denominator))
    return {"routes": routes, "penalties": penalties}


def constrained(cost, hits, minimum):
    """Return (dual cost lower bound, earliest maximizing price), or None.

    For total hit floor M, maximize min_z [C(z) + price * (M - H(z))] over
    nonnegative rational prices. Between switches the slope is M - H, so
    the first route reaching M gives the leftmost maximum. This needs no
    route snapshots. A jump across M can leave a discrete optimality gap.

    With the specified floored costs, subtract bound / 10**12 from the sum
    of independent class IoU ceilings before multiplying by 100 / classes.
    This gives an mIoU upper bound for routes meeting M, not an attained IoU.
    """
    if isinstance(minimum, Fraction):
        # Fraction can carry fixed-width NumPy numerators and denominators.
        minimum = Fraction(int(minimum.numerator), int(minimum.denominator))
    elif type(minimum) is int or (isinstance(minimum, np.integer) and minimum.dtype.kind in "iu"):
        minimum = int(minimum)
    else:
        raise ValueError("Expected an exact total hit threshold")
    for price, _, c, h in _path(cost, hits):
        if h >= minimum:
            return Fraction(c) + price * (minimum - h), price
    return None
