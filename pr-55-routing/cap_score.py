"""Exact PR55 post hoc accounting for one common, coverage-feasible route.

The caller authenticates row/arm order, verifies both routing_bound certificates
and independently proves the supplied integer minimum. This scorer checks the
witness, including its cost and both hit constraints. It does not solve the
discrete minimization again. All assignments are label-assisted on saved counts.
"""

from fractions import Fraction

import numpy as np

from joint_value import _evaluate, _exact
from routing_cohorts import _checked
from routing_verify import _schema


_SCALE = 10**12
_CAPS = (99, 19)
_FLOORS = (5094, 5081)
_COMPONENTS = 8489


def _integer(x, limit):
    if type(x) is not int and not (isinstance(x, np.integer) and x.dtype.kind in "iu"):
        raise ValueError("Expected integer scalar")
    if not 0 <= int(x) <= limit:
        raise ValueError("Integer outside expected range")
    return int(x)


def _choices(route, n, arms):
    if isinstance(route, (list, tuple)):
        if len(route) != n:
            raise ValueError("Expected one arm per unit")
        return np.array([_integer(x, arms-1) for x in route], dtype=np.int64)
    if (not isinstance(route, np.ndarray) or np.ma.isMaskedArray(route)
            or route.shape != (n,) or route.dtype.kind not in "iu"
            or int(route.min()) < 0 or int(route.max()) >= arms):
        raise ValueError("Invalid complete-arm assignment")
    return np.asarray(route, dtype=np.int64)


def _seed(batch, cert, ix, factor, seed_index):
    n, arms, classes = batch["I"].shape
    _schema(cert, n, arms, classes)
    # Bind the verified class witnesses to this batch without re-optimizing.
    picks = ix[0][:, None], cert["classes"], np.arange(classes)
    for key, total in (("I", "A"), ("U", "B")):
        if not np.array_equal(batch[key][picks].sum(0), cert[total]):
            raise ValueError("Class witness does not match batch")
    cost = cert["cost"]
    if int(cost.max()) > classes * _SCALE:
        raise ValueError("Excess opportunity cost")
    independent = _exact(cert["independent"])
    upper = _exact(cert["upper"])
    # The per-seed sum is <= 2019 * 150 * 10**12. Multiply percentages
    # and weights only after converting the sums to Python integers.
    ratios = (Fraction(int(x), int(y)) for x, y in zip(cert["A"], cert["B"], strict=True))
    if (not 0 <= upper <= independent <= 100
            or independent != Fraction(100, classes) * sum(ratios)
            or independent - factor * int(cost.min(1).sum()) != upper):
        raise ValueError("Inconsistent single-seed ceiling")
    miou, hits = _evaluate(batch, cert, ix, factor)
    high = batch["hits"].max(1)
    cap = _CAPS[seed_index]
    if int(high.max()) > 144 or int(high.sum()) - hits > cap:
        raise ValueError("Route violates crowded hit constraint")
    if int(batch["targets"].sum()) == _COMPONENTS and int(high.sum()) - cap != _FLOORS[seed_index]:
        raise ValueError("Panel maxima and stated hit floors disagree")
    return miou, hits, int(cost[ix].sum()), independent, upper


def score(b0, b1, c0, c1, w, minimum_cost, route, refs):
    """Return exact mIoU percentages, two margins in pp, and two hit counts.

    b0 and b1 are aligned cohorts in seed 42, 43 order. refs are the exact
    grid percentages in that order. w weights the first seed out of eight.
    Both hit deficits must be within 99 and 19 even at w=0 or w=8. On the
    8,489-component panel these imply 5,094 and 5,081 hits respectively.

    attained is the smaller actual mIoU minus grid margin on this route.
    ceiling bounds the weighted margin for any feasible route and hence
    also its smaller margin. It need not bound either seed individually.
    The two feasible percentages miou0, miou1 and both margins are Fractions.
    Only hits0 and hits1 are ints. Leave publication rounding to the caller.
    """
    a, b = _checked(b0), _checked(b1)
    n, arms, classes = a["I"].shape
    if (n > 2019 or a["I"].shape != b["I"].shape
            or any(not np.array_equal(a[k], b[k]) for k in ("unit", "pixels", "targets"))):
        raise ValueError("Mismatched seed panels or unit definitions")
    if not isinstance(refs, tuple) or len(refs) != 2 or not all(type(x) is Fraction for x in refs):
        raise ValueError("Expected a pair of exact grid percentages")
    r0, r1 = map(_exact, refs)
    if not (0 <= r0 <= 100 and 0 <= r1 <= 100):
        raise ValueError("Grid percentage out of range")
    w = _integer(w, 8)
    minimum_cost = _integer(minimum_cost, n * 8 * classes * _SCALE)
    ix = np.arange(n), _choices(route, n, arms)
    factor = Fraction(100, classes * _SCALE)
    m0, h0, p0, i0, u0 = _seed(a, c0, ix, factor, 0)
    m1, h1, p1, i1, u1 = _seed(b, c1, ix, factor, 1)
    if w*p0 + (8-w)*p1 != minimum_cost:
        raise ValueError("Assignment cost does not match the verified minimum")

    def weighted(x, y):
        return (w*(x-r0) + (8-w)*(y-r1)) / 8

    attained = min(m0-r0, m1-r1)
    ceiling = weighted(i0, i1) - factor * minimum_cost / 8
    if not attained <= weighted(m0, m1) <= ceiling <= weighted(u0, u1):
        raise ArithmeticError("Inconsistent attained or optimistic paired margin")
    return dict(miou0=m0, miou1=m1, hits0=h0, hits1=h1,
                attained=attained, ceiling=ceiling)
