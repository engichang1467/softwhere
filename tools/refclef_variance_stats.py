"""Variance-only inference. Do not expose effect means or outcome counts."""

from __future__ import annotations

import json
import math
from collections import Counter
from statistics import NormalDist

import numpy as np
from scipy.stats import chi2

ALPHA = .05 / 4
N_BLOCKS = 200
DRAWS = 20_000
TARGETS = ("content", "additions")
READERS = ("42-B", "43-B")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def divergence(q, u):
    """Bernoulli divergence, also valid for the tail of a bounded mean."""
    if q == u:
        return 0.
    if q == 0:
        return -math.log1p(-u)
    if u == 1:
        return math.inf
    return q * math.log(q/u) + (1-q) * math.log((1-q)/(1-u))


def upper_sd(q, n=N_BLOCKS):
    """Upper SD in pp from the uncentered second moment in fraction units."""
    check(0 <= q <= 1 and type(n) is int and n > 0, "invalid bounded input")
    if q == 1:
        return 100.
    lo, hi = q, 1.
    for _ in range(60):
        mid = (lo+hi)/2
        if divergence(q, mid)*n < -math.log(ALPHA):
            lo = mid
        else:
            hi = mid
    return 100*math.sqrt(hi)


def pack_block(observations):
    """RR, DR, reference additions, random additions. Four recipients per block."""
    check(len(observations) == 4 and all(len(x) == 4 and
          all(type(c) is bool for c in x) for x in observations), "missing or invalid cell")
    return [sum(x[0]-x[1] for x in observations),
            *(sum(x[2]-x[3] for x in observations[i:i+2]) for i in (0, 2))]


def band(n, total, squares, step):
    # Exact integer comparison including boundaries at multiples of two pp.
    lower = math.isqrt((squares*n-total*total)*step*step//(n*(n-1)))//2 * 2
    return (lower, lower+2)


def release_scale(values, step):
    """Return only a coarse SD range and upward-rounded bound. No signed totals."""
    n = len(values)
    check((n, step) in ((200, 25), (400, 50)) and
          all(type(x) is int and abs(x)*step <= 100 for x in values), "bad unit or lattice")
    squares = sum(x*x for x in values)
    sd_band = band(n, sum(values), squares, step)
    possible = 1
    size = 0
    # Even fixing all absolute differences, require multiple possible absolute
    # means under the disclosed band. Sign reversal alone is insufficient.
    for x in values:
        possible |= possible << abs(x)
        size += abs(x)
    options = [size-2*k for k in range(size//2+1) if (possible >> k) & 1]
    bands = Counter(band(n, t, squares, step) for t in options)
    suppressed = {k for k, count in bands.items() if count < 5}
    # Suppression is itself observable. Pool another band if necessary so
    # that a hidden band does not distinguish a very small set of magnitudes.
    if 0 < sum(bands[k] for k in suppressed) < 5 and len(suppressed) < len(bands):
        suppressed.add(min(bands.keys()-suppressed, key=lambda k: (bands[k], k)))
    q = squares * (step/100)**2 / n
    # For additions, q is equivalently the mean of 200 two-photo mean squares.
    upper = 2 * math.ceil(upper_sd(q)/2)
    if sd_band in suppressed:
        sd_band = None
    if sum(x != 0 for x in values) < 10 or len(options) < 5:
        # No second-moment limit for sparse cells. Use the full mathematical
        # bound for planning, and reveal neither support nor exact dispersion.
        return dict(sd_band_pp=None, upper_pp=100)
    return dict(sd_band_pp=sd_band, upper_pp=upper)


def reader_scales(rows):
    from statistics import stdev
    from scipy.stats import chi2
    check(len(rows) == N_BLOCKS and all(len(x) == 3 for x in rows), "incomplete cohort")
    result = {}
    for key, values, step in (("content", [r[0] for r in rows], 25),
                              ("additions", [x for r in rows for x in r[1:]], 50)):
        report = release_scale(values, step)
        n = len(values)
        # A separate moment computation checks centering and the private
        # Gaussian diagnostic. It is never exported as another constraint.
        sd = stdev(values) * step
        diagnostic = sd * math.sqrt((n-1)/chi2.ppf(ALPHA, n-1))
        check(math.isfinite(diagnostic) and diagnostic >= sd, "nonfinite dispersion")
        if report["sd_band_pp"] is not None:
            a, b = report["sd_band_pp"]
            check(a-1e-10 <= sd <= b+1e-10, "dispersion audit")
        check(report == release_scale([-x for x in values], step), "sign leak")
        result[key] = report
    return result


def checked_scales(scales):
    """Reconstruct from an exact allowlist. Never forward arbitrary nested fields."""
    check(type(scales) is dict and set(scales) == set(TARGETS), "unexpected scale")
    safe = {}
    for name, minimum in zip(TARGETS, (18, 20), strict=True):
        x = scales[name]
        check(type(x) is dict and set(x) == {"upper_pp", "sd_band_pp"}, "unknown field")
        u, a = x["upper_pp"], x["sd_band_pp"]
        check(type(u) is int and minimum <= u <= 100 and u % 2 == 0, "invalid limit")
        if a is not None:
            check(type(a) in (tuple, list) and len(a) == 2 and
                  all(type(v) is int and v % 2 == 0 for v in a)
                  and 0 <= a[0] <= u and a[1] == a[0]+2, "invalid band")
        safe[name] = dict(upper_pp=u, sd_band_pp=None if a is None else list(a))
    return safe


def combine(records):
    check(set(records) == set(READERS), "reader mismatch")
    result, marginals = {}, []
    normal = NormalDist()
    for reader in READERS:
        scales = checked_scales(records[reader])
        for endpoint, n in zip(TARGETS, (1600, 3200), strict=True):
            u = scales[endpoint]["upper_pp"]
            p = normal.cdf(math.sqrt(n)/u - normal.inv_cdf(.95))
            marginals.append(p)
            scales[endpoint]["planning_power"] = p
        result[reader] = scales
    floor = max(0., 1-math.fsum(1-x for x in marginals))
    return dict(scales=result, floor=floor, limiting_marginal=min(marginals),
                design_floor_reached=floor >= .80, scientific_release=False, training=False)


def summarize(records):
    return combine({k: reader_scales(rows) for k, rows in records.items()})


def coverage():
    """Synthetic preflight, keeping the published decision rule fixed."""
    rng = np.random.default_rng(42)
    rows = []
    for unit, n, independent in (("content", 200, 200), ("photo", 400, 400),
                                  ("photo_perfect_dependence", 400, 200)):
        for step in ((25, 100) if unit == "content" else (50, 100)):
            for freq in (0., .01, .05, .2):
                for one_sided in (False, True):
                    signed = freq if one_sided else 0.
                    true_sd = step*math.sqrt(freq - signed**2)
                    plus = freq if one_sided else freq/2
                    counts = rng.multinomial(independent, [plus, freq-plus, 1-freq], size=DRAWS)
                    positive, negative = counts[:,0], counts[:,1]
                    total = (positive-negative)*(n//independent)
                    active = positive+negative
                    s2 = step**2 * (active*(n//independent) - total**2/n) / (n-1)
                    gaussian = np.sqrt(np.maximum(0., s2)*(n-1)/chi2.ppf(ALPHA, n-1))
                    # One bounded observation per block, even for independent photos.
                    unique, inv = np.unique(active, return_inverse=True)
                    safe = np.array([upper_sd(k/independent*(step/100)**2)
                                     for k in unique])[inv]
                    rows.append(dict(unit=unit, frequency=freq, step=step, one_sided=one_sided,
                                     true_sd_pp=true_sd,
                                     gaussian=float(np.mean(gaussian+1e-12 >= true_sd)),
                                     bounded=float(np.mean(safe+1e-12 >= true_sd))))
    return dict(seed=42, draws=DRAWS, target=1-ALPHA, synthetic=rows)


if __name__ == "__main__":
    print(json.dumps(coverage(), sort_keys=True, indent=2, allow_nan=False))
