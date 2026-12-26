"""Secondary K72 donor comparison. Provide photo rates in COLUMNS order.

Keep the two scalar effects a separate family. The repeated fixed decoder and
its interaction are descriptive. Original group membership is checked against
the donor permutation on the full eligible panel, before partitioning by rank.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from tools.refcoco_decoder_stats import DRAWS, PHOTOS, SEED


TAGS = ("42-D", "43-D")
COLUMNS = ("scalar_matched", "scalar_wrong_image", "fixed_matched", "fixed_wrong_image")


def check_groups(groups, donors):
    if np.ma.isMaskedArray(groups) or np.ma.isMaskedArray(donors):
        raise ValueError("Masked donor groups")
    g, d = map(np.asarray, (groups, donors))
    if (any(x.shape != (PHOTOS,) or x.dtype.kind not in "iu" for x in (g, d))
            or not np.array_equal(np.sort(d), np.arange(PHOTOS))
            or not np.array_equal(d[d], np.arange(PHOTOS))
            or np.any(d == np.arange(PHOTOS))
            or not np.array_equal(np.sort(g), np.arange(PHOTOS//2).repeat(2))
            or not np.array_equal(g, g[d])):
        raise ValueError("Unexpected donor groups")
    return np.argsort(g, kind="stable").reshape(PHOTOS//2, 2)


def _group_ticks(rows, order):
    valid = np.asarray(rows)
    if (np.ma.isMaskedArray(rows) or valid.shape != (PHOTOS, 4) or valid.dtype.kind not in "fiu"
            or not np.isfinite(valid).all() or (valid < 0).any() or (valid > 1).any()):
        raise ValueError("Invalid photograph proportions")
    a, b, c, d = valid.astype(np.float64).T
    return (100 * np.column_stack((a-b, c-d, (c-d)-(a-b))))[order].mean(axis=1)


def _summarize(point, samples, contributions):
    # One nonzero donor group cannot support a reliable population interval.
    n = int((np.abs(contributions) > 1e-12).sum())
    support = ("constant" if np.ptp(contributions) < 1e-12 else
               "single" if n <= 1 else "supported")
    report = dict(estimate=float(point), active_groups=n, support=support,
                  lo95=None, hi95=None, adj_lo=None, adj_hi=None)
    if support == "supported":
        tail = float(Fraction(1, 40)/len(TAGS))
        bounds = np.quantile(samples, [.025, .975, tail, 1-tail], method="linear")
        report.update(zip(("lo95", "hi95", "adj_lo", "adj_hi"), map(float, bounds), strict=True))
    return report


def analyze(rows, groups, donors):
    if set(rows) != set(TAGS):
        raise ValueError("Expected both D fits")
    order = check_groups(groups, donors)
    contrasts = np.stack([_group_ticks(rows[t], order) for t in TAGS], axis=2)
    centers = contrasts.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.empty((DRAWS, len(TAGS)))
    for start in range(0, DRAWS, 128):
        block = draws[start:start+128]
        block[:] = contrasts[rng.integers(len(order), size=(len(block), len(order))), 0].mean(axis=1)
    cells = {}
    for col, k in enumerate(TAGS):
        rates = np.mean(np.array(rows[k], dtype=float), axis=0) * 100
        cells[k] = dict(accuracy_pct=dict(zip(COLUMNS, rates.tolist(), strict=True)),
                        scalar_mw=_summarize(centers[0, col], draws[:, col], contrasts[:, 0, col]),
                        fixed_mw=float(centers[1, col]), interaction=float(centers[2, col]))
    return dict(cells=cells, groups=len(order), photos=PHOTOS, seed=SEED, draws=DRAWS,
                unit="pp", adjusted_level=.975, family="Two secondary scalar matched minus donor effects",
                positive_both=all(c["scalar_mw"]["adj_lo"] is not None and c["scalar_mw"]["adj_lo"] > 0
                                  for c in cells.values()))
