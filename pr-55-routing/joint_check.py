"""Independent exact check of a shared-arm, two-seed PR55 coverage frontier.

Each row is one routing unit. The same arm must supply the two seed counts
in that row. The caller authenticates unit and arm order, and separately
supplies a scene panel or an image panel. No threshold or weighting is
applied, so unsupported nondominated points are retained. This retrospective
label-assisted bound provides no routing rule for new examples.
"""

import numpy as np


def _prune(keys, stride):
    """Keep the maximal coordinate pairs of a nonempty set of packed keys."""
    # Descending lexicographic order visits the best second coordinate
    # first at equal first coordinate. Keep a strict running record only.
    descending = np.sort(keys, axis=None)[::-1]
    best = np.maximum.accumulate(descending % stride)
    keep = np.empty(len(descending), dtype=bool)
    keep[0] = True
    keep[1:] = best[1:] > best[:-1]
    return descending[keep][::-1]


def _frontier(h0, h1, stride):
    # Every partial second-coordinate sum is strictly below stride, so
    # addition never carries into the first coordinate. The largest key is
    # at most 9999*10000 + 9999, safely within int64.
    frontier = np.zeros(1, dtype=np.int64)
    fixed = 0
    for options in h0 * stride + h1:
        increments = _prune(options, stride)
        if len(increments) == 1:
            # A common translation preserves all dominance relations.
            fixed += int(increments[0])
            continue
        # Retain all pairwise sums before pruning. A dominated prefix and
        # its dominator have exactly the same possible future increments.
        frontier = _prune(frontier[:, None] + increments[None, :], stride)
    return frontier + fixed


def verify(H0: np.ndarray, H1: np.ndarray, pairs: np.ndarray) -> None:
    """Check every nondominated pair, raising ValueError on any discrepancy.

    H0 and H1 are aligned int64 [n,2] or [n,5] counts (up to 2019 units,
    allowing small synthetic panels). pairs is int64 [k,2] in strictly
    increasing seed-zero total and strictly decreasing seed-one total.
    Higher counts are better on both axes. Equal attainable pairs appear
    once. No inputs are mutated or returned.
    """
    if (type(H0) is not np.ndarray or type(H1) is not np.ndarray
            or H0.dtype != np.int64 or H1.dtype != np.int64
            or H0.ndim != 2 or H1.shape != H0.shape
            or not 1 <= H0.shape[0] <= 2019 or H0.shape[1] not in (2, 5)):
        raise ValueError("Expected aligned int64 counts with two or five arms")
    if any(x.min() < 0 or x.max() > 144 for x in (H0, H1)):
        raise ValueError("Invalid per-unit covered count")
    # The preceding bounds limit each reduction to 2019 * 144.
    hi0, hi1 = (int(x.max(axis=1).sum()) for x in (H0, H1))
    if max(hi0, hi1) >= 10_000:
        raise ValueError("Seed total exceeds the coverage domain")
    if (type(pairs) is not np.ndarray or pairs.dtype != np.int64 or pairs.ndim != 2
            or pairs.shape[1] != 2 or not 1 <= len(pairs) <= min(hi0, hi1) + 1):
        raise ValueError("Invalid frontier shape or dtype")
    x, y = pairs.T
    if ((pairs < 0).any() or (x > hi0).any() or (y > hi1).any()
            or (x[1:] <= x[:-1]).any() or (y[1:] >= y[:-1]).any()):
        raise ValueError("Frontier out of range, repeated or incorrectly ordered")
    stride = hi1 + 1
    expected = _frontier(H0, H1, stride)
    if not np.array_equal(expected, x * stride + y):
        raise ValueError("Frontier is incomplete or contains a non-frontier pair")
