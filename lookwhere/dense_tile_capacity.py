"""Exact, label-informed one-hit capacity of the PR58 K72 tiles. Analysis only."""

from collections.abc import Mapping

import numpy as np

from .dense_budget import grid
from .dense_disruption import GRID, K, require_d2


_COUNTS = ("targets", "reachable", "maximum", "center_hits")


def _geometry():
    centers = grid(K)
    y, x = divmod(centers, GRID)
    # A separation of four in either axis permits both cells to move one
    # step toward each other without ever violating D2.
    gap = np.maximum(abs(y[:, None] - y), abs(x[:, None] - x))
    if (centers.shape != (K,) or centers.dtype != np.int64
            or min(y.min(), x.min()) < 1 or max(y.max(), x.max()) >= GRID - 1
            or (gap[np.triu_indices(K, 1)] < 4).any()):
        raise ValueError("Invalid K72 center spacing or edge clearance")
    offsets = np.array([dy * GRID + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    return centers, centers[:, None] + offsets


def _targets(labels):
    if (not isinstance(labels, np.ndarray) or labels.dtype != np.int16
            or labels.ndim != 2 or not len(labels) or labels.shape[1] != GRID**2
            or labels.min() < -1 or labels.max() >= GRID**2 // 3):
        raise ValueError("Expected nonempty int16 [N,1369] component grids with -1 background")
    counts = labels.max(axis=1).astype(np.int64) + 1
    for row in labels:
        sizes = np.bincount(row[row >= 0])
        if ((sizes < 3) | (sizes > 25)).any():
            raise ValueError("Expected contiguous component IDs with 3–25 sites each")
    return counts


def _match(row, centers, options):
    """Augment in cell order. The first occurrence of an edge has the lowest site ID."""
    owner = {}
    sites = centers.copy()
    neighbors = row[options].tolist()

    def augment(cell, seen):
        for offset, label in enumerate(neighbors[cell]):
            if label < 0 or label in seen:
                continue
            seen.add(label)
            if label not in owner or augment(owner[label], seen):
                owner[label] = cell
                sites[cell] = options[cell, offset]
                return True
        return False

    for cell in range(K):
        augment(cell, set())
    return sites, len(owner)


def _check_cover(edges, owner):
    """König certificate from the witness alone, independent of the optimizer."""
    # Initially all unmatched cells are reachable. Follow every incident
    # edge to the right, then matched edges back to their left endpoints.
    left = np.zeros(K, dtype=bool)
    left[list(owner.values())] = True
    while True:
        right = edges[~left].any(axis=0)
        reached = [cell for label, cell in owner.items() if left[cell] and right[label]]
        if not reached:
            break
        left[reached] = False
    # Unreached cells plus reached components must cover every edge with
    # exactly as many vertices as the witness has distinct component hits.
    if (edges & ~left[:, None] & ~right[None, :]).any() or left.sum() + right.sum() != len(owner):
        raise ValueError("No equal-size vertex cover for the claimed matching")


def verify_certificate(labels: np.ndarray, result: Mapping[str, np.ndarray]) -> None:
    """Reconstruct and verify the matching and its dual upper bound on every row."""
    targets = _targets(labels)
    if not isinstance(result, Mapping) or set(result) != {*_COUNTS, "sites"}:
        raise ValueError("Expected the four capacity counts and a witness")
    for name, values in result.items():
        shape = (len(labels), K) if name == "sites" else (len(labels),)
        if not isinstance(values, np.ndarray) or values.dtype != np.int64 or values.shape != shape:
            raise ValueError(f"Invalid capacity array {name}")
    centers, options = _geometry()
    require_d2(result["sites"])
    for i, (row, sites) in enumerate(zip(labels, result["sites"], strict=True)):
        if not (options == sites[:, None]).any(axis=1).all():
            raise ValueError("Witness outside its assigned tile")
        # Build an independent incidence matrix, discarding background only.
        ids = row[options]
        edges = np.zeros((K, targets[i] + 1), dtype=bool)
        edges[np.arange(K)[:, None], ids + 1] = True
        edges = edges[:, 1:]
        picked = row[sites]
        hits = np.unique(picked[picked >= 0]).size
        baseline = row[centers]
        expected = (targets[i], edges.any(axis=0).sum(), hits, np.unique(baseline[baseline >= 0]).size)
        if any(result[k][i] != v for k, v in zip(_COUNTS, expected, strict=True)):
            raise ValueError("Capacity counts disagree with labels or witness")

        # Every moved cell must be matched. Unmatched centers can hit a
        # previously matched component, even at a non-minimal site for it.
        first = (ids == picked[:, None]).argmax(axis=1)
        valid = (picked >= 0) & (sites == options[np.arange(K), first])
        moved = sites != centers
        owner = {int(picked[j]): j for j in np.flatnonzero(moved)}
        if (moved & ~valid).any() or len(owner) != moved.sum():
            raise ValueError("Moved sites must be distinct matched components at lowest site ID")
        for j in np.flatnonzero(valid):
            owner.setdefault(int(picked[j]), j)
        if len(owner) != hits:
            raise ValueError("Missing lowest-ID representative for a covered component")
        _check_cover(edges, owner)


def capacity(labels: np.ndarray) -> dict[str, np.ndarray]:
    """Count all images in input order, leaving crowd filtering to the caller.

    Inaccessible = targets - reachable. Competition = reachable - maximum.
    The returned witness is private and must never drive model predictions.
    """
    targets = _targets(labels)
    centers, options = _geometry()
    reachable, maximum, center_hits = (np.empty_like(targets) for _ in range(3))
    sites = np.empty((len(labels), K), dtype=np.int64)
    for i, row in enumerate(labels):
        sites[i], maximum[i] = _match(row, centers, options)
        reachable[i] = len(set(row[options].ravel().tolist()) - {-1})
        center_hits[i] = len(set(row[centers].tolist()) - {-1})
    result = dict(targets=targets, reachable=reachable, maximum=maximum,
                  center_hits=center_hits, sites=sites)
    verify_certificate(labels, result)
    return result
