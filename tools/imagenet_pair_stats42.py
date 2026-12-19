"""Paired ImageNet-1K validation statistics for the H5 final and dense checkpoints."""

import numpy as np
from scipy.stats import binomtest


def _summarize(groups, counts):
    n = int(counts.sum())
    dense, native = groups[:, :2], groups[:, 2:4]
    delta = native.astype(np.int8) - dense

    # Whole-image resampling is multinomial over identical joint outcomes.
    # Start each population at seed 42 so excluded rows cannot affect its draws.
    draws = np.random.default_rng(42).multinomial(n, counts / n, size=20_000)
    tail = 0.025 / 4  # Two metrics on two populations.
    bounds = np.quantile((draws @ delta) * 100 / n, [0.025, 0.975, tail, 1 - tail], axis=0)
    result = {}
    for i, name in enumerate(("top1", "top5")):
        both = int(counts[dense[:, i] & native[:, i]].sum())
        gained = int(counts[delta[:, i] == 1].sum())
        lost = int(counts[delta[:, i] == -1].sum())
        discordant = gained + lost
        p = binomtest(gained, discordant, p=0.5, alternative="two-sided").pvalue if discordant else 1.0
        low, high, adj_low, adj_high = bounds[:, i].tolist()
        result[name] = dict(
            n=n, both=both, gained=gained, lost=lost, neither=n - both - discordant,
            delta_pp=100 * (gained - lost) / n, low_pp=low, high_pp=high,
            adj_low_pp=adj_low, adj_high_pp=adj_high, mcnemar_p=float(p),
        )
    return result


def contingency(dense: np.ndarray, native: np.ndarray, overlap: np.ndarray) -> list:
    """Count [disjoint, overlap] × dense × native for aligned validation images.

    Both outcome axes are ordered as top-5 miss, top-5 only, top-1 hit.
    """
    for name, values, shape in (("dense", dense, (50_000, 2)), ("native", native, (50_000, 2)),
                                ("overlap", overlap, (50_000,))):
        if (not isinstance(values, np.ndarray) or np.ma.isMaskedArray(values)
                or values.dtype != np.bool_ or values.shape != shape):
            raise ValueError(f"Expected {name} to be a boolean array of shape {shape}")
    if overlap.sum() != 799:
        raise ValueError("Expected 799 training overlaps")
    for name, values in (("dense", dense), ("native", native)):
        if np.any(values[:, 0] & ~values[:, 1]):
            raise ValueError(f"{name} top-1 hits must also be top-5 hits")

    # With nested correctness, the number of hits is exactly the outcome ID.
    cells = np.ravel_multi_index((overlap, dense.sum(axis=1), native.sum(axis=1)), (2, 3, 3))
    return np.bincount(cells, minlength=18).reshape(2, 3, 3).tolist()


def paired_counts(counts: list) -> dict:
    """Reproduce paired() from the 18 published contingency counts alone."""
    # Check before integer conversion so mixed JSON booleans/floats cannot pass.
    table = np.asarray(counts, dtype=object)
    if (np.ma.isMaskedArray(counts) or table.shape != (2, 3, 3)
            or any(type(x) is not int or not 0 <= x <= 50_000 for x in table.flat)):
        raise ValueError("Expected 2 x 3 x 3 nonnegative integer counts")
    table = table.astype(np.int64)
    if table.sum(axis=(1, 2)).tolist() != [49_201, 799]:
        raise ValueError("Expected 49,201 disjoint images and 799 overlaps")

    # Match the original lexicographic row order and omit empty groups so the
    # seeded multinomial produces identical draws, even for sparse tables.
    dense, native, overlap = np.nonzero(table.transpose(1, 2, 0))
    groups = np.column_stack((dense == 2, dense > 0, native == 2, native > 0))
    sizes = table[overlap, dense, native]
    disjoint = overlap == 0
    return dict(official=_summarize(groups, sizes),
                disjoint=_summarize(groups[disjoint], sizes[disjoint]))


def paired(dense: np.ndarray, native: np.ndarray, overlap: np.ndarray) -> dict:
    """Return native minus dense accuracy on aligned rows, with no per-image data.

    Columns indicate top-1 and top-5 correctness. True overlap marks training
    duplicates. Intervals are nominal 95% and family-wise 95% Bonferroni
    percentile bounds. McNemar p-values are exact, two-sided and unadjusted.
    """
    return paired_counts(contingency(dense, native, overlap))
