"""Descriptive Study A recall from saved ADE selections. No model or RGB access."""

import numpy as np
from PIL import Image
import torch

from . import ablation_stats
# Import the same helpers as stage2_recall, without its script-local imports.
from .softwhere_experiment_utils import connected_components
from .transfer_data import _GRID, _patch_modes


def _pooled(rows, draws):
    """As in Stage 2, include zero-denominator images and redraw all-empty draws."""
    table = torch.as_tensor(rows, dtype=torch.float64)
    if draws == ablation_stats.BOOTSTRAP_DRAWS:
        return ablation_stats._pooled_counts(table, seed=42).numpy()
    # The legacy helper fixes the draw count. Support custom counts without
    # mutating its global settings or gathering the entire resampled dataset.
    rng = torch.Generator().manual_seed(42)
    totals = table.new_empty((draws + 1, table.size(1)))
    totals[0] = table.sum(0)
    start = 1
    while start <= draws:
        chunk = min(draws + 1 - start, max(1, 262_144 // table.numel()))
        idx = torch.randint(len(rows), (chunk, len(rows)), generator=rng)
        sums = table[idx].sum(1)
        sums = sums[sums[:, 0] > 0]
        totals[start:start + len(sums)] = sums
        start += len(sums)
    return totals.numpy()


def _ordering(totals, names):
    """Columns are component count, LookWhere D2, seed-specific head, LookWhere."""
    gains = 100 * (totals[:, 1:-1] - totals[:, 2:]) / totals[:, :1]
    pairs = []
    for higher, lower, gain in zip(names[:-1], names[1:], gains.T, strict=True):
        samples = gain[1:]
        bound, lo, nominal, hi = np.quantile(samples, [.05 / 4, .025, .05, .975]).tolist()
        pairs.append(dict(higher=higher, lower=lower, gain_pp=float(gain[0]), ci95_pp=[lo, hi],
                          lower95_pp=nominal, lower98_75_pp=bound,
                          positive_frequency=float((samples > 0).mean()),
                          tie_frequency=float((samples == 0).mean())))
    return dict(contrasts=pairs, observed=bool((gains[0] > 0).all()),
                ordering_frequency=float((gains[1:] > 0).all(axis=1).mean()))


def analyze_coverage(merged, records, seed, *, draws=20_000, official=False):
    """Join raw ADE masks by ID and pool 3–25-cell components over eligible scenes.

    Overall eligibility requires three components, crowded requires six. The K=72
    any-hit ordering has two one-sided contrasts per fit across seeds 42 and 43
    (95% family, 98.75% each). Two-site recall is a separate sensitivity check.
    Frequencies are fractions of paired image bootstrap draws, not p-values.
    """
    if not isinstance(seed, (int, np.integer)) or seed not in (42, 43) or type(draws) is not int or draws < 1:
        raise ValueError("Expected fit seed 42 or 43 and a positive draw count")
    ids = list(merged["ids"])
    masks = {r.id: r.mask for r in records}
    if (not ids or len(masks) != len(records) or len(set(ids)) != len(ids) or set(ids) != set(masks)):
        raise ValueError("Expected identical unique image IDs in selections and mask records")
    methods = tuple(merged["methods"])
    sites = np.asarray(merged["sites"])
    if (not methods or len(set(methods)) != len(methods) or sites.ndim != 3
            or sites.shape[:2] != (len(ids), len(methods)) or sites.dtype.kind not in "iu"
            or not 1 <= sites.shape[2] <= _GRID**2):
        raise ValueError("Expected unique methods and integer sites [images, methods, K]")
    k = sites.shape[2]
    totals = np.zeros(len(ids), dtype=np.int64)
    hits = np.zeros((len(ids), len(methods), 2), dtype=np.int64)
    for i, key in enumerate(ids):
        row = sites[i]
        if row.min() < 0 or row.max() >= _GRID**2 or (np.diff(np.sort(row, axis=1), axis=1) == 0).any():
            raise ValueError("Expected distinct, in-range patch sites for each image and method")
        with Image.open(masks[key]) as mask:
            comps = connected_components(_patch_modes(mask), 3, 25)
        if len(comps) < 3:
            continue
        totals[i] = len(comps)
        for j, picks in enumerate(row):
            chosen = set(picks.tolist())
            counts = [len(c & chosen) for c in comps]
            hits[i, j] = sum(n > 0 for n in counts), sum(n >= 2 for n in counts)

    crowded = totals >= 6
    scope = dict(eligible_images=int((totals > 0).sum()), components=int(totals.sum()),
                 crowded_images=int(crowded.sum()), crowded_components=int(totals[crowded].sum()))
    historical = dict(eligible_images=1376, components=11227, crowded_images=852, crowded_components=9188)
    report = dict(images=len(ids), seed=int(seed), k=k, **scope, methods={}, ordering=None,
                  historical_scope_matches=(scope == historical if official and len(ids) == 2000 else None))
    for name, all_hits, dense_hits in zip(methods, hits.sum(0), hits[crowded].sum(0), strict=True):
        fields = {}
        for prefix, counts in (("", all_hits), ("crowded_", dense_hits)):
            total = scope[prefix + "components"]
            for level, count in zip(("", "two_site_"), counts.tolist(), strict=True):
                fields[prefix + level + "hits"] = count
                fields[prefix + level + "recall_pct"] = 100 * count / total if total else None
        report["methods"][str(name)] = fields

    names = ("lookwhere_nms", f"t2{seed}_d2", "lookwhere")
    if k == 72 and crowded.any() and set(names).issubset(methods):
        selected = hits[:, [methods.index(name) for name in names]]
        # Use one image draw for all policies and both thresholds. Preserve
        # noncrowded images in the sample frame with zero numerator/denominator.
        rows = np.column_stack((totals, selected[:, :, 0], selected[:, :, 1]))
        rows[~crowded] = 0
        pooled = _pooled(rows, draws)
        report["ordering"] = dict(draws=draws, bootstrap_seed=42,
                                  any_hit=_ordering(pooled[:, :4], names),
                                  two_site=_ordering(pooled[:, [0, 4, 5, 6]], names))
    return report
