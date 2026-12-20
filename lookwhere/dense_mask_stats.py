"""Paired block summaries for three comparisons. No cross-session pooling."""

import numpy as np

from .dense_gap_latency import comparison
from .dense_mask_request import CHANGES
from .dense_physical import METHODS
from .dense_physical_stats import CONTROLS, DRAWS


def bounds(x):
    return np.quantile(x, [.025, .975]).tolist()


def paired(a, b, first, ia, ib, draws):
    result = comparison(a, b, draws)
    diff = (np.median(a, axis=1) - np.median(b, axis=1)) / 1e6
    bootstrap = np.median(diff[draws], axis=1)
    result["difference_ci_ms"] = bounds(bootstrap)
    # When either member was the first request, exclude the pair together.
    keep = (first != ia) & (first != ib)
    if not np.all(keep.sum(axis=1) == 28):
        raise ValueError("Unpaired carryover sensitivity")
    q, r = a[keep].reshape(32, 28), b[keep].reshape(32, 28)
    qm, rm = np.median(q, axis=1), np.median(r, axis=1)
    result["sensitivity"] = dict(
        n=int(q.size), pooled_ratio=float(np.median(q) / np.median(r)), wins=int((qm < rm).sum()),
        median_block_ratio=float(np.median(qm / rm)),
        block_ci=bounds(np.median((qm / rm)[draws], axis=1)),
        delta_ms=float(np.median(qm - rm) / 1e6),
        difference_ci_ms=bounds(np.median((qm - rm)[draws], axis=1) / 1e6))
    return result, bootstrap


def timing(ns, first):
    if (ns.shape != (3, 32, 32, 16) or first.shape != ns.shape[:-1]
            or first.dtype.kind not in "iu" or ns.dtype.kind != "i"
            or not np.all(np.sort(first, axis=2) == np.repeat(np.arange(16), 2))):
        raise ValueError("Invalid timing panels or first slots")
    draws = np.random.default_rng(42).integers(32, size=(DRAWS, 32))
    summary, primary, fair, effects, samples, metrics = {}, {}, {}, {}, {}, {}
    for p, panel in enumerate(CHANGES):
        s, f = ns[p], first[p]
        summary[panel], primary[panel], fair[panel] = {}, {}, {}
        effects[panel], samples[panel] = [], []
        for i, m in enumerate(METHODS):
            for j, label in ((i, "base"), (8 + i, panel)):
                v = s[..., j]
                name = f"{label}__{m}"
                summary[panel][name] = dict(
                    zip(("p50_ms", "p90_ms", "p95_ms"), (np.percentile(v, [50, 90, 95]) / 1e6).tolist()))
                metrics[f"{panel}/{name}_p50_ms"] = summary[panel][name]["p50_ms"]
            row, boot = paired(s[..., i+8], s[..., i], f, i+8, i, draws)
            primary[panel][m] = row
            effects[panel].append(row["paired_block_delta_median_ms"])
            samples[panel].append(boot)
            for key in ("pooled_median_ratio", "wins", "paired_block_delta_median_ms"):
                metrics[f"{panel}/{m}_{key}"] = row[key]
            if m.startswith("soft_"):
                for control in CONTROLS:
                    j = 8 + METHODS.index(control)
                    row, _ = paired(s[..., i+8], s[..., j], f, i+8, j, draws)
                    fair[panel][f"{m}_vs_{control}"] = row
    # Positive = extra savings. Use the SAME draws for each panel of a block.
    def interaction(data, i):
        return data["mask"][i] + data["project"][i] - data["both"][i]

    extra = {m: dict(extra_savings_ms=interaction(effects, i),
                     ci_ms=bounds(interaction(samples, i))) for i, m in enumerate(METHODS)}
    return dict(metrics=metrics, primary=primary, fair=fair, summary=summary, interactions=extra)
