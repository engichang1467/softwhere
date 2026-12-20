"""Independent B1 witnesses for the live width panel and the archived controls."""

import numpy as np
import torch

from .dense_budget import BUDGETS, HISTORICAL, METHODS, grid, require_layout
from .dense_intervention import trace_d2
from .dense_physical import ANCHORS, METHODS as PRIOR
from .dense_physical_reference import check_counts, read_shards
from .dense_readout import dense_argmax
from .dense_stats import miou


def audit_prediction(request, rgb, method, ids, mask, tokens):
    """Rebuild each ranking with the CPU oracle and each mask with live geometry."""
    k = BUDGETS[method]
    require_layout(ids, k)
    if method in request.grids:
        expected = grid(k)
    else:
        _, scores = request.scores(request.prepare(rgb).to(request.device), method[:-2])
        path = trace_d2(torch.from_numpy(scores[0]), 72 if method == "skip64" else k)
        if any(p.fallback for p in path):
            raise ValueError("Unexpected selection fallback")
        expected = np.array([p.site for p in path])
        if method == "skip64":
            expected = expected[ANCHORS]
    if not np.array_equal(ids, expected):
        raise ValueError("Live ordering disagrees with independent ranking")
    live = dense_argmax(tokens, torch.from_numpy(expected[None]).to(request.device), request.probe)
    if not torch.equal(mask, live.to(torch.uint8).cpu()):
        raise ValueError("Bounded mask differs from the live full-logit check")


def validate(panel, keys, previous):
    check_counts(panel, keys, METHODS)
    sites = panel["sites"]
    if sites.shape != (len(keys), len(METHODS), 72) or sites.dtype.kind != "i":
        raise ValueError("Missing or corrupted layout panel")
    for j, (method, k) in enumerate(BUDGETS.items()):
        if (sites[:, j, k:] != -1).any():
            raise ValueError("Invalid host receipt padding")
        for row in sites[:, j, :k]:
            require_layout(row, k)
        if method.startswith("grid") and (sites[:, j, :k] != grid(k)).any():
            raise ValueError("Incorrect grid")
        if method.startswith("matched") and not np.array_equal(
                sites[:, j, :k], sites[:, METHODS.index("matched72"), :k]):
            raise ValueError("Single-map prefix changed")
    if not np.array_equal(sites[:, -1, :64], sites[:, METHODS.index("soft72")][:, ANCHORS]):
        raise ValueError("Historical shortcut changed")
    for method, ref in HISTORICAL.items():
        for key in ("sites", "masks", "features", "counts"):
            if not np.array_equal(panel[key][:, METHODS.index(method)], previous[key][:, PRIOR.index(ref)]):
                raise ValueError(f"PR51 evidence mismatch for {method} on {key}")


def score_report(root, info, keys, previous):
    panel, hashes = read_shards(root, info, keys, METHODS)
    validate(panel, keys, previous)
    metrics = {"audit/exact": 1, "audit/verified": len(keys) * len(METHODS),
               "audit/historical": len(keys) * len(HISTORICAL)}
    for j, method in enumerate(METHODS):
        counts = panel["counts"][:, j]
        metrics[f"{method}/miou_pct"] = 100 * miou(counts)
        metrics[f"{method}/pixel_accuracy_pct"] = float(200 * counts[:, 0].sum() / counts.sum())
    return panel, dict(panels=hashes, metrics=metrics)
