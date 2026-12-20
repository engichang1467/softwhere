"""Ordered serial B1 timing and replayable paired latency comparisons."""

import numpy as np

from .dense_audit import digest
from .dense_budget import BUDGETS, METHODS, WIDTHS
from .dense_engine import _checksum
from .dense_mask_latency import clock_checks, record_panel, verify_intervals
from .dense_mask_parity import expected
from .dense_mask_stats import paired
from .dense_ownership import session
from .dense_parity import _read
from .dense_physical_stats import DRAWS


SOFT = tuple(f"soft{k}" for k in WIDTHS)
CONTROLS = tuple(m for m in METHODS if m not in (*SOFT, "skip64"))
PAIRS = (tuple((a, b) for a in (*SOFT, "skip64") for b in CONTROLS)
         + tuple((f"{family}{k}", f"{family}72")
                 for family in ("soft", "matched", "grid") for k in WIDTHS[:-1])
         + (("soft64", "skip64"), ("skip64", "soft72")))


def schedule(keys, scenes, seed, role):
    return session(keys, scenes, seed, role == "smoke", role == "B", policies=METHODS)


def targets(seed, role):
    """Capture four different paths in each launch, rotating the chip per seed."""
    if role not in ("P0", "P1", "P2", "P3") or seed not in (42, 43):
        raise ValueError("Unknown trace launch")
    return [METHODS[int(role[1]) + 4*((r+seed-42) % 4)] for r in range(4)]


def measure(request, dataset, lookup, block, number, root):
    record_panel(request, dataset, lookup, block, root / f"block-{number}.npz", METHODS, METHODS)
    print(f"Block {number + 1} complete on rank {block['rank']}", flush=True)


def collect(root, plan, keys, truth):
    lookup = {key: i for i, key in enumerate(keys)}

    def signature(ids):
        return digest([(k, expected(truth, lookup[k], features=False, budgets=BUDGETS)) for k in ids])

    last, checks = 0, []
    for rank in range(4):
        path = root / f"warm-{rank}.json"
        row = _read(path)
        if row["rank"] != rank or row["observed"] != signature(plan["warm"]):
            raise ValueError("Warmup parity failed")
        last = clock_checks(row["intervals"], (len(plan["warm"])*len(METHODS),), last)
        checks.append(_checksum(path))
    values, first = [], []
    for j, block in enumerate(plan["blocks"]):
        path = root / f"block-{j}.npz"
        with np.load(path, allow_pickle=False) as z:
            ns, leading, last = verify_intervals(z, block, signature(block["keys"]), last, METHODS, METHODS)
        values.append(ns)
        first.append(leading)
        checks.append(_checksum(path))
    return np.stack(values), np.stack(first), checks


def timing(root, plan, keys, truth):
    ns, first, hashes = collect(root, plan, keys, truth)
    metrics = {"audit/exact": 1, "audit/timed": int(ns.size)}
    summary, comparisons = {}, {}
    if ns.shape != (32, 32, 16) or not np.all(np.sort(first, axis=1) == np.repeat(np.arange(16), 2)):
        raise ValueError("Missing timing calls or unbalanced first positions")
    draws = np.random.default_rng(42).integers(32, size=(DRAWS, 32))
    for j, method in enumerate(METHODS):
        p50, p90, p95 = (np.percentile(ns[..., j], [50, 90, 95]) / 1e6).tolist()
        summary[method] = dict(p50_ms=p50, p90_ms=p90, p95_ms=p95)
        metrics[f"{method}/p50_ms"] = p50
        metrics[f"{method}/p95_ms"] = p95
    for a, b in PAIRS:
        i, j = METHODS.index(a), METHODS.index(b)
        result, _ = paired(ns[..., i], ns[..., j], first, i, j, draws)
        comparisons[f"{a}_vs_{b}"] = result
    return dict(blocks=hashes, metrics=metrics, summary=summary, comparisons=comparisons)
