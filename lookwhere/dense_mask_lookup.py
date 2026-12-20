"""Secondary real-image comparison, using a disjoint timing sample and the same bounded mask."""

import numpy as np

from .dense_audit import digest
from .dense_gap_report import require
from .dense_mask_latency import ARMS, schedule
from .dense_physical import METHODS


ROLES = ("LP", "LA", "LB", "L0", "L1", "L2", "L3")
SOURCE = "fddb658d3cb030b922a6351a72f223713dce8f2056bf0fbca7c0a4ec54d431d7"


def lookup_schedule(keys, scenes, seed, role):
    """Use an original complete Williams square per block, with new scene representatives."""
    require(role in ROLES and seed in (42, 43), "Unknown follow-up")
    original = schedule(keys, scenes, seed, "A")
    used = set(original["warm"])
    for block in original["blocks"]:
        used.update(block["keys"])
    excluded = {scenes[k] for k in used}
    reps = {}
    for key in sorted(keys, key=lambda k: (digest(["pr45-latency-v1", "representative", k]), k)):
        if scenes[key] not in excluded:
            reps.setdefault(scenes[key], key)
    require(len(excluded) == 1052 and len(reps) == 958, "Unexpected timing population")
    keys = [reps[s] for s in sorted(reps, key=lambda x: (digest(["pr52-lookup-v1", x]), x))]
    blocks = []
    for i, old in enumerate(original["blocks"][:16]):
        orders = old["orders"][:16]
        require(all(set(col) == set(ARMS) for col in zip(*orders, strict=True)), "Unbalanced square")
        blocks.append(dict(rank=i % 4, keys=keys[16*i:16*(i+1)], orders=orders, panels=["lookup"]))
    if role == "LB":
        blocks = [dict(b, rank=(b["rank"] + 1) % 4) for b in blocks[-1:] + blocks[:-1]]
    return dict(seed=seed, warm=original["warm"][:8], blocks=blocks)


def lookup_profiles(seed, role):
    """Pair the two projections on identical ranks for each of the eight policies."""
    require(role in ROLES and seed in (42, 43), "Unknown follow-up")
    if not role[1].isdigit():
        return []
    half, arm = divmod(int(role[1]), 2)
    return [("mask", "both")[(arm+rank+seed) % 2] + "__" + METHODS[4*half+(rank+seed-42) % 4]
            for rank in range(4)]


def lookup_summary(ns, first):
    require(ns.shape == (1, 16, 16, 16) and first.shape == ns.shape[:-1]
            and ns.dtype.kind == "i" and first.dtype.kind in "iu" and ns.min() > 0
            and np.all(np.sort(first, axis=2) == np.arange(16)), "Incomplete lookup panel")
    draws = np.random.default_rng(42).integers(16, size=(20000, 16))
    result = {}
    for i, method in enumerate(METHODS):
        a, b = ns[0, :, :, i], ns[0, :, :, i+8]
        med = np.median(a), np.median(b)
        delta = (np.median(a, axis=1) - np.median(b, axis=1)) / 1e6
        wins = int((delta > 0).sum())
        lo, hi = np.quantile(np.median(delta[draws], axis=1), [.025, .975])
        keep = (first[0] != i) & (first[0] != i+8)
        x, y = [z[keep].reshape(16, 14) for z in (a, b)]
        values = dict(dense_p50_ms=med[0]/1e6, lookup_p50_ms=med[1]/1e6,
                      dense_p95_ms=np.quantile(a, .95)/1e6, lookup_p95_ms=np.quantile(b, .95)/1e6,
                      saving_pct=100*(1-med[1]/med[0]), wins=wins, met=int(wins >= 13 and 20*med[1] <= 19*med[0]),
                      block_delta_ms=np.median(delta), lower_ms=lo, upper_ms=hi,
                      sensitivity_pct=100*(1-np.median(y)/np.median(x)),
                      sensitivity_wins=int((np.median(x, axis=1) > np.median(y, axis=1)).sum()))
        result.update({f"{method}/{k}": v.item() if isinstance(v, np.generic) else v for k,v in values.items()})
    return dict(metrics=result)
