"""Eight fixed K72 counterfactuals and single-request references from PRs 44–45."""

from pathlib import Path

import numpy as np

from .dense_audit import digest
from .dense_conditioning import READOUTS, _clusters
from .dense_disruption import K, require_d2
from .dense_engine import _checksum
from .dense_hybrid import METHODS
from .dense_hybrid_latency import schedule, validate_schedule
from .dense_hybrid_run import confirmed, merge
from .dense_parity import _read


OWN = ("soft_native", "soft_gap8", "matched_native", "matched_gap8")
COLUMNS = [METHODS.index(m) for m in OWN]
CELLS = tuple(f"{m}_{origin}" for m in OWN for origin in ("own", "donor"))
ROLES = ("score", "single", "same", "rotate")
# Hashes of complete.json bind each source config and its scoring and shard digests.
RECEIPTS = {
    "d42": "7c81c6fa8b19a6a0eccd43320f157b3d62e272998c5927bfed80b747a17e2fea",
    "d43": "ce1fb7cf7e153bd02417a6deac0f3d0127baf0027ddc5838cc519e7d3e2c020b",
    "s42b": "d2f98db99733c5cd02f48f63036f89a2daf4fe8cfacc7638ec7c13ea94c71497",
    "s43": "8ca4137e3f2bd7df32fca5dc8a1d597ed5d9ee22fe59ac051006ca7456fe7233",
    "t42": "91558fc21be94e5062533fefcb8f8d58c38ae6e4b243c90107184f52c5f1a68e",
    "t43": "8e5a368b71ffd6d3d52167f9e8875012eaa60448964ed13f946530fa70f9ae16",
}


def session(keys, scenes, seed, preflight, rotate, *, policies=METHODS):
    """Rotate whole reversed-order pairs together, preserving within-block order."""
    plan = schedule(keys, scenes, seed, preflight=preflight, policies=policies)
    if rotate:
        blocks = plan["blocks"]
        plan["blocks"] = [dict(block, rank=(block["rank"] + 1) % 4)
                          for block in blocks[-1:] + blocks[:-1]]
        validate_schedule(plan, scenes, preflight, policies)
    return plan


def donor_indices(keys, donors):
    index = {k: i for i, k in enumerate(keys)}
    if (len(index) != len(keys) or set(index) != set(donors) or set(donors.values()) != set(index)
            or any(k == k2 for k, k2 in donors.items())):
        raise ValueError("Expected a complete directed derangement")
    return np.array([index[donors[k]] for k in keys])


def factorial(own, keys, donors):
    """Transfer a whole ordered layout. Never re-complete it on its recipient."""
    if own.shape != (len(keys), len(OWN), K):
        raise ValueError("Expected all four source layouts")
    require_d2(own)
    take = donor_indices(keys, donors)
    panel = np.stack([own, own[take]], axis=2).reshape(len(keys), len(CELLS), K)
    if not np.array_equal(panel[np.argsort(take), 1::2], own):
        raise ValueError("Donor layout distribution changed")
    return panel


def check_gaps(own, *, capped=False):
    """Audit the registered slots with a second Euclidean implementation.

    Process a bounded number of donors at once. Build the initial distance field
    by streaming over all retained sites, independent of the selector's LUT.
    """
    require_d2(own)
    # Two vacant slots per map versus eight at the end of a single map.
    for c, slots in [(0, [16, 17, 34, 35, 52, 53, 70, 71]), (2, list(range(64, 72)))]:
        native, filled = own[:, c], own[:, c + 1]
        fixed = np.delete(np.arange(K), slots)
        if not np.array_equal(native[:, fixed], filled[:, fixed]):
            raise ValueError("A protected slot changed")
        y, x = np.divmod(np.arange(37 * 37, dtype=np.int32), 37)
        # Independent coordinate distances. Recompute the envelope after each choice.
        table = (y[:, None] - y)**2 + (x[:, None] - x)**2
        for start in range(0, len(native), 64):
            ref = native[start:start + 64]
            dist = np.full((len(ref), 37**2), 37**2 * 2, dtype=np.int32)
            for j in fixed:
                np.minimum(dist, table[ref[:, j]], out=dist)
            np.put_along_axis(dist, ref.astype(np.int64), -1, axis=1)
            if capped:
                edge = np.minimum.reduce([y, x, 36-y, 36-x]) == 0
                allowance = edge[ref[:, slots]].sum(1)
            for j in slots:
                if capped:
                    dist[np.ix_(allowance == 0, edge)] = -1
                picked = dist.argmax(axis=1)
                if capped:
                    allowance -= edge[picked]
                if not np.array_equal(picked, filled[start:start + 64, j]):
                    raise ValueError("Unexpected completion order or tie")
                np.minimum(dist, table[picked], out=dist)


def _pinned(base, tag, seed, role, plan):
    root = Path(base) / ("pr45-k72-" + tag) / f"hybrid-{seed}"
    if _checksum(root / "complete.json") != RECEIPTS[tag]:
        raise ValueError("Unregistered PR 45 source")
    cfg, report = confirmed(root)
    if (cfg["role"] != role or cfg["seed"] != seed or cfg["preflight"] or cfg["eval_count"] != 2019
            or cfg["plan_sha256"] != digest(plan) or _read(root / "schedule.json") != plan
            or tuple(cfg["methods"]) != METHODS):
        raise ValueError("Changed PR 45 source or order")
    return root, cfg, report


def _singles(root, report, keys):
    if (report["metrics"]["audit/endpoints_exact"] != 1 or report["recipients"] != len(keys)
            or report["timed"] != 1024):
        raise ValueError("Missing independent single-image endpoint check")
    arrays = []
    for rank, sha in zip(range(4), report["sha256"], strict=True):
        path = root / f"shape-{rank}.npz"
        if _checksum(path) != sha:
            raise ValueError("Single-image reference changed")
        with np.load(path, allow_pickle=False) as z:
            arrays.append((z["ids"], z["sites1"], z["stamp1"], z["counts"]))
    ids, *rows = [np.concatenate(parts) for parts in zip(*arrays, strict=True)]
    index = {k: i for i, k in enumerate(ids)}
    if len(index) != len(ids) or set(index) != set(keys):
        raise ValueError("Unmatched single-image reference")
    order = [index[k] for k in keys]
    return dict(zip(("sites", "masks", "counts"), (r[order] for r in rows), strict=True))


def reference(base, source, seed, role):
    """Load the full original map even for preflights. Truncate recipients last."""
    keys = source["ids"]
    plan = session(keys, source["scenes"], seed, False, False)
    units, clusters = _clusters(keys, source["donors"], source["scenes"])
    if (clusters["units"], clusters["scenes"], clusters["pairs"], clusters["triples"]) != (1000, 2010, 1008, 1):
        raise ValueError("Unexpected scene/donor topology")
    score = "s42b" if seed == 42 else "s43"
    diag, latency = f"d{seed}", f"t{seed}"
    root, cfg, report = _pinned(base, score, seed, "scoring", plan)
    droot, dcfg, single = _pinned(base, diag, seed, "shapes", plan)
    if (dcfg["source_receipt"] != RECEIPTS[score] or dcfg["timing_receipt"] != RECEIPTS[latency]
            or source["provenance"] != cfg["sources"]):
        raise ValueError("Different parents for shape comparison")
    if role == "score":
        panels, masks, pins = merge(root, cfg, source)
        if pins != report["panels"]:
            raise ValueError("Scored inputs changed")
        ref = dict(sites=panels["shared"]["sites"], counts=panels["shared"]["counts"],
                   dense=panels["dense"]["counts"], masks=masks)
    else:
        ref = _singles(droot, single, keys)
    own = ref["sites"][:, COLUMNS].astype(np.int64)
    check_gaps(own)
    ref["panel"] = factorial(own, keys, source["donors"])
    if role == "score" and not np.array_equal(ref["panel"][:, [1, 5]], source["donor_sites"]):
        raise ValueError("Native transfer differs from PR 44")
    ref.update(units=units, clusters=clusters, receipts={i: RECEIPTS[i] for i in (score, diag, latency)})
    return ref


def verify_cells(panels, masks, source, ref, role):
    """Check each overlapping cell, including receipt alignment and void pixels."""
    n = len(masks)
    if n not in (259, 2019) or not np.array_equal(masks[:, ::2], ref["masks"][:n, COLUMNS]):
        raise ValueError("Changed own-image mask or population")
    pixel_counts = ref["counts"][:n, 0].sum((1, 2))
    for j, name in enumerate(READOUTS):
        a = panels[name]
        if (a["ids"].tolist() != source["ids"][:n]
                or not np.array_equal(a["sites"], ref["panel"][:n])
                or not (a["counts"].sum((2, 3)) == pixel_counts[:, None]).all()):
            raise ValueError("Wrong ordered layouts, recipient IDs or valid pixels")
        if (j == 0 or role == "score") and not np.array_equal(
                a["counts"][:, ::2], ref["dense" if j else "counts"][:n, COLUMNS]):
            raise ValueError("Own counts differ from PR 45")
        if role == "score" and not np.array_equal(a["counts"][:, [1, 5]], source["donor_counts"][:n, j]):
            raise ValueError("Native donor counts differ from PR 44")
