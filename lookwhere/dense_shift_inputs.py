"""Pinned calibration sources and geometry-only preparation for PR 44."""

import hashlib
import json

import numpy as np

from .dense_audit import digest
from .dense_batches import rank_batches
from .dense_conditioning import MANIFEST_SHA256, _combine, _inventory, _read_arm
from .dense_disruption import K, audit_moves, mild_moves, paired_moves, require_d2
from .dense_parity import _read
from .dense_pilot import _membership
from .dense_protocol import ADE_GROUPS_SHA256
from .dense_sensitivity import _match
from .dense_verify import _distinct_runs


def archived(root_pair, manifest, groups, seed, *, include_donors=False):
    """Authenticate both frozen probes, all score columns and the exact split."""
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256 or digest(groups) != ADE_GROUPS_SHA256:
        raise ValueError("Unexpected input release or split")
    pin = json.loads(payload)["seeds"][str(seed)]
    _distinct_runs(*root_pair)
    configs = [_read(root / "run.json") for root in root_pair]
    provenance = pin["provenance"]
    _match(*configs, provenance["dense"]["commit"], _membership(groups))
    if configs[0]["seed"] != seed:
        raise ValueError("Wrong seed in readout archive")
    merged = [_read_arm(root, provenance[key], cfg, pin["coverage_sha256"])[0]
              for key, root, cfg in zip(("shared", "dense"), root_pair, configs, strict=True)]
    ids, methods, counts, sites, _ = _combine(*merged, pin)
    expected, donors, scenes = _inventory(groups, seed, pin)
    if ids.tolist() != expected:
        raise ValueError("Unrecognized order of calibration scenes")
    idx = [methods.index(pin["candidate"]), methods.index("lookwhere_nms")]
    result = dict(config=configs[0], provenance=provenance, ids=expected, scenes=scenes,
                sites=sites[:, idx], counts=np.stack([d[:, idx] for d in counts], axis=1),
                grid=sites[:, methods.index("grid")],
                grid_counts=np.stack([d[:, methods.index("grid")] for d in counts], axis=1),
                random=sites[:, methods.index("random_d2")],
                random_counts=np.stack([d[:, methods.index("random_d2")] for d in counts], axis=1))
    if include_donors:
        other = [methods.index(methods[i] + "_reassigned") for i in idx]
        result.update(donors=donors, donor_sha256=pin["donor_sha256"], donor_sites=sites[:, other],
                      donor_counts=np.stack([d[:, other] for d in counts], axis=1))
    return result


def check_sources(previous, current):
    # The replay revision may change. The data, seed, upstream weights, order,
    # calibration group audit and selector inputs must still be identical.
    if digest(dict(previous, commit=current["commit"])) != digest(current):
        raise ValueError("Changed reference inputs, checkpoint hashes or execution settings")


def recipient_plan(source, seed, n, rank, world):
    """Prepare rank-local intervention sites before transfer, including padding."""
    cache = {}
    indexes = {i if i >= 0 else 0 for batch in rank_batches(n, 32, rank, world) for i in batch}
    for i in sorted(indexes):
        key, own = source["ids"][i], source["sites"][i]
        near = paired_moves(own, key, seed, 4)
        far = paired_moves(own, key, seed, 8)
        mild = mild_moves(own, near, key, seed)
        audit_moves(own, far, 8)
        cache[key] = np.concatenate([own[:, None], near, far, mild], axis=1)
    return cache


def check_native(source, ids, sites, counts):
    """Check both unmodified controls in each readout against archived arrays."""
    n = len(ids)
    if source["ids"][:n] != list(ids) or n not in (259, 2019):
        raise ValueError("Expected a complete pilot tail or full calibration")
    if not np.array_equal(sites, source["sites"][:n]):
        raise ValueError("Native layouts differ from the reference")
    if not np.array_equal(counts, source["counts"][:n]):
        raise ValueError("Native class counts differ from the reference")


def fit_counts(parts, ids):
    """One inclusion per site and real fit image, no mask or accuracy information."""
    lookup, result = {}, np.zeros((2, 37**2), dtype=np.int64)
    for part in parts:
        names, picks = part["ids"].tolist(), part["sites"]
        if picks.shape != (len(names), 2, K):
            raise ValueError("Bad fit shard")
        for i, key in enumerate(names):
            if key in lookup:
                raise ValueError("Repeated fit recipient")
            lookup[key] = picks[i]
    if len(ids) != len(lookup) or set(ids) != set(lookup):
        raise ValueError("Incomplete or contaminated fit split")
    ordered = np.stack([lookup[k] for k in ids])
    require_d2(ordered)
    for j in range(2):
        result[j] = np.bincount(ordered[:, j].ravel().astype(np.int64), minlength=37**2)
    return result
