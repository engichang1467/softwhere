"""Private PR57 anchor shards, separate from the frozen credit decisions."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re

import numpy as np

from .dense_audit import digest
from .dense_credit import BATCH, LOCAL, STEPS
from .dense_credit_cache import join, rank_order, subset
from .dense_disruption import K


_RANKS = BATCH // LOCAL
_FIELDS = {
    "anchor_sites": (np.int64, (K,)),
    "anchor_logp": (np.float32, (K,)),
    "anchor_mass": (np.float32, (K,)),
    "shuffled_mass": (np.float32, (K,)),
    "anchor_count": (np.int64, ()),
}
_MEMBERS = set(_FIELDS) | {"identity", "rank", "seed", "ids"}


def _scope(rank, keys, common):
    steps, seed = common["steps"], common["seed"]
    if (type(rank) is not int or not 0 <= rank < _RANKS
            or type(seed) is not int or seed not in (42, 43)
            or type(steps) is not int or not 1 <= steps <= STEPS
            or common.get("study", "pr57") != "pr57"
            or common.get("world_size", _RANKS) != _RANKS or common.get("batch", BATCH) != BATCH
            or len(keys) != steps * LOCAL or not all(isinstance(k, str) and k for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("Invalid retention study, rank or key cohort")


def _layout(data, n):
    if not isinstance(data, dict) or data.keys() != _FIELDS.keys():
        raise ValueError("Expected only the five retention arrays")
    for name, (dtype, shape) in _FIELDS.items():
        a = data[name]
        if not isinstance(a, np.ndarray) or a.shape != (n, *shape) or a.dtype != dtype:
            raise ValueError(f"Invalid retention field {name}")


def save(root: Path, rank: int, keys, common: dict, blocks) -> None:
    """Validate each local batch before concatenation can hide shape or dtype drift."""
    from .dense_retention_anchors import validate_anchors

    _scope(rank, keys, common)
    if len(blocks) != common["steps"]:
        raise ValueError("Incomplete retention batches")
    for block in blocks:
        _layout(block, LOCAL)
    data = join(blocks)
    validate_anchors(data, keys, common["seed"])
    path = root / f"anchors-{rank}.npz"
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
        np.savez(stream, identity=digest(common), rank=rank, seed=common["seed"], ids=keys, **data)


def _read(root, rank, keys, common, expected=None):
    """Hash and decode the same bytes. Only finalize may establish a new pin."""
    from .dense_retention_anchors import validate_anchors

    path = root / f"anchors-{rank}.npz"
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked retention shard")
    raw = path.read_bytes()
    pin = sha256(raw).hexdigest()
    if expected is not None and pin != expected:
        raise ValueError("Changed retention shard checksum")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if len(z.files) != len(_MEMBERS) or set(z.files) != _MEMBERS:
            raise ValueError("Unexpected retention shard fields")
        if (z["identity"].tolist() != digest(common) or z["ids"].tolist() != list(keys)
                or z["rank"].dtype != np.int64 or z["rank"].tolist() != rank
                or z["seed"].dtype != np.int64 or z["seed"].tolist() != common["seed"]):
            raise ValueError("Wrong retention identity, key order, rank or seed")
        data = {name: z[name] for name in _FIELDS}
    _layout(data, len(keys))
    validate_anchors(data, keys, common["seed"])
    return data, pin


def finalize(root: Path, train, common: dict) -> dict:
    """Reconstruct [step, rank, local image] before summarizing global batches."""
    from .dense_retention_anchors import summarize_anchors

    steps = common["steps"]
    order = [row.id for row in train]
    if len(set(order)) != len(order) or ("train_order" in common and digest(order) != common["train_order"]):
        raise ValueError("Changed retention training order")
    parts, pins = [], []
    for rank in range(_RANKS):
        keys = rank_order(train, rank, steps)
        _scope(rank, keys, common)
        data, pin = _read(root, rank, keys, common)
        parts.append(data)
        pins.append(pin)
    indices = np.arange(steps * BATCH).reshape(_RANKS, steps, LOCAL).transpose(1, 0, 2).ravel()
    full = subset(join(parts), indices)
    counts = full["anchor_count"].reshape(steps, BATCH).sum(axis=1).tolist()
    return dict(shards=pins, summary=summarize_anchors(full), counts=counts)


def load(root: Path, rank: int, keys, common: dict, decision: dict | None) -> dict:
    """Load one authenticated rank. Smoke peers use rank zero's finalized labels."""
    _scope(rank, keys, common)
    if decision is None:
        path = root / "labels.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or linked retention labels")
        decision = json.loads(path.read_bytes())
    if not isinstance(decision, dict) or digest(decision.get("common")) != digest(common):
        raise ValueError("Wrong retention decision identity")
    receipt = decision.get("anchors")
    if not isinstance(receipt, dict) or set(receipt) != {"shards", "summary", "counts"}:
        raise ValueError("Missing retention receipt")
    pins, counts, summary = receipt["shards"], receipt["counts"], receipt["summary"]
    if (not isinstance(pins, list) or len(pins) != _RANKS
            or not all(isinstance(p, str) and re.fullmatch("[0-9a-f]{64}", p) for p in pins)
            or len(set(pins)) != _RANKS
            or not isinstance(counts, list) or len(counts) != common["steps"]
            or not all(type(n) is int and 0 <= n <= BATCH * K for n in counts)
            or not isinstance(summary, dict) or summary.get("images") != common["steps"] * BATCH
            or summary.get("components") != sum(counts)):
        raise ValueError("Invalid retention shard pins or batch counts")
    data, _ = _read(root, rank, keys, common, pins[rank])
    local = data["anchor_count"].reshape(common["steps"], LOCAL).sum(axis=1)
    if np.any(local > counts):
        raise ValueError("Retention shard exceeds global batch counts")
    return data
