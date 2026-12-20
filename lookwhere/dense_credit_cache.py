"""Private, rank-local decision caches bound to the exact training population."""

from pathlib import Path

import numpy as np

from .dense_audit import digest, write_json
from .dense_batches import rank_batches
from .dense_credit import BATCH, LOCAL, STEPS
from .dense_credit_labels import summarize
from .dense_engine import _checksum
from .dense_parity import _read


def rank_order(train, rank, steps):
    plan = rank_batches(len(train), BATCH, rank, 4)
    keys = [train[i].id for batch in plan for i in batch]
    if len(keys) != STEPS * LOCAL or len(set(keys)) != len(keys) or not 1 <= steps <= STEPS:
        raise ValueError("Expected an exact, unpadded shard")
    return keys[:steps * LOCAL]


def subset(data, index):
    return {name: col[index] for name, col in data.items()}


def join(blocks):
    if not blocks or any(b.keys() != blocks[0].keys() for b in blocks):
        raise ValueError("Incomplete label blocks")
    return {name: np.concatenate([b[name] for b in blocks]) for name in blocks[0]}


def save_labels(root, rank, keys, common, blocks):
    data = join(blocks)
    result = summarize(data)
    if result["attempts"] != len(keys):
        raise ValueError("Incomplete decisions")
    path = root / f"decisions-{rank}.npz"
    with path.open("xb") as stream:
        np.savez(stream, identity=digest(common), rank=rank, ids=keys, **data)


def _load(path, rank, keys, common):
    with np.load(path, allow_pickle=False) as z:
        if (str(z["identity"]) != digest(common) or int(z["rank"]) != rank
                or z["ids"].tolist() != keys):
            raise ValueError("Wrong seed, selector, rank or decision order")
        data = {k: z[k] for k in z.files if k not in ("identity", "rank", "ids")}
    if summarize(data)["attempts"] != len(keys):
        raise ValueError("Incomplete decisions")
    return data


def finalize(root, train, common):
    pins, parts = [], []
    for r in range(4):
        path = root / f"decisions-{r}.npz"
        keys = rank_order(train, r, common["steps"])
        pins.append(_checksum(path))
        parts.append(_load(path, r, keys, common))
    primary = [subset(x, np.arange(len(x["status"])) // LOCAL % 8 == 0) for x in parts]
    full = join(parts)
    decision = dict(common=common, shards=pins, full=summarize(full), primary=summarize(join(primary)))
    if common.get("study") == "pr57":
        from .dense_retention_cache import finalize as finalize_anchors

        decision["anchors"] = finalize_anchors(root, train, common)
    write_json(root / "labels.json", decision)
    return decision


def cached(root: Path, rank, keys, common):
    """Require a successful, completed label job. Never refresh rewards mid-fit."""
    checksum, name = (root.parent / "confirmed.sha256").read_text().strip().split()
    receipt = root / "complete.json"
    if Path(name).resolve() != receipt.resolve() or _checksum(receipt) != checksum:
        raise ValueError("Unconfirmed target job")
    outcome = _read(receipt)
    decision = _read(root / "labels.json")
    if (digest(decision) != outcome["labels_sha256"] or decision["common"] != common
            or outcome["config"]["role"] != "targets" or outcome["config"]["arm"] != "targets"
            or outcome["config"]["seed"] != common["seed"] or common["steps"] != STEPS
            or decision["full"]["attempts"] != STEPS * BATCH
            or decision["primary"]["attempts"] != STEPS * BATCH // 8):
        raise ValueError("Incompatible decision receipt")
    path = root / f"decisions-{rank}.npz"
    if _checksum(path) != decision["shards"][rank]:
        raise ValueError("Changed private decision cache")
    data = _load(path, rank, keys, common)
    if common.get("study") == "pr57":
        from .dense_retention_cache import load

        data.update(load(root, rank, keys, common, decision))
    return data, decision
