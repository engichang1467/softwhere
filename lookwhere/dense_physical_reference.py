"""Full B1 inference receipts. No stored geometry is passed to the request."""

from hashlib import sha256

import numpy as np
import torch

from . import dense_ranked
from .dense_audit import digest
from .dense_data import DenseDataset
from .dense_engine import _checksum, _fp32_matmuls
from .dense_gap_inputs import COMMIT
from .dense_gap_run import B1
from .dense_hybrid_latency import _rgb
from .dense_hybrid_run import confirmed, read_panel
from .dense_physical import ARCHIVE, BUDGETS, METHODS, audit_layouts, encode_sites, feature_hash
from .dense_stats import image_counts, miou


def archived_controls(archives, source, seed):
    """Verify the accepted original single-image run, including the seed 43 retry."""
    tag, receipt = B1[seed]
    root = archives / f"pr49-k72-{tag}" / f"ranked-{seed}"
    if _checksum(root / "complete.json") != receipt:
        raise ValueError("Unrecognized historical batch-one source")
    cfg, report = confirmed(root)
    ids = source["ids"]
    if (cfg["commit"] != COMMIT or cfg["mode"] != "ranked" or cfg["role"] != "single"
            or cfg["preflight"] or cfg["seed"] != seed or cfg["eval_count"] != 2019
            or cfg["inference_batch"] != 1 or cfg["calibration_order"] != digest(ids)
            or cfg["sources"] != source["provenance"] or cfg["checkpoints"] != source["config"]["checkpoints"]
            or tuple(cfg["methods"]) != dense_ranked.METHODS):
        raise ValueError("Batch-one population mismatch")
    panels, masks, pins = read_panel(root, cfg, ids, dense_ranked.METHODS)
    if pins != report["panels"]:
        raise ValueError("Batch-one outputs changed")
    return dict(sites=panels["shared"]["sites"], masks=masks, counts=panels["shared"]["counts"])


@torch.no_grad()
@_fp32_matmuls()
def score_rank(request, evaluation, info, keys, rank, root, *, budgets=BUDGETS, check=None):
    """Disjoint real rows on four ranks. Run the two equivalent paths independently."""
    index = {r.id: i for i, r in enumerate(evaluation)}
    data = DenseDataset(evaluation, "ade")
    local = keys[rank::4]
    sites, masks, features, counts = [], [], [], []
    for j, key in enumerate(local):
        i = index[key]
        rgb = _rgb(evaluation[i])
        picks, preds, stamps = [], [], []
        for method in budgets:
            ids, mask, tokens = request.predict(rgb, key, method)
            if check is not None:
                check(request, rgb, method, ids, mask, tokens)
            picks.append(ids)
            preds.append(mask)
            stamps.append(feature_hash(tokens))
        ref, target, _ = data[i]
        if not torch.equal(request.prepare(rgb)[0], ref):
            raise ValueError("Calibration preprocessing changed")
        sites.append(picks)
        masks.append([sha256(y.numpy()).hexdigest() for y in preds])
        counts.append(image_counts(torch.cat(preds), target.expand(len(preds), -1, -1), classes=150))
        features.append(stamps)
        if j % 100 == 0 or j + 1 == len(local):
            print(f"Reference rank {rank} row {j+1}/{len(local)} complete", flush=True)
    with (root / f"panel-{rank}.npz").open("xb") as f:
        np.savez(f, rank=rank, identity=digest(info), ids=local, methods=tuple(budgets),
                 sites=encode_sites(sites, budgets=budgets), masks=masks, counts=counts, features=features)


def check_counts(panel, keys, methods):
    counts = panel["counts"]
    if (counts.shape != (len(keys), len(methods), 2, 150) or counts.dtype.kind != "i"
            or counts.min() < 0 or counts.max() > 518**2 or (counts[:, :, 0] > counts[:, :, 1]).any()
            or np.ptp(counts.sum(axis=(2, 3)), axis=1).any()):
        raise ValueError("Inconsistent full mask counts")
    for key in ("features", "masks"):
        stamps = panel[key]
        if (stamps.shape != counts.shape[:2] or stamps.dtype != np.dtype("U64")
                or (np.char.str_len(stamps) != 64).any()):
            raise ValueError("Invalid fingerprint")


def validate(panel, keys, seed, previous):
    audit_layouts(panel["sites"], keys, seed)
    check_counts(panel, keys, METHODS)
    for key in ("sites", "features", "masks", "counts"):
        if not np.array_equal(panel[key][:, 1], panel[key][:, 2]):
            raise ValueError(f"K64 paths diverged on {key}")
    for method, old in ARCHIVE.items():
        for key in ("sites", "masks", "counts"):
            if not np.array_equal(panel[key][:, METHODS.index(method)],
                                  previous[key][:, dense_ranked.METHODS.index(old)]):
                raise ValueError(f"Archived B1 {method} mismatch on {key}")


def read_shards(root, info, keys, methods):
    result = {}
    pins = []
    for rank in range(4):
        path = root / f"panel-{rank}.npz"
        pins.append(_checksum(path))
        with np.load(path, allow_pickle=False) as z:
            if (int(z["rank"]) != rank or str(z["identity"]) != digest(info)
                    or tuple(z["methods"]) != methods or z["ids"].tolist() != keys[rank::4]):
                raise ValueError("Changed shard identity or order")
            for field in ("sites", "features", "masks", "counts"):
                x = z[field]
                if rank == 0:
                    result[field] = np.empty((len(keys), *x.shape[1:]), dtype=x.dtype)
                dest = result[field][rank::4]
                if x.shape != dest.shape or x.dtype != dest.dtype:
                    raise ValueError("Malformed reference shard")
                dest[:] = x
    return result, pins


def merge(root, info, keys, previous):
    result, pins = read_shards(root, info, keys, METHODS)
    validate(result, keys, info["seed"], previous)
    metrics = {f"{m}/full_miou_pct": 100 * miou(result["counts"][:, i])
               for i, m in enumerate(METHODS)}
    metrics.update({"audit/physical_predictions": len(keys) * len(METHODS),
                    "audit/identical_anchors": len(keys), "audit/exact": 1})
    return result, dict(panels=pins, metrics=metrics)
