"""Untimed post-study audit of pixel changes between two archived batch shapes."""

from hashlib import sha256

import numpy as np
import torch

from .dense_audit import digest
from .dense_budget import BUDGETS, METHODS, require_layout
from .dense_budget_batch import collect_bursts, grid_cache, predict, windows
from .dense_budget_proof import check_passes, design, hardware
from .dense_data import DenseDataset
from .dense_engine import _checksum, _fp32_matmuls
from .dense_hybrid_latency import _rgb
from .dense_mask_parity import reference
from .dense_mask_run import confirmed
from .dense_parity import _read
from .dense_physical import feature_hash
from .dense_stats import image_counts, miou


def prepare_drift(args, source, probe, roots, pins, commit):
    """Keep the original measured revision distinct from the audit revision."""
    if len(roots) != 2:
        raise ValueError("Both scoring passes are required")
    parent = args.archives / args.burst_group / f"budget-{args.seed}"
    prior, report = confirmed(parent, device_check=hardware)
    rev = prior["commit"]
    plan, expected = design(source, args.seed, "burst", rev, pins)
    if prior != expected or _read(parent / "schedule.json") != plan:
        raise ValueError("Incompatible B8 run or schedule")
    previous = reference(args.archives, source, args.seed)
    truth = check_passes(roots, args.seed, source, rev, previous)
    proof = collect_bursts(parent, plan, source["ids"], truth)
    if any(report[k] != v for k, v in proof.items()):
        raise ValueError("Changed B8 receipts")
    info = dict(prior, role="drift", commit=commit, source_commit=rev,
                inference_batch=[1, 8], burst_sha256=_checksum(parent / "complete.json"))
    return probe, plan, info, truth, [*roots, parent]


def _sites_hash(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _compare(ids, masks, expected, sites, target, reference_mask, reference_counts):
    """Only compare after both branches exactly reproduce their archived outputs."""
    a, b = masks
    if (a.shape != b.shape or a.shape != target.shape or a.dtype != np.uint8
            or b.dtype != np.uint8 or int(max(a.max(), b.max())) >= 150
            or sha256(a).hexdigest() != reference_mask
            or [_sites_hash(ids), sha256(b).hexdigest()] != list(expected)):
        raise ValueError("Mask or B8 layout drifted from its own reference")
    before, after = image_counts(np.stack(masks), np.broadcast_to(target, (2, *target.shape)), 150)
    if not np.array_equal(before, reference_counts):
        raise ValueError("B1 counts changed")
    changed = a != b
    return after, np.count_nonzero(changed), np.count_nonzero(changed & (target != 255)), int(
        not np.array_equal(sites, ids))


@torch.no_grad()
@_fp32_matmuls()
def drift_rank(request, evaluation, plan, truth, parent, root, info, rank):
    """Reuse the exact burst partition including rank, order and batch membership."""
    index = {r.id: i for i, r in enumerate(evaluation)}
    dataset = DenseDataset(evaluation, "ade")
    archived = _read(parent / f"bursts-{rank}.json")
    cache = grid_cache(request)
    keys = []
    counts = np.empty((len(METHODS), 256, 2, 150), dtype=np.int64)
    changes = np.empty((len(METHODS), 256, 3), dtype=np.int64)
    for w, (block, order) in enumerate(windows(plan)):
        local = block[rank::4]
        keys.extend(local)
        inputs, labels = [], []
        for k in local:
            i = index[k]
            rgb = _rgb(evaluation[i])
            ref, target, key = dataset[i]
            if key != k or not torch.equal(request.prepare(rgb)[0], ref):
                raise ValueError("Different input or crop")
            inputs.append(rgb)
            labels.append(target.numpy())
        for pos, m in enumerate(order):
            j = METHODS.index(m)
            checks = archived[w * 16 + pos]["checks"]
            for t in (0, 8):
                ids, masks = predict(request, cache, inputs[t:t+8], m)
                for n in range(t, t+8):
                    k = local[n]
                    i = index[k]
                    sites, mask, features = request.predict(inputs[n], k, m)
                    if (not np.array_equal(truth["sites"][i, j, :BUDGETS[m]], sites)
                            or truth["features"][i, j] != feature_hash(features)):
                        raise ValueError("B1 sites or feature fingerprint changed")
                    require_layout(ids[n-t], BUDGETS[m])
                    row, *delta = _compare(ids[n-t], (mask[0].numpy(), masks[n-t].numpy()),
                                           checks[t//8][n-t], sites, labels[n], truth["masks"][i, j],
                                           truth["counts"][i, j])
                    counts[j, w*16+n] = row
                    changes[j, w*16+n] = delta
        if rank == 0:
            print(f"Checked B1 and B8 window {w+1}/16", flush=True)
    with (root / f"drift-{rank}.npz").open("xb") as f:
        np.savez_compressed(f, rank=rank, identity=digest(info), order=digest(keys),
                            methods=METHODS, counts=counts, changes=changes)


def summarize(before, after, changes, *, area=518**2):
    """Count all pixels, then non-void pixels. Use pooled class counts for mIoU."""
    n = len(before)
    if (not n or after.shape != before.shape or before.shape != (n, 2, 150)
            or changes.shape != (n, 3)
            or any(a.dtype != np.int64 or np.any(a < 0) for a in (before, after, changes))
            or np.max(before) > area or np.max(after) > area):
        raise ValueError("Invalid count or change array")
    all_pixels, valid_pixels, sites = changes.T
    total = before.sum(axis=(1, 2))
    valid = total // 2
    if (not np.array_equal(total, after.sum(axis=(1, 2))) or np.any(total % 2)
            or np.any(valid > area) or np.any(all_pixels > area) or np.any(sites > 1)
            or np.any(valid_pixels > np.minimum(valid, all_pixels))
            or np.any(all_pixels - valid_pixels > area - valid)
            or np.any(np.abs((after[:, 0]-before[:, 0]).sum(axis=1)) > valid_pixels)
            or np.any(np.abs(after-before).sum(axis=(1, 2)) > 2*valid_pixels)):
        raise ValueError("Inconsistent drift observations")
    size = int(valid.sum())
    stats = dict(images=n, sites_changed=int(sites.sum()), masks_changed=int((all_pixels > 0).sum()),
                 pixels_changed=int(all_pixels.sum()), total_pixels=n*area,
                 valid_changed=int(valid_pixels.sum()), valid_pixels=size,
                 all_pct=100*int(all_pixels.sum())/(n*area),
                 valid_pct=100*int(valid_pixels.sum())/size if size else None,
                 p50=float(np.median(all_pixels)), p95=float(np.quantile(all_pixels, .95)),
                 maximum=int(all_pixels.max()))
    if size:
        for batch, counts in (("b1", before), ("b8", after)):
            stats[f"{batch}_miou"] = 100*miou(counts)
            stats[f"{batch}_pixel"] = 100*int(counts[:, 0].sum())/size
        for metric in ("miou", "pixel"):
            stats[f"{metric}_delta_pp"] = stats[f"b8_{metric}"] - stats[f"b1_{metric}"]
    return stats


def collect_drift(root, parent, info, plan, keys, truth):
    if info["burst_sha256"] != _checksum(parent / "complete.json"):
        raise ValueError("Burst identity changed")
    _, burst = confirmed(parent, device_check=hardware)
    index = {k: i for i, k in enumerate(keys)}
    paths = [root / f"drift-{r}.npz" for r in range(4)]
    rows, counts, changes = [], [], []
    for r, path in enumerate(paths):
        local = [k for block, _ in windows(plan) for k in block[r::4]]
        rows.extend(index[k] for k in local)
        with np.load(path, allow_pickle=False) as data:
            if (data["rank"].item() != r or data["identity"].item() != digest(info)
                    or data["order"].item() != digest(local) or tuple(data["methods"]) != METHODS
                    or data["counts"].shape != (16, 256, 2, 150) or data["changes"].shape != (16, 256, 3)):
                raise ValueError("Invalid pixel drift shard")
            counts.append(data["counts"])
            changes.append(data["changes"])
    if len(set(rows)) != 1024:
        raise ValueError("Expected 1024 distinct images")
    detail = {}
    metrics = {"audit/exact": 1, "audit/drift_verified": len(METHODS)*len(rows)}
    for j, m in enumerate(METHODS):
        a = truth["counts"][rows, j]
        b = np.concatenate([c[j] for c in counts])
        delta = np.concatenate([d[j] for d in changes])
        summary = summarize(a, b, delta)
        for name in ("sites", "masks"):
            if summary[name + "_changed"] != burst["metrics"][f"{m}/b1_b8_changed_{name}"]:
                raise ValueError("Original B1 versus B8 discrepancy was not reproduced")
        detail[m] = {"all": summary}
        for k, label in enumerate(("same_sites", "different_sites")):
            use = delta[:, 2] == k
            if use.any():
                detail[m][label] = summarize(a[use], b[use], delta[use])
        for label, value in summary.items():
            if value is not None:
                metrics[f"{m}/{label}"] = value
    return dict(metrics=metrics, drift=detail, receipts=[_checksum(p) for p in paths])
