"""Selection-only replay. Adapt the affine probe, never the feature extractors."""

import hashlib
from itertools import batched
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dense_data import IGNORE_INDEX
from .dense_readout import dense_argmax, dense_probe_loss
from .dense_stats import image_counts
from .device_utils import all_reduce_sum, amp_autocast, load_state_dict_cpu, save_checkpoint_cpu


def create_probe(seed, device, *, channels=768, classes=150):
    # Isolate initialization from construction and loading of the frozen modules.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        probe = nn.Linear(channels, classes, device="cpu", dtype=torch.float32).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01, foreach=False, fused=False)
    return probe, optimizer


def save_progress(path, identity, probe, optimizer, cursor):
    # Optimizer and sample cursor must always refer to the same committed update.
    temp = path.with_suffix(".partial")
    save_checkpoint_cpu(dict(identity=identity, cursor=cursor, probe=probe.state_dict(),
                             optimizer=optimizer.state_dict()), temp)
    temp.replace(path)


def restore_progress(path, identity, probe, optimizer, steps):
    state = load_state_dict_cpu(path)
    cursor = state["cursor"]
    if (state["identity"] != identity or type(cursor) is not int or not 0 <= cursor <= steps):
        raise ValueError("Incompatible replay manifest, seed, weights or sample cursor")
    for group in (state["probe"], *state["optimizer"]["state"].values()):
        for name, value in group.items():
            if (name != "step" and value.dtype != torch.float32) or not torch.isfinite(value).all():
                raise ValueError("Invalid precision or nonfinite probe checkpoint")
    probe.load_state_dict(state["probe"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    return cursor


def _verify_sites(picks, batch, k):
    """One bounded readback, including TPU IDs. Check before sparse indexing."""
    if not picks or any(x.shape != (batch, k) or x.dtype != torch.long for x in picks.values()):
        raise ValueError("Invalid selector output shape or dtype")
    packed = torch.stack(list(picks.values())).cpu()
    ordered = packed.sort().values
    if ((ordered < 0).any() or (ordered >= 37**2).any()
            or (ordered[..., 1:] == ordered[..., :-1]).any()):
        raise ValueError("Missing, repeated or invalid site ID")
    return packed


@contextmanager
def _fp32_matmuls():
    # Disabling autocast alone does not override a caller's medium matmul
    # precision. Protect both the affine projection and its weight gradient.
    previous = torch.get_float32_matmul_precision()
    try:
        if previous != "highest":
            torch.set_float32_matmul_precision("highest")
        yield
    finally:
        if previous != "highest":
            torch.set_float32_matmul_precision(previous)


def _inputs(batch, device, probe):
    images, target, ids, donors, real = batch
    if (not 0 < probe.out_features <= IGNORE_INDEX
            or any(p.dtype != torch.float32 for p in probe.parameters())):
        raise ValueError("Expected an FP32 probe with class IDs below the void index")
    if (real.device.type != "cpu" or real.dtype != torch.bool or real.shape != (len(images),)
            or target.device.type != "cpu" or target.ndim != 3 or len(target) != len(images)
            or not target.numel() or target.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64)):
        raise ValueError("Expected CPU integer [B,H,W] labels and boolean [B] real mask")
    # Validate before narrowing. An invalid label such as 256 must never wrap to 0.
    valid = target != IGNORE_INDEX
    if (valid & ((target < 0) | (target >= probe.out_features))).any():
        raise ValueError("Invalid class ID at a non-void pixel")
    if not real.all() and valid[~real].any():
        raise ValueError("Padded rows must be entirely void")
    if (len(ids) != len(images) or donors.shape != images.shape
            or images.dtype != torch.float32 or donors.dtype != torch.float32):
        raise ValueError("Expected aligned FP32 images, donors and IDs")
    for source in (images, donors):
        if source.device.type == "cpu" and not all(math.isfinite(v) for v in torch.aminmax(source)):
            raise FloatingPointError("Nonfinite input image or donor")
    return images.contiguous().to(device), target, ids, donors, real, valid


def _select(policies, batch, k, device, probe, common=False):
    images, target, ids, donors, real, valid = _inputs(batch, device, probe)
    donors = donors.contiguous().to(device)
    with torch.no_grad():
        prefix, picks = policies.select(images, ids, k, reassigned=donors)
        if tuple(picks) != policies.names:
            raise ValueError("Unexpected selection policy set or order")
        if prefix.dtype != torch.float32 or prefix.device != images.device or len(prefix) != len(images):
            raise ValueError("Expected an aligned FP32 selector prefix on the image device")
        if common:
            for normalization in ("softmax", "raw"):
                _, extra, _ = policies.select_common(images, k, reassigned=donors, normalization=normalization)
                if picks.keys() & extra.keys():
                    raise ValueError("Duplicate common selection policy")
                picks.update(extra)
    if any(sites.device != images.device for sites in picks.values()):
        raise ValueError("Expected selected sites on the image device")
    packed = _verify_sites(picks, len(images), k)
    return images, target, ids, real, prefix, picks, packed, valid


def _features(policies, images, prefix, sites):
    with torch.no_grad(), amp_autocast(images.device):
        features = policies.extract(images, prefix, sites)
    if features.device != images.device or not features.is_floating_point():
        raise ValueError("Expected floating features on the image device")
    return features.float()


@_fp32_matmuls()
def train_step(policies, probe, optimizer, batch, assignment, device, *, k=72, chunk=1,
               retain_pixels=False, dense_fit=False):
    optimizer.zero_grad(set_to_none=True)
    error = None
    try:
        if dense_fit:
            images, target, ids, _, real, valid = _inputs(batch, device, probe)
            if any(assignment[key] != "dense" for key in ids):
                raise ValueError("Expected full-grid fitting assignments")
            prefix = policies.recipient_prefix(images)
            sites = torch.arange(37**2, device=device).expand(len(images), -1).contiguous()
        else:
            images, target, ids, real, prefix, picks, packed, valid = _select(policies, batch, k, device, probe)
            # Reuse the verified host copy instead of dispatching one device slice per row.
            index = {name: i for i, name in enumerate(picks)}
            selected = [index[assignment[key]] for key in ids]
            sites = packed[selected, torch.arange(len(ids), device="cpu")].to(device)
        labels = target.to(torch.uint8).contiguous().to(device)
        features = _features(policies, images, prefix, sites)
        finite = torch.isfinite(prefix).all() & torch.isfinite(features).all()
        local = dense_probe_loss(features, None if dense_fit else sites, probe, labels,
                                 ignore_index=IGNORE_INDEX,
                                 reduction="sum", chunk_size=chunk, retain_pixels=retain_pixels)
        counts = torch.stack((valid.count_nonzero(), real.count_nonzero())).float().to(device)
        stats = torch.cat((local.detach().reshape(1), counts, (~finite).float().reshape(1)))
    except (ValueError, FloatingPointError, KeyError) as exc:
        # A bad local mask, selector or assignment must stop peers before backward.
        error = exc
        stats = torch.tensor([0, 0, 0, 1], dtype=torch.float32, device=device)
    total = all_reduce_sum(stats)
    loss, valid, rows, invalid = total.cpu().tolist()
    if error is not None:
        raise error
    if invalid or not math.isfinite(loss):
        raise FloatingPointError("Invalid replay input or nonfinite features or loss on a rank")
    # Sum gradients of local CE sums divided by the SAME global pixel count.
    # An empty local rank must still enter backward and all collectives.
    (local / total[1].clamp_min(1)).backward()
    params = list(probe.parameters())
    flat = all_reduce_sum(torch.cat([p.grad.reshape(-1) for p in params]))
    norm = torch.linalg.vector_norm(flat).item()
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite global probe gradient")
    for p, grad in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad = grad.view_as(p)
    if valid:
        optimizer.step()  # An entirely void step must not apply AdamW weight decay.
    return dict(rows=int(rows), valid_pixels=int(valid), ce=loss / max(valid, 1), grad_norm=norm)


@torch.no_grad()
@_fp32_matmuls()
def score_step(policies, probe, batch, device, *, k=72, chunk=1, common=False, verify_standalone=False,
               policy_batch=1, counts_pool=None, transfer_window=1):
    images, target, ids, real, prefix, picks, packed, _ = _select(policies, batch, k, device, probe, common)
    if verify_standalone:
        for name in ("lookwhere", "lookwhere_nms", "t242_d2", "t243_d2"):
            solo_prefix, solo_ids = policies.select_one(images, k, name)
            if not torch.equal(solo_ids, picks[name]) or not torch.equal(solo_prefix, prefix):
                raise RuntimeError(f"Standalone and joint {name} selection disagree at K={k}")
    counts, checks, valid_predictions = [], [torch.isfinite(prefix).all()], []
    if type(policy_batch) is not int or policy_batch not in (1, 2, 4):
        raise ValueError("policy_batch must be 1, 2 or 4")
    if type(transfer_window) is not int or transfer_window not in (1, 2, 4, 8):
        raise ValueError("transfer_window must be 1, 2, 4 or 8")
    if transfer_window > 1 and policy_batch > 1:
        raise ValueError("Keep a single policy per extraction during transfer tests")
    pending = []
    fingerprint = hashlib.sha256()
    for position, group in enumerate(batched(picks.values(), policy_batch), 1):
        # Concatenate complete replica batches in method order. Each group
        # gets the same recipient image/prefix, including the final tail.
        n = len(group)
        inputs = images if n == 1 else images.repeat(n, 1, 1, 1)
        starts = prefix if n == 1 else torch.cat([prefix] * n)
        sites = group[0] if n == 1 else torch.cat(group)
        features = _features(policies, inputs, starts, sites)
        checks.append(torch.isfinite(features).all())
        prediction = dense_argmax(features, sites, probe, size=target.shape[-2:], chunk_size=chunk,
                                  finite_out=checks if transfer_window > 1 else None)
        if prediction.dtype not in (torch.int32, torch.int64) or prediction.shape != (n * len(images), *target.shape[-2:]):
            raise ValueError("Invalid prediction shape or dtype")
        valid_predictions.append(((prediction >= 0) & (prediction < probe.out_features)).all())
        # Batch the byte transfers only. BF16 extraction retains its original
        # shape and all floating-point operations are per-policy.
        pending.append(prediction.to(torch.uint8))
        if len(pending) < transfer_window and position < len(picks):
            continue
        output = pending[0] if len(pending) == 1 else torch.cat(pending)
        pending.clear()
        for labels in output.cpu().split(len(images)):
            if counts_pool is None:
                counts.append(image_counts(labels, target, classes=probe.out_features))
            else:
                # Only host tensors and integer counting enter the pool. The
                # bounded lifetime of one score step preserves error handling.
                counts.append(counts_pool.submit(image_counts, labels, target, probe.out_features))
            fingerprint.update(labels[real].contiguous().numpy().tobytes())
    if counts_pool is not None:
        counts = [future.result() for future in counts]
    if not torch.stack(valid_predictions).all():
        raise ValueError("Invalid prediction before byte conversion")
    if not torch.stack(checks).all():
        raise FloatingPointError("Nonfinite selector prefix or extracted features or logits")
    return dict(predictions_sha256=fingerprint.hexdigest(), ids=np.asarray(ids)[real.numpy()], methods=tuple(picks),
                sites=packed[:, real].transpose(0, 1).numpy().astype(np.int16),
                counts=np.stack(counts, axis=1)[real.numpy()])


def _checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_rank(path: Path, results, *, identity, rank, k):
    methods = results[0]["methods"]
    if any(item["methods"] != methods for item in results):
        raise ValueError("Methods changed between batches")
    with path.with_suffix(".partial").open("wb") as f:
        np.savez(f, identity=identity, rank=rank, k=k, methods=methods,
                 **{key: np.concatenate([r[key] for r in results]) for key in ("ids", "counts", "sites")})
    path.with_suffix(".partial").replace(path)
    path.with_suffix(".sha256").write_text(_checksum(path) + "\n")


def merge_ranks(paths, expected_ids, *, identity, k):
    """Require one real row per ID and the same method order on every rank."""
    rows, methods, hashes = [], None, {}
    for path in paths:
        sha = _checksum(path)
        if sha != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("Corrupt replay shard")
        with np.load(path, allow_pickle=False) as shard:
            rank = int(shard["rank"].item())
            if (shard["identity"].item() != identity or shard["k"].item() != k
                    or rank in hashes or not 0 <= rank < len(paths)):
                raise ValueError("Incompatible replay shard identity, rank or K")
            hashes[rank] = sha
            if methods is not None and methods != tuple(shard["methods"]):
                raise ValueError("Method order changed between ranks")
            methods = tuple(shard["methods"])
            current = {key: shard[key] for key in ("ids", "counts", "sites")}
            shape = (len(current["ids"]), len(methods))
            if (current["ids"].ndim != 1 or current["sites"].shape != (*shape, k)
                    or current["counts"].ndim != 4 or current["counts"].shape[:3] != (*shape, 2)):
                raise ValueError("Invalid rank shard dimensions")
            rows.append(current)
    ids = np.concatenate([row["ids"] for row in rows]).tolist()
    lookup = {key: i for i, key in enumerate(ids)}
    if (len(ids) != len(lookup) or len(set(expected_ids)) != len(expected_ids)
            or set(ids) != set(expected_ids)):
        raise ValueError("Repeated, missing or unexpected evaluation images")
    order = [lookup[key] for key in expected_ids]
    counts, sites = (np.concatenate([row[key] for row in rows])[order] for key in ("counts", "sites"))
    if len(methods) != counts.shape[1] or sites.shape[:2] != counts.shape[:2]:
        raise ValueError("Mismatched count and site records")
    return dict(methods=methods, counts=counts, sites=sites, ids=np.asarray(expected_ids),
                shard_sha256=[hashes[i] for i in range(len(paths))],
                selection_sha256=hashlib.sha256(sites.astype("<i2").tobytes()).hexdigest())
