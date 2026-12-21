"""K72 selector training. Only detached *labels* use a counterfactual layout."""

import hashlib
import math

import numpy as np
import torch
from torch.nn import functional as F

from .dense_credit_labels import pack
from .dense_credit_probes import interventions
from .dense_data import IGNORE_INDEX
from .dense_disruption import GRID, K, require_d2
from .dense_engine import _features, _inputs
from .dense_hybrid import native
from .dense_policies import _selector_precision
from .dense_readout import _grid_logits, _resize, dense_probe_loss, valid_pixel_ce
from .dense_shift_run import coordinated
from .device_utils import all_reduce_sum, amp_autocast, cpu_state_dict
from .stage2_model import _keep_gate


ARMS = ("control", "exchange", "replay", "exchange1", "replay1")
BATCH, LOCAL, STEPS = 32, 8, 568
LR, DECAY, CLIP = 3e-5, 0.01, 1.0


def fingerprint(head):
    """Same tensor identity as stage2_model._head_digest, without moving a live head."""
    sha = hashlib.sha256()
    for name, t in sorted(cpu_state_dict(head).items()):
        if t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError("Expected a finite FP32 selector")
        sha.update(f"{name}\t{t.dtype}\t{tuple(t.shape)}\n".encode())
        sha.update(t.contiguous().numpy().tobytes())
    return sha.hexdigest()


def optimizer_for(head):
    return torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=DECAY, fused=False, foreach=False)


def cadence(arm):
    if arm not in ARMS:
        raise ValueError("Unknown credit arm")
    return 0 if arm == "control" else 1 if arm.endswith("1") else 8


def paired_term(maps, data, arm, update):
    """Unnormalized local sum. All rows use the *frozen* owner, even after live drift."""
    period = cadence(arm)
    if maps.shape != (len(maps), 4, GRID**2) or maps.dtype != torch.float32 or update < 0:
        raise ValueError("Expected live four-map FP32 scores and a zero-based step")
    owner = data["owner"].astype(np.int64)
    ids = np.stack([data["original"], data["alternative"]], axis=1)
    idx = torch.from_numpy(owner[:, None] * GRID**2 + ids).to(maps.device)
    scores = maps.flatten(1).gather(1, idx)
    margin = scores[:, 1] - scores[:, 0]
    enabled = period and update % period == 0
    signs = data[arm.removesuffix("1")] if enabled else np.zeros(len(maps), np.int8)
    sign = torch.from_numpy(signs.astype(np.float32)).to(maps.device)
    return (sign.abs() * F.softplus(-sign * margin)).sum(), int(np.count_nonzero(signs))


def inputs(ctx, model, readout, batch, seed):
    images, target, keys, _, real, valid = _inputs(batch, ctx.device, readout)
    if len(keys) != LOCAL or not real.all() or tuple(target.shape[1:]) != (518, 518):
        raise ValueError("Expected eight genuine 518px training images")
    with _selector_precision(ctx.device):
        prefix, maps = model._scores(images, f"t2{seed}_d2")
    return (images, prefix, maps, target.to(torch.uint8).contiguous().to(ctx.device),
            valid.sum((1, 2)).numpy())


def per_image(features, sites, readout, labels):
    """Keep CE reductions inside images. Never compare two batch-averaged rewards."""
    scores = _grid_logits(features, sites, readout, GRID, None, True)
    return torch.stack([
        valid_pixel_ce(_resize(x, labels.shape[1:]), y, ignore_index=IGNORE_INDEX)
        for x, y in zip(scores.split(1), labels.split(1), strict=True)
    ])


@torch.no_grad()
def target_step(ctx, model, readout, batch, seed, update, *, anchor_blocks=None):
    images, prefix, maps, labels, counts = inputs(ctx, model, readout, batch, seed)
    scores = maps.cpu().numpy()
    probes = interventions(scores, batch[2], seed, update // 8)
    if any(tuple(native(s)) != p.original for s, p in zip(scores, probes, strict=True)):
        raise ValueError("Counterfactual prefix disagrees with native D2")
    if anchor_blocks is not None:
        from .dense_retention_anchors import anchors

        selected = np.asarray([p.original for p in probes], dtype=np.int64)
        require_d2(selected)
        anchor_blocks.append(anchors(maps, selected, batch[1], batch[2], seed))
    losses = []
    for field in ("original", "exchange", "replay"):
        picks = [p.original if p.skip else getattr(p, field) for p in probes]
        sites = torch.tensor(picks, device=ctx.device, dtype=torch.long)
        features = _features(model, images, prefix, sites)
        losses.append(per_image(features, sites, readout, labels))
    return pack(probes, torch.stack(losses, 1).cpu().numpy(), counts)


def task_sum(model, images, prefix, maps, sites, readout, labels):
    """Frozen extractor weights still pass the supervised gradient to the selector."""
    gate = _keep_gate(maps.amax(dim=1), sites)
    with amp_autocast(images.device):
        features = model.transfer.model.extractor(
            images, prefix, sites, keep_gate=gate, return_sparse=True)
    if features.shape != (len(images), K, readout.in_features) or not features.requires_grad:
        raise ValueError("Missing the physical K72 straight-through path")
    return dense_probe_loss(features.float(), sites, readout, labels, ignore_index=IGNORE_INDEX,
                            reduction="sum", chunk_size=1, retain_pixels=True)


def step(ctx, model, head, readout, optimizer, batch, data, seed, arm, update):
    with coordinated(ctx, "selector forward"):
        optimizer.zero_grad(set_to_none=True)
        images, prefix, maps, labels, counts = inputs(ctx, model, readout, batch, seed)
        chosen = np.stack([native(row) for row in maps.detach().cpu().numpy()])
        require_d2(chosen)
        sites = torch.from_numpy(chosen).to(images.device)
        ce = task_sum(model, images, prefix, maps, sites, readout, labels)
        aux, n = paired_term(maps, data, arm, update)
        # A frozen decision may no longer lie on the current path. Measure drift
        # without using it to drop or relabel training observations.
        same = chosen[np.arange(LOCAL), data["step"]] == data["original"]
        stats = torch.tensor([int(counts.sum()), n, int(same.sum())],
                             device=ctx.device, dtype=torch.float32)
        stats = torch.cat((torch.stack((ce.detach(), aux.detach())), stats))

    totals = all_reduce_sum(stats)
    ce_sum, aux_sum, pixels, active, matched = totals.cpu().tolist()
    if not math.isfinite(ce_sum + aux_sum) or not pixels:
        raise FloatingPointError("Nonfinite loss or void global step")
    with coordinated(ctx, "selector backward"):
        # We sum gradients. Local means would overweight small valid sets.
        (ce / totals[2] + aux / totals[3].clamp_min(1)).backward()
        params = list(head.parameters())
        if any(p.grad is None or p.grad.dtype != torch.float32 for p in params):
            raise ValueError("Disconnected or non-FP32 head")
        flat = torch.cat([p.grad.reshape(-1) for p in params])

    flat = all_reduce_sum(flat)
    norm = torch.linalg.vector_norm(flat)
    magnitude = float(norm.item())
    if not math.isfinite(magnitude):
        raise FloatingPointError("Nonfinite selector gradient")
    with coordinated(ctx, "selector update"):
        flat = flat * (CLIP / (norm + 1e-6)).clamp(max=1)
        for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
            p.grad = g.view_as(p)
        optimizer.step()
    return dict(task_ce=ce_sum / pixels, pair_loss=aux_sum / max(1, active), active=int(active),
                pixels=int(pixels), step_matches=int(matched), grad_norm=magnitude)
