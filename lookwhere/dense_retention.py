"""K72 selector updates for globally pooled soft IoU and frozen hit retention."""

import math

import numpy as np
import torch

from . import dense_credit as credit
from .dense_data import IGNORE_INDEX
from .dense_disruption import GRID, K, require_d2
from .dense_hybrid import native
from .dense_readout import _grid_logits, _resize, valid_pixel_ce
from .dense_shift_run import coordinated
from .device_utils import all_reduce_sum, amp_autocast
from .stage2_model import _keep_gate


ARMS = ("control", "metric", "protect", "combined", "shuffled")
_WEIGHT = 0.1
_TILE = 30


@torch.no_grad()
def metric_sums(grid, labels):
    """Detached local CE sum and [intersection, union, truth] by class.

    Reuse the original B1 resize and CE reduction. A class tile limits mask
    storage and avoids a dense one-hot target and histogram scatter on TPU.
    """
    if (grid.ndim != 4 or labels.ndim != 3 or len(grid) != len(labels)
            or grid.dtype != torch.float32 or grid.device != labels.device):
        raise ValueError("Expected matching FP32 grid scores and pixel targets")
    classes = torch.arange(grid.size(1), device=grid.device, dtype=torch.int32).view(1, -1, 1, 1)
    sums = grid.new_zeros((3, grid.size(1)))
    losses = []
    for x, y in zip(grid.split(1), labels.split(1), strict=True):
        ce, metrics = _image_stats(x, y, classes)
        losses.append(ce)
        sums += metrics
    return torch.stack(losses).sum(), sums


def _image_stats(x, y, classes):
    logits = _resize(x, y.shape[1:])
    ce = valid_pixel_ce(logits, y, ignore_index=IGNORE_INDEX, reduction="sum")
    target = y[:, None].int()
    prob = logits.softmax(1).masked_fill(target == IGNORE_INDEX, 0)
    tiles = []
    for p, ids in zip(prob.split(_TILE, 1), classes.split(_TILE, 1), strict=True):
        hit = target == ids
        # A ground-truth pixel contributes one to the union regardless of p.
        # Sum directly to avoid subtracting nearly equal masses.
        intersection = torch.where(hit, p, 0.).sum((0, 2, 3))
        union = torch.where(hit, 1., p).sum((0, 2, 3))
        truth = hit.sum((0, 2, 3), dtype=torch.float32)
        tiles.append(torch.stack((intersection, union, truth)))
    return ce, torch.cat(tiles, dim=1)


@torch.no_grad()
def soft_terms(totals):
    """Global loss and magnitudes of -dL/dI and dL/dU, with fixed GT support."""
    intersection, union, truth = totals.unbind()
    present = (truth > 0).float()
    classes = present.sum().clamp_min(1)
    # On support union >= truth >= 1. No smoothing on rare classes.
    denom = union.clamp_min(1)
    ratio = intersection / denom
    a = (present / classes) / denom
    return (1 - (present * ratio).sum() / classes).clamp_min(0), a, a * ratio


def grid_gradient(grid, labels, pixels, a, b):
    """Local d(CE / global pixels + global soft loss)/d(grid), one image at a time.

    Per valid pixel, dL/dp_c = b_c - 1[c=y]*(a_y+b_y). Differentiate that
    linear form with fixed global coefficients through softmax and resize.
    Only grid gradients survive each iteration. No second extractor forward.
    """
    correction = a + b
    return torch.cat([_image_gradient(x, y, pixels, correction, b)
                      for x, y in zip(grid.detach().split(1), labels.split(1), strict=True)])


def _image_gradient(x, y, pixels, correction, b):
    leaf = x.requires_grad_(True)
    logits = _resize(leaf, y.shape[1:])
    ce = valid_pixel_ce(logits, y, ignore_index=IGNORE_INDEX, reduction="sum")
    void = y == IGNORE_INDEX
    ids = y.masked_fill(void, 0).long()
    prob = logits.softmax(1)
    positive = prob.gather(1, ids[:, None]).squeeze(1)
    linear = (prob * b[None, :, None, None]).sum(1) - positive * correction[ids]
    loss = ce / pixels + linear.masked_fill(void, 0).sum()
    grad, = torch.autograd.grad(loss, leaf)
    return grad


def anchor_sum(maps, data, *, shuffled=False):
    """Unnormalized squared log-probability drops at the frozen quota owners."""
    def device_array(key):
        return torch.from_numpy(data[key]).to(maps.device)

    sites = device_array("anchor_sites").reshape(len(maps), 4, K // 4)
    mass = device_array("shuffled_mass" if shuffled else "anchor_mass")
    with torch.autocast(maps.device.type, enabled=False):
        logp = torch.log_softmax(maps.float() / 0.25, dim=-1).gather(2, sites).flatten(1)
        drops = (device_array("anchor_logp") - logp).relu()
        return (mass * drops.square()).sum()


def _task_grid(model, images, prefix, maps, sites, readout):
    """Same live, differentiable K72 path as credit.task_sum up to the 37x37 logits."""
    gate = _keep_gate(maps.amax(dim=1), sites)
    with amp_autocast(images.device):
        features = model.transfer.model.extractor(
            images, prefix, sites, keep_gate=gate, return_sparse=True)
    if features.shape != (len(images), K, readout.in_features) or not features.requires_grad:
        raise ValueError("Missing the physical K72 straight-through path")
    return _grid_logits(features.float(), sites, readout, GRID, None, True)


def _history(values, protected, soft_loss):
    cost = values["pair_loss"]
    return dict(values, protected=protected, soft_loss=soft_loss, anchor_cost=cost,
                task_total=values["task_ce"] + soft_loss + _WEIGHT * cost)


def step(ctx, model, head, readout, optimizer, batch, data, seed, arm, update) -> dict:
    """One pre-update objective. Sum rank gradients before clipping and AdamW."""
    if arm not in ARMS or type(update) is not int or not 0 <= update < credit.STEPS:
        raise ValueError("Invalid retention arm or update")
    metric = arm in ("metric", "combined", "shuffled")
    protect = arm in ("protect", "combined", "shuffled")
    with coordinated(ctx, "retention support"):
        count = data["anchor_count"]
        if (count.shape != (credit.LOCAL,) or count.dtype != np.int64
                or (count < 0).any() or (count > K).any()):
            raise ValueError("Invalid component counts")
        local = int(count.sum())

    if arm == "control":
        # The disabled PR54 pair term still gathers two sites per owner.
        rows = dict(data)
        rows.setdefault("owner", data["step"] // (K // 4))
        rows.setdefault("alternative", data["original"])
        n = torch.tensor([local], dtype=torch.float32, device=ctx.device)
        protected = int(all_reduce_sum(n).item())
        values = credit.step(ctx, model, head, readout, optimizer, batch, rows, seed, arm, update)
        return _history(values, protected, 0.)

    with coordinated(ctx, "retention forward"):
        optimizer.zero_grad(set_to_none=True)
        images, prefix, maps, labels, counts = credit.inputs(ctx, model, readout, batch, seed)
        chosen = np.stack([native(row) for row in maps.detach().cpu().numpy()])
        require_d2(chosen)
        sites = torch.from_numpy(chosen).to(images.device)
        same = chosen[np.arange(credit.LOCAL), data["step"]] == data["original"]
        if metric:
            grid = _task_grid(model, images, prefix, maps, sites, readout)
            ce, sums = metric_sums(grid, labels)
        else:
            ce = credit.task_sum(model, images, prefix, maps, sites, readout, labels)
        cost = anchor_sum(maps, data, shuffled=arm == "shuffled") if protect else maps.new_zeros(())
        counts = torch.tensor([int(counts.sum()), local, int(same.sum())],
                              dtype=torch.float32, device=ctx.device)
        stats = torch.cat((torch.stack((ce.detach(), cost.detach())), counts))
        if metric:
            stats = torch.cat((stats, sums.flatten()))

    totals = all_reduce_sum(stats)
    stats_host = totals.cpu()
    ce_sum, raw, pixels, protected, matched = stats_host[:5].tolist()
    if not torch.isfinite(stats_host).all() or not pixels:
        raise FloatingPointError("Nonfinite loss or void global step")
    if metric and stats_host[5:].view(3, -1)[2].sum().item() != pixels:
        raise ValueError("Global IoU support differs from the CE pixel count")
    with coordinated(ctx, "retention backward"):
        soft_loss = 0.
        scale = _WEIGHT / totals[3].clamp_min(1)
        if metric:
            pooled = totals[5:].view(3, -1)
            soft, a, b = soft_terms(pooled)
            soft_loss = float(soft.item())
            if not 0 <= soft_loss <= 1:
                raise FloatingPointError("Invalid pooled soft IoU")
            grad = grid_gradient(grid, labels, totals[2], a, b)
            if protect:
                torch.autograd.backward((grid, cost), (grad, scale))
            else:
                grid.backward(grad)
        else:
            (ce / totals[2] + scale * cost).backward()
        params = list(head.parameters())
        if any(p.grad is None or p.grad.dtype != torch.float32 for p in params):
            raise ValueError("Disconnected or non-FP32 head")
        flat = torch.cat([p.grad.reshape(-1) for p in params])

    flat = all_reduce_sum(flat)
    norm = torch.linalg.vector_norm(flat)
    magnitude = float(norm.item())
    if not math.isfinite(magnitude):
        raise FloatingPointError("Nonfinite selector gradient")
    with coordinated(ctx, "retention update"):
        flat = flat * (credit.CLIP / (norm + 1e-6)).clamp(max=1)
        for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
            p.grad = g.view_as(p)
        optimizer.step()
    values = dict(task_ce=ce_sum / pixels, pair_loss=raw / max(1, protected),
                  active=int(protected) if protect else 0, pixels=int(pixels),
                  step_matches=int(matched), grad_norm=magnitude)
    return _history(values, int(protected), soft_loss)
