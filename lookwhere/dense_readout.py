"""Shared linear pixel probe over normalized sparse patches (no prefix tokens)."""

from hashlib import blake2b

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def balanced_policy_assignment(ids, policies, seed):
    """Map each unique training ID to exactly one policy, counts differing by at most one.

    Call once on the full training manifest before sharding. Both the assignment
    and which policies receive the remainder are independent of input order.
    """
    def ranked(items, kind):
        if isinstance(items, (str, bytes)):
            raise ValueError(f"Expected a collection of {kind} values")
        items = list(items)
        if any(type(x) not in (str, int) or x == "" for x in items) or len(set(items)) != len(items):
            raise ValueError(f"Expected unique nonempty string or integer {kind} values")

        def key(x):
            data = f"{seed}:{kind}:{x!r}".encode()
            return blake2b(data, digest_size=16).digest(), data

        return sorted(items, key=key)

    if type(seed) is not int:
        raise ValueError("Expected an integer seed")
    choices = ranked(policies, "policy")
    if not choices:
        raise ValueError("At least one policy is required")
    return {image: choices[i % len(choices)] for i, image in enumerate(ranked(ids, "ID"))}


def _spatial_size(size):
    if type(size) is int:
        size = (size, size)
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or any(type(dim) is not int or dim <= 0 for dim in size)):
        raise ValueError("Expected positive size or (height, width)")
    return tuple(size)


def _neighbor_plan(sites, valid, grid, dtype):
    """Five nearest real sites, resolving equal distances by row-major flat ID."""
    # Same integer priorities as feature_losses.dense_features. Form distances
    # from two small axis tables instead of a [B, grid**2, K, 2] coordinate tensor.
    axis = torch.arange(grid, device=sites.device, dtype=sites.dtype)[None, :, None]
    dy2 = (axis - sites[:, None] // grid).square()
    dx2 = (axis - sites[:, None] % grid).square()
    squared = (dy2[:, :, None, :] + dx2[:, None, :, :]).flatten(1, 2)
    priority = squared * grid**2 + sites[:, None]
    # Exact FP32 keys for the 37x37 TPU path. Keep integer keys on larger grids.
    if 2 * grid**4 <= 2**24:
        priority = priority.float()
    priority = priority.masked_fill(~valid[:, None], 2 * grid**4)
    order = priority.topk(min(5, sites.size(1)), dim=-1, largest=False, sorted=True).indices
    batch = torch.arange(len(sites), device=sites.device)[:, None, None]
    distances = squared.gather(2, order).to(dtype).sqrt()
    inverse = (1.0 / (distances + 1e-8)).masked_fill(~valid[batch, order], 0)
    weights = inverse / inverse.sum(-1, keepdim=True)
    return batch, order, weights


def _interpolate(values, sites, valid, grid):
    batch, order, weights = _neighbor_plan(sites, valid, grid, values.dtype)
    return (values[batch, order] * weights.unsqueeze(-1)).sum(dim=2)


def _grid_logits(features, indices, head, grid, valid, project_first):
    if type(grid) is not int or grid <= 0:
        raise ValueError("Expected a positive grid side")
    if (features.ndim != 3 or 0 in features.shape or not features.is_floating_point()
            or indices.shape != features.shape[:2] or indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected floating [B,K,C] features and integer [B,K] indices without prefix tokens")
    if not isinstance(head, nn.Linear) or head.in_features != features.size(-1) or not head.out_features:
        raise ValueError("Expected a linear head matching the feature dimension")
    if valid is None:
        valid = torch.ones_like(indices, dtype=torch.bool)
    if valid.dtype != torch.bool or valid.shape != indices.shape:
        raise ValueError("Expected a boolean [B,K] valid mask")
    if not features.device == indices.device == valid.device == head.weight.device:
        raise ValueError("Features, indices, mask and head must share a device")
    # Validate manifest values on CPU without a host synchronization per TPU step.
    if indices.device.type == "cpu":
        if not valid.any(dim=1).all():
            raise ValueError("Each image needs at least one valid patch")
        if (valid & ((indices < 0) | (indices >= grid**2))).any():
            raise ValueError("Valid patch index outside grid")
        ordered = indices.masked_fill(~valid, grid**2).sort(dim=1).values
        if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != grid**2)).any():
            raise ValueError("Duplicate valid patch index")

    dtype = torch.float64 if torch.float64 in (features.dtype, head.weight.dtype) else torch.float32
    with torch.autocast(features.device.type, enabled=False):
        # Sanitize *before* projection so a padded NaN cannot enter the weight gradient.
        x = features.masked_fill(~valid.unsqueeze(-1), 0).to(dtype)
        if x.device.type == "cpu" and not torch.isfinite(x).all():
            raise ValueError("Nonfinite valid patch features")
        sites = indices.masked_fill(~valid, 0).to(torch.int32 if grid <= 128 else torch.int64)
        weight = head.weight.to(dtype)
        if project_first:
            x = F.linear(x, weight)
        x = _interpolate(x, sites, valid, grid)
        if not project_first:
            x = F.linear(x, weight)
        if head.bias is not None:
            x = x + head.bias.to(dtype)
        return x.transpose(1, 2).reshape(len(x), -1, grid, grid)


def _resize(scores, size):
    if scores.shape[-2:] == size:
        return scores
    return F.interpolate(scores, size=size, mode="bilinear", align_corners=False)


def dense_logits(features, indices, head, *, grid=37, size=518, valid=None, project_first=True):
    """Return [B, classes, H, W] logits given [B,K,C] patches and [B,K] flat IDs.

    size is a side length or (H,W). Exclude prefix tokens. Set valid=False on
    padding. Each image requires unique in-range real IDs and at least one site.
    project_first=False interpolates features before the linear readout.
    """
    size = _spatial_size(size)
    return _resize(_grid_logits(features, indices, head, grid, valid, project_first), size)


def valid_pixel_ce(logits, target, *, ignore_index=-1, reduction="mean"):
    """Cross-entropy on zero-based [B,H,W] labels. An all-void mean is differentiable zero.

    Use 'sum' with a global valid count for distributed fitting. 'none' returns
    a pixel map with zeros for ignored pixels. No label conversion is implicit.
    """
    if (logits.ndim != 4 or target.shape != logits.shape[:1] + logits.shape[2:]
            or target.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or not logits.is_floating_point() or target.device != logits.device):
        raise ValueError("Expected floating [B,C,H,W] logits and integer [B,H,W] labels on the same device")
    if reduction not in ("none", "sum", "mean"):
        raise ValueError("Expected reduction 'none', 'sum' or 'mean'")
    scores = logits if logits.dtype == torch.float64 else logits.float()
    labels = target.long()
    loss = F.cross_entropy(scores, labels, ignore_index=ignore_index,
                           reduction="none" if reduction == "none" else "sum")
    return loss / (labels != ignore_index).sum().clamp_min(1) if reduction == "mean" else loss


def dense_probe_loss(features, indices, head, target, *, grid=37, valid=None, ignore_index=-1,
                     reduction="mean", chunk_size=1, project_first=True, retain_pixels=False):
    """Resize to target [B,H,W] and compute valid_pixel_ce in chunks of images.

    For multiple chunks, recompute the pixel resize and CE during backward
    instead of retaining B full-resolution softmax tensors. Set chunk_size
    to the batch size to avoid recomputation. To preserve the chunk shape,
    retain_pixels saves each chunk for backward at the expense of more HBM.
    Pass indices=None only for a complete, raster-ordered fitting grid. In
    this case each cell is observed and there is no sparse interpolation.
    """
    if target.ndim != 3 or len(target) != len(features):
        raise ValueError("Expected one [H,W] target per image")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Expected a positive image chunk_size")
    size = _spatial_size(target.shape[-2:])
    if indices is None:
        if (type(grid) is not int or grid < 1 or valid is not None or not isinstance(head, nn.Linear)
                or features.shape != (len(target), grid**2, head.in_features)
                or not features.is_floating_point() or not project_first):
            raise ValueError("Expected full raster features without padding")
        with torch.autocast(features.device.type, enabled=False):
            dtype = torch.float64 if torch.float64 in (features.dtype, head.weight.dtype) else torch.float32
            scores = F.linear(features.to(dtype), head.weight.to(dtype))
            if head.bias is not None:
                scores = scores + head.bias.to(dtype)
            scores = scores.transpose(1, 2).reshape(len(features), -1, grid, grid)
    else:
        scores = _grid_logits(features, indices, head, grid, valid, project_first)
    if chunk_size >= len(scores):
        return valid_pixel_ce(_resize(scores, size), target, ignore_index=ignore_index, reduction=reduction)

    def loss_for_chunk(x, y):
        mode = "sum" if reduction == "mean" else reduction
        return valid_pixel_ce(_resize(x, size), y, ignore_index=ignore_index, reduction=mode)

    parts = []
    for x, y in zip(scores.split(chunk_size), target.split(chunk_size)):
        if not retain_pixels and torch.is_grad_enabled() and x.requires_grad:
            parts.append(checkpoint(loss_for_chunk, x, y, use_reentrant=False, preserve_rng_state=False))
        else:
            parts.append(loss_for_chunk(x, y))
    if reduction == "none":
        return torch.cat(parts)
    total = torch.stack(parts).sum()
    return total / (target.long() != ignore_index).sum().clamp_min(1) if reduction == "mean" else total


@torch.no_grad()
def dense_argmax(features, indices, head, *, grid=37, size=518, valid=None, chunk_size=1, project_first=True,
                 finite_out=None):
    """Return [B,H,W] class IDs while materializing pixel logits for at most chunk_size images."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Expected a positive image chunk_size")
    size = _spatial_size(size)
    scores = _grid_logits(features, indices, head, grid, valid, project_first)
    return _argmax_from_grid(scores, size, chunk_size, finite_out)


def _argmax_from_grid(scores, size, chunk_size, finite_out=None):
    labels, checks = [], []
    for x in scores.split(chunk_size):
        logits = _resize(x, size)
        finite = torch.isfinite(logits).all()
        if logits.device.type == "cpu":
            if not finite:
                raise FloatingPointError("Nonfinite class logits")
        else:
            # Quarantine invalid chunks before argmax, then synchronize once per batch.
            checks.append(finite)
            logits.masked_fill_(~finite, 0)
        labels.append(logits.argmax(dim=1))
        del logits
    if checks:
        finite = torch.stack(checks).all()
        if finite_out is not None:
            finite_out.append(finite)
        elif not finite:
            raise FloatingPointError("Nonfinite class logits")
    return torch.cat(labels)
