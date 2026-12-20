"""Inference-only candidates for the exact, single-image dense endpoint."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .dense_readout import _argmax_from_grid, _resize
from .device_utils import maybe_compile


def compact_image(image, sites):
    """Gather contiguous runs of 14 RGB pixels without building a full unfold."""
    if (image.shape != (1, 3, 518, 518) or sites.shape not in ((1, 64), (1, 72))
            or sites.dtype != torch.long or image.device != sites.device):
        raise ValueError("Expected one 518 RGB input with 64 or 72 ordered sites")
    if sites.device.type == "cpu" and ((sites < 0).any() or (sites >= 37 * 37).any()):
        raise ValueError("Invalid patch index")
    # Reproduce convolution input packing for the rejected layout controls.
    x = gather_rows(image, sites, torch.arange(14, device=image.device))
    return x.reshape(3, -1, 4, 14, 14).transpose(2, 3).reshape(1, 3, -1, 56)


def gather_rows(image, sites, offset):
    ids = sites.reshape(-1, 1)
    rows = (ids // 37 * 14 + offset) * 37 + ids % 37
    runs = image.reshape(3, 518 * 37, 14).index_select(1, rows.flatten())
    return runs.reshape(3, -1, 14, 14)


def validate_embedding(model):
    embed = model.patch_embed
    proj = embed.proj
    if (not isinstance(proj, nn.Conv2d) or proj.kernel_size != (14, 14)
            or proj.stride != proj.kernel_size or proj.padding != (0, 0)
            or proj.dilation != (1, 1) or proj.groups != 1 or proj.in_channels != 3
            or not embed.flatten or getattr(embed, "dynamic_img_pad", False)
            or not isinstance(embed.norm, (nn.Identity, nn.LayerNorm))
            or model.pos_embed.shape != (1, 1369, proj.out_channels)):
        raise ValueError("Incompatible patch embedding or position grid")
    return proj


def compact_projection(model, image, sites):
    """Diagnostic control. Narrower convolutions can change accumulation order."""
    proj = validate_embedding(model)
    tokens = proj(compact_image(image, sites)).flatten(2).transpose(1, 2)
    return model.patch_embed.norm(tokens) + model.pos_embed[0][sites]


def columns(x):
    """[K,3,14,14] -> [K,14*256]. Pad each W tap, never the site axis.

    A single 588-wide linear projection differed from full BF16 convolution.
    Preserve fourteen 42-product groups in (width, height, channel) order.
    This is an empirical v6e recipe, not a portable bitwise guarantee.
    """
    by_column = x.permute(0, 3, 2, 1).reshape(len(x), 14, 42)
    return F.pad(by_column, (0, 214)).flatten(1)


class ColumnProjection(nn.Module):
    """Frozen inference snapshot. Recreate after changing weights or precision."""

    def __init__(self, model, *, dtype):
        super().__init__()
        proj = validate_embedding(model)
        self.register_buffer("weight", columns(proj.weight.detach().to(dtype)), persistent=False)
        bias = proj.bias.detach().to(dtype).clone() if proj.bias is not None else None
        self.register_buffer("bias", bias, persistent=False)
        self.register_buffer("offset", torch.arange(14, device=proj.weight.device), persistent=False)

    def forward(self, image, sites):
        if (image.shape != (1, 3, 518, 518) or sites.shape not in ((1, 64), (1, 72))
                or sites.dtype != torch.long or not image.device == sites.device == self.weight.device):
            raise ValueError("Unexpected compact projection input")
        if sites.device.type == "cpu" and ((sites < 0).any() or (sites >= 1369).any()):
            raise ValueError("Invalid compact projection site")
        patches = gather_rows(image, sites, self.offset).transpose(0, 1)
        # Keep RGB in FP32 through the gather and padding. Let autocast
        # convert the completed columns at linear, as in the exact control.
        x = columns(patches)
        return F.linear(x, self.weight, self.bias).unsqueeze(0)


def _checked(scores, size):
    """Keep the full finite scan, returning its status in the uint8 mask."""
    y = _resize(scores, size)
    valid = torch.isfinite(y).all()
    labels = y.masked_fill(~valid, 0).argmax(1)
    return labels.masked_fill(~valid, 255).to(torch.uint8)


def _bounded(scores, size, tile=0):
    """Check a sufficient condition on the much smaller pre-resize tensor."""
    # An align_corners=False bilinear interpolant is a convex combination.
    # Conservatively leave a factor of four for finite FP32 intermediates.
    # Flag even extreme finite scores for the full reference scan on the host.
    valid = (scores.abs() <= torch.finfo(torch.float32).max / 4).all()
    safe = scores.masked_fill(~valid, 0)
    if tile:
        best, labels = _resize(safe[:, :tile], size).max(dim=1)
        for start in range(tile, scores.shape[1], tile):
            value, indices = _resize(safe[:, start:start + tile], size).max(dim=1)
            # Strict update keeps the lower global class in cross-tile ties.
            better = value > best
            labels = torch.where(better, indices + start, labels)
            best = torch.where(better, value, best)
    else:
        labels = _resize(safe, size).argmax(dim=1)
    return labels.masked_fill(~valid, 255).to(torch.uint8)


KERNELS = {"checked": _checked, "bounded": _bounded, "tiled": partial(_bounded, tile=50)}


class MaskEndpoint:
    """One device-to-host return on the normal path, including a checked sentinel."""

    def __init__(self, device, kind, *, compile=False, size=(518, 518)):
        if kind not in KERNELS:
            raise ValueError("Unknown mask implementation")
        self.size = size
        self.replays = 0
        self.kernel = maybe_compile(partial(KERNELS[kind], size=size), device,
                                    enable=compile, fullgraph=True, dynamic=False)

    def __call__(self, scores):
        if (scores.ndim != 4 or len(scores) != 1 or scores.size(1) != 150
                or scores.dtype != torch.float32):
            raise ValueError("Expected one FP32 grid with 150 classes")
        output = self.kernel(scores)
        if (output.shape != (1, *self.size) or output.dtype != torch.uint8
                or output.device != scores.device):
            raise ValueError("Mask left the device or changed type or shape")
        mask = output.cpu()
        label = int(mask.numpy().max())
        if label == 255:
            if not (mask.numpy() == 255).all():
                raise ValueError("Partial nonfinite sentinel")
            self.replays += 1
            # A large but finite tensor can still produce a valid result.
            # Replay the original scan for this rare case, including its error.
            return _argmax_from_grid(scores, self.size, 1).to(torch.uint8).cpu()
        if label >= scores.size(1):
            raise ValueError("Out-of-range class ID")
        return mask
