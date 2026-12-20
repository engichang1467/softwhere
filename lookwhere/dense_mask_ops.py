"""Inference-only candidates for the exact, single-image dense endpoint."""

from functools import partial

import torch
from torch import nn

from .dense_readout import _argmax_from_grid, _resize
from .device_utils import maybe_compile


def compact_image(image, sites):
    """Gather contiguous runs of 14 RGB pixels without building a full unfold."""
    if (image.shape != (1, 3, 518, 518) or sites.shape not in ((1, 64), (1, 72))
            or sites.dtype != torch.long or image.device != sites.device):
        raise ValueError("Expected one 518 RGB input with 64 or 72 ordered sites")
    if sites.device.type == "cpu" and ((sites < 0).any() or (sites >= 37 * 37).any()):
        raise ValueError("Invalid patch index")
    # Flatten (image row, patch column). Select 14 runs per patch.
    # Tall four-column tiles preserve the v6e convolution reduction order
    # in the screen. Wider short tiles changed BF16 activations.
    width = 4
    cols = sites.reshape(-1, 1, width)
    offset = torch.arange(14, device=image.device)[None, :, None]
    rows = ((cols // 37) * 14 + offset) * 37 + cols % 37
    runs = image.reshape(1, 3, 518 * 37, 14).index_select(2, rows.flatten())
    return runs.reshape(1, 3, -1, width * 14)


def compact_projection(model, image, sites):
    """Use the original convolution and bias, with positions from the full grid."""
    embed = model.patch_embed
    proj = embed.proj
    if (not isinstance(proj, nn.Conv2d) or proj.kernel_size != (14, 14)
            or proj.stride != proj.kernel_size or proj.padding != (0, 0)
            or proj.dilation != (1, 1) or proj.groups != 1 or proj.in_channels != 3
            or not embed.flatten or getattr(embed, "dynamic_img_pad", False)
            or not isinstance(embed.norm, (nn.Identity, nn.LayerNorm))
            or model.pos_embed.shape != (1, 1369, proj.out_channels)):
        raise ValueError("Incompatible patch embedding or position grid")
    tokens = proj(compact_image(image, sites)).flatten(2).transpose(1, 2)
    return embed.norm(tokens) + model.pos_embed[0][sites]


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
