"""Isolated frozen-attention experiment, never installed into the active reader.

Bind one cell's media to a single layer. Re-apply queries, masks, softmax and
values at every step. No self-attention or language cache. No global hooks.
The reference is textaware.flamingo.MaskedCrossAttention at 23ac2fe.
"""

from contextlib import contextmanager

import torch
from textaware.flamingo import MaskedCrossAttention, _adapter_norm


def _require(ok):
    if not ok:
        raise ValueError("Invalid single-cell frozen projection scope")


def _precision(device):
    return (
        torch.is_autocast_enabled(device.type),
        torch.get_autocast_dtype(device.type)
        if torch.is_autocast_enabled(device.type)
        else None,
    )


def _parameters(layer):
    # Mutation tracking for normal frozen weights. Inference-only parameters
    # lack version counters. Treat them as immutable for a single lexical scope.
    return tuple(
        (id(p), None if torch.is_inference(p) else p._version)
        for p in (layer.norm_media.weight, layer.norm_media.bias, layer.to_kv.weight)
    )


@contextmanager
def projected_media(layer, media):
    """Projection snapshot for one cell, invalidated at exit, including on failure.

    No class or module state is changed. The caller owns immutable media for this
    cell. Never extend this scope to another question, order, donor or checkpoint.
    """
    _require(
        torch.is_inference_mode_enabled()
        and type(layer) is MaskedCrossAttention
        and not layer.training
        and not layer.norm_media.training
        and not layer.to_kv.training
    )
    _require(
        isinstance(media, torch.Tensor)
        and media.ndim == 4
        and media.shape[:3] == (1, 1, 72)
        and media.size(-1) == layer.to_kv.in_features
        and media.is_floating_point()
        and media.device == layer.to_kv.weight.device
    )
    device = media.device
    precision = _precision(device)
    state = _parameters(layer)
    b, m, n, _ = media.shape
    k, v = layer.to_kv(
        _adapter_norm(layer.norm_media, media.reshape(b, m * n, -1))
    ).chunk(2, dim=-1)
    k, v = layer._split(k), layer._split(v)
    times = torch.arange(1, m + 1, device=device).repeat_interleave(n).view(1, 1, -1)
    opened = True

    def forward(x, text_time, media_valid, media_bias=None):
        if not opened:
            raise RuntimeError("Expired visual projection")
        _require(
            torch.is_inference_mode_enabled()
            and not layer.training
            and _precision(device) == precision
            and _parameters(layer) == state
        )
        _require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.size(0) == 1
            and x.size(1) > 0
            and x.size(-1) == layer.to_q.in_features
            and x.is_floating_point()
            and x.device == device
        )
        _require(
            isinstance(text_time, torch.Tensor)
            and text_time.shape == x.shape[:2]
            and text_time.device == device
            and text_time.dtype == torch.long
        )
        _require(
            isinstance(media_valid, torch.Tensor)
            and media_valid.device == device
            and media_valid.shape == (b, m)
            and media_valid.dtype == torch.bool
        )
        _require(
            media_bias is None
            or (
                isinstance(media_bias, torch.Tensor)
                and media_bias.shape == (b, m, n)
                and media_bias.device == device
                and media_bias.is_floating_point()
            )
        )
        q = layer._split(layer.to_q(_adapter_norm(layer.norm, x))) * layer.scale
        sim = torch.matmul(q, k.transpose(-1, -2))
        if media_bias is not None:
            sim = sim + media_bias.reshape(b, 1, 1, m * n).to(sim.dtype)
        if layer.only_attend_immediate_media:
            mask = text_time.unsqueeze(-1) == times
        else:
            mask = text_time.unsqueeze(-1) >= times
        mask = mask & media_valid.repeat_interleave(n, dim=1).unsqueeze(1)
        sim = sim.masked_fill(~mask.unsqueeze(1), torch.finfo(sim.dtype).min)
        attn = sim.softmax(dim=-1)
        attn = attn * mask.any(dim=-1).unsqueeze(1).unsqueeze(-1)
        out = torch.matmul(attn, v)
        return layer.to_out(
            out.transpose(1, 2).reshape(b, x.shape[1], layer.heads * layer.dim_head)
        )

    try:
        yield forward
    finally:
        opened = False
        k = v = times = None
