"""Synthetic diagnostics for reduction-order changes on TPU, outside request timing."""

from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from .device_utils import amp_autocast


def canvas(tiles, height, width):
    # The leading dimension may absorb complete patch rows.
    x = tiles.reshape(-1, height, width, 3, 14, 14)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(-1, 3, 14 * height, 14 * width)


def rows(x):
    return x.permute(0, 2, 3, 1).reshape(-1, 768)


def reductions(t, conv):
    """Evaluate the same weighted RGB sum under different spatial/channel layouts."""
    k = len(t)
    for h, w in [(8, k // 8), (k // 4, 4), (4, k // 8), (2, k // 8), (1, k // 8),
                 (1, 1), (1, k), (2, k // 2)]:
        yield f"conv_{h}_{w}", rows(conv(canvas(t, h, w)))
    yield "split37", torch.cat([rows(conv(canvas(chunk, 1, len(chunk))))
                                for chunk in t.split(37)])
    for w in (37, 2):
        # Diagnostic padded controls only. Never eligible for a time trial.
        padded = F.pad(t, (0, 0, 0, 0, 0, 0, 0, 74 - k))
        yield f"padded74_w{w}", rows(conv(canvas(padded, 74 // w, w)))[:k]

    # Full-grid BF16 cancellation controls suggest fourteen ordered groups
    # of 42 products (W,H,C). Test zero padding within a group. No extra sites.
    def grouped(z, depth):
        by_column = z.permute(0, 3, 2, 1).flatten(2)
        return F.pad(by_column, (0, depth-42))

    for depth in (64, 128, 192, 256, 512):
        x, y = grouped(t, depth), grouped(conv.weight, depth)
        yield f"column_{depth}", F.linear(x.flatten(1), y.flatten(1), conv.bias)
        xn, yn = [p.transpose(1, 2).unsqueeze(2) for p in (x, y)]
        yield f"tap_{depth}", rows(F.conv2d(xn, yn, conv.bias, stride=(1, 14)))
    axes = "chw"
    for p in permutations(range(1, 4)):
        name = "".join(axes[i-1] for i in p)
        x, y = t.permute(0, *p), conv.weight.permute(0, *p)
        yield name, F.linear(x.flatten(1), y.flatten(1), conv.bias)
        # Zero pad each independent reduction without adding projected sites.
        for multiple in (4, 8, 16, 128):
            pad = (-x.size(-1)) % multiple
            if multiple > 4 and pad == (-x.size(-1)) % (multiple//2):
                continue
            a, w = F.pad(x, (0, pad)), F.pad(y, (0, pad))
            yield f"{name}_{multiple}", F.linear(a.flatten(1), w.flatten(1), conv.bias)
        second = x.flatten(2)
        pad = (-second.size(-1)) % 128
        yield f"{name}_row", F.linear(F.pad(second, (0, pad)).flatten(1),
                                      F.pad(y.flatten(2), (0, pad)).flatten(1), conv.bias)
        if x.size(-1) == 14:
            def folded(z):
                return z.flatten(1, 2).unsqueeze(2)
            yield f"{name}_fold", rows(F.conv2d(folded(x), folded(y), conv.bias, stride=(1, 14)))


def investigate(device, rank):
    torch.manual_seed(52000 + rank)
    conv = nn.Conv2d(3, 768, 14, stride=14).to(device)
    out = {}
    for k in (64, 72):
        stats = {}
        for i in range(12):
            tiles = torch.randn(1369, 3, 14, 14)
            ix = torch.randperm(len(tiles))[:k]
            selected = tiles[ix].to(device)
            with amp_autocast(device):
                dst = rows(conv(canvas(tiles, 37, 37).to(device))).cpu()
                ref = dst[ix]
                if i == 0:
                    fixed = tiles[ix[0]].repeat(1369, 1, 1, 1)
                    copies = rows(conv(canvas(fixed, 37, 37).to(device))).cpu()
                    stats["same_input"] = int((copies != ref[0]).sum())
                for tag, value in reductions(selected, conv):
                    if value.dtype != torch.bfloat16 or value.shape != ref.shape:
                        raise ValueError("Unexpected diagnostic precision or shape")
                    changed = int((value.cpu() != ref).sum())
                    stats[tag] = stats.get(tag, 0) + changed
        out[str(k)] = stats
    return out
