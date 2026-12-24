"""Precision boundaries for interleaved TextAware adapters."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from textaware.flamingo import GatedCrossAttentionBlock, _adapter_norm


def test_tpu_mixed_affine_uses_fp32_without_replacing_parameters():
    # Exercise the TPU dtype branch without registering a device on CI.
    norm = nn.LayerNorm(4)
    x = torch.tensor([[1, 2, -1, 4]], dtype=torch.bfloat16, requires_grad=True)
    scale = norm.weight
    proxy = SimpleNamespace(device=SimpleNamespace(type="tpu"), dtype=x.dtype, float=x.float)
    seen = []
    norm.register_forward_pre_hook(lambda m, args: seen.append(args[0].dtype))
    actual = _adapter_norm(norm, proxy)
    assert seen == [torch.float32]
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, norm(x.float()).bfloat16(), rtol=0, atol=0)
    actual[0, 0].backward()
    assert norm.weight is scale
    for t in (scale, norm.bias, x):
        assert t.grad is not None and t.grad.dtype == t.dtype
        assert t.grad.isfinite().all() and t.grad.abs().sum() > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_affine_unchanged(dtype):
    norm = nn.LayerNorm(4).to(dtype=dtype)
    x = torch.arange(8).view(2, 4).to(dtype)
    torch.testing.assert_close(_adapter_norm(norm, x), norm(x), rtol=0, atol=0)


def test_gated_fp32_masters_receive_gradients_under_autocast():
    torch.manual_seed(43)
    block = GatedCrossAttentionBlock(8, 4, heads=2, dim_head=4)
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    media = torch.randn(2, 1, 5, 4, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        block.attn_gate.fill_(0.1)
        block.ff_gate.fill_(0.2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = block(x, media, torch.ones(2, 3, dtype=torch.long), torch.ones(2, 1, dtype=torch.bool))
    y.float().square().mean().backward()
    for p in block.parameters():
        assert p.dtype == torch.float32 and p.grad is not None and p.grad.isfinite().all()
    for norm in (block.attn.norm, block.attn.norm_media, block.ff.norm):
        assert norm.weight.grad.abs().sum() > 0
