"""Synthetic CPU comparisons against the unmodified Flamingo attention layer."""

from contextlib import contextmanager

import pytest
import torch

from projections import projected_media
from textaware.flamingo import MaskedCrossAttention


D = 16
K = 72
REJECT = (ValueError, RuntimeError, TypeError)


@pytest.fixture
def example():
    # Deliberately use non-identity normalizations and an inner width different
    # from the model width. Generate everything on CPU without a checkpoint.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7401)
        layer = MaskedCrossAttention(dim=D, dim_media=D, heads=2, dim_head=4)
        layer.requires_grad_(False).eval()
        for norm in (layer.norm, layer.norm_media):
            norm.weight.copy_(torch.linspace(0.6, 1.4, D))
            norm.bias.copy_(torch.linspace(0.2, -0.1, D))
        media = torch.randn(1, 1, K, D)
        x = torch.randn(1, 152, D)
    time = (torch.arange(x.size(1)) >= 3).long().unsqueeze(0)
    valid = torch.tensor([[True]])
    bias = torch.linspace(-4.0, 4.0, K).reshape(1, 1, K)
    return layer, media, x, time, valid, bias


@contextmanager
def count_kv(layer):
    calls = []

    def observe(_module, args, _output):
        calls.append(args[0].detach().clone())

    handle = layer.to_kv.register_forward_hook(observe)
    try:
        yield calls
    finally:
        handle.remove()


def exact(got, expected):
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, expected, rtol=0, atol=0, check_dtype=True)


@pytest.mark.parametrize("amp", [False, True], ids=["fp32", "cpu-bf16-autocast"])
@torch.inference_mode()
def test_native_values_and_single_projection_across_lengths_and_masks(example, amp):
    layer, media, x, time, valid, bias = example
    if amp:
        x, media = x.bfloat16(), media.bfloat16()
    # Vary only one argument at a time where possible. A one-token query
    # after the marker must retain its supplied time even at local index 0.
    cases = [
        (x[:, :9], time[:, :9], valid, None),
        (x[:, :9], time[:, :9], valid, bias),
        (x[:, :9], time[:, :9], ~valid, bias),
        (x[:, :9], torch.zeros_like(time[:, :9]), valid, None),
        (x[:, 8:9], time[:, 8:9], valid, None),
        (x[:, :128], time[:, :128], valid, None),
        (x, time, valid, -bias),
        (-x[:, :9], time[:, :9], valid, None),
    ]
    state = {k: v.clone() for k, v in layer.state_dict().items()}
    original_media = media.clone()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
        with count_kv(layer) as native_calls:
            expected = [layer(q, media, t, ok, b) for q, t, ok, b in cases]
        assert len(native_calls) == len(cases)
        assert not torch.equal(expected[0], expected[1])
        assert not torch.equal(expected[0], expected[-1])
        assert expected[0][:, 3].count_nonzero() > 0
        assert expected[4].count_nonzero() > 0

        with count_kv(layer) as cached_calls:
            with projected_media(layer, media) as forward:
                for (q, t, ok, b), reference in zip(cases, expected, strict=True):
                    actual = forward(q, t, ok) if b is None else forward(q, t, ok, media_bias=b)
                    exact(actual, reference)
                    assert actual.shape == q.shape
                    assert actual[t == 0].count_nonzero() == 0
                    if not ok.item():
                        assert actual.count_nonzero() == 0
            assert len(cached_calls) == 1
            exact(cached_calls[0], native_calls[0])

        # Ordinary calls remain native after the scope closes.
        with count_kv(layer) as restored:
            exact(layer(x, media, time, valid, -bias), expected[6])
        assert len(restored) == 1
    exact(media, original_media)
    assert not layer.training and not any(p.requires_grad for p in layer.parameters())
    assert set(layer.state_dict()) == set(state)
    for name, value in layer.state_dict().items():
        exact(value, state[name])


@torch.inference_mode()
def test_reused_storage_gets_new_projection_and_old_callable_stays_closed(example):
    layer, media, x, time, valid, bias = example
    q, t = x[:, :8], time[:, :8]
    first = layer(q, media, t, valid, bias)
    with count_kv(layer) as calls:
        with projected_media(layer, media) as old:
            exact(old(q, t, valid, bias), first)
            exact(old(q, t, valid, bias), first)
        assert len(calls) == 1
    with pytest.raises(REJECT):
        old(q, t, valid, bias)

    # Only change the contents between scopes, preserving the storage address.
    media.neg_()
    second = layer(q, media, t, valid, bias)
    assert not torch.equal(first, second)
    with count_kv(layer) as calls:
        with projected_media(layer, media) as current:
            with pytest.raises(REJECT):
                old(q, t, valid, bias)
            exact(current(q, t, valid, bias), second)
            exact(current(q, t, valid, bias), second)
        assert len(calls) == 1


@torch.inference_mode()
def test_exception_closes_scope_and_preserves_native_path(example):
    layer, media, x, time, valid, _ = example
    expected = layer(x, media, time, valid)
    with pytest.raises(LookupError, match="synthetic interruption"):
        with projected_media(layer, media) as forward:
            exact(forward(x, time, valid), expected)
            raise LookupError("synthetic interruption")
    with pytest.raises(REJECT):
        forward(x, time, valid)
    exact(layer(x, media, time, valid), expected)
    with projected_media(layer, media) as retry:
        exact(retry(x, time, valid), expected)


def test_training_and_no_grad_without_inference_mode_rejected(example):
    layer, media, x, time, valid, _ = example
    with torch.no_grad(), pytest.raises(REJECT):
        with projected_media(layer, media) as forward:
            forward(x, time, valid)
    layer.train()
    with torch.inference_mode(), pytest.raises(REJECT):
        with projected_media(layer, media) as forward:
            forward(x, time, valid)


@pytest.mark.parametrize("shape", [
    (1, K, D), (2, 1, K, D), (1, 2, K // 2, D),
    (1, 1, K - 1, D), (1, 1, K + 1, D), (1, 1, K, D + 1),
])
@torch.inference_mode()
def test_reject_wrong_media_shape(example, shape):
    layer, _, x, time, valid, _ = example
    with pytest.raises(REJECT):
        with projected_media(layer, torch.zeros(shape)) as forward:
            forward(x, time, valid)


@pytest.mark.parametrize("fault", ["batch", "width", "time", "valid", "bias"])
@torch.inference_mode()
def test_reject_wrong_forward_shapes_including_silent_broadcasts(example, fault):
    layer, media, x, time, valid, bias = example
    if fault == "batch":
        x = x.expand(2, -1, -1)
        time = time.expand(2, -1)
        valid = valid.expand(2, -1)
    elif fault == "width":
        x = x[..., :-1]
    elif fault == "time":
        time = time[:, :1]
    elif fault == "valid":
        valid = valid.expand(1, 2)
    else:
        bias = bias[..., :-1]
    with projected_media(layer, media) as forward:
        with pytest.raises(REJECT):
            forward(x, time, valid, bias)
