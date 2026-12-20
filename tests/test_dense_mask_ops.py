import pytest
import torch
from torch import nn

from lookwhere.dense_mask_ops import ColumnProjection, MaskEndpoint, compact_image, compact_projection
from lookwhere.dense_readout import _argmax_from_grid


@pytest.fixture
def model():
    m = nn.Module()
    m.patch_embed = nn.Module()
    m.patch_embed.proj = nn.Conv2d(3, 4, 14, 14)
    m.patch_embed.norm = nn.Identity()
    m.patch_embed.flatten = True
    m.pos_embed = nn.Parameter(torch.randn(1, 1369, 4))
    return m.double()


@pytest.mark.parametrize("k", [64, 72])
@pytest.mark.parametrize("normalized", [False, True])
def test_compact_projection_and_gradients(model, k, normalized):
    rng = torch.Generator().manual_seed(52)
    corners = torch.tensor([0, 36, 1332, 1368])
    middle = torch.randperm(1295, generator=rng)[:k - 4] + 37
    sites = torch.cat((corners, middle))[torch.randperm(k, generator=rng)][None]
    image = torch.randn(1, 3, 518, 518, dtype=torch.float64, generator=rng, requires_grad=True)
    packed = compact_image(image, sites)
    cols = 4
    assert packed.shape == (1, 3, k // cols * 14, 14 * cols)
    for i, site in enumerate(sites[0].tolist()):
        y, x = divmod(site, 37)
        r, c = divmod(i, cols)
        actual = packed[:, :, 14*r:14*r+14, 14*c:14*c+14]
        expected = image[:, :, 14*y:14*y+14, 14*x:14*x+14]
        assert torch.equal(actual, expected)

    embed = model.patch_embed
    if normalized:
        embed.norm = nn.LayerNorm(4).double()
    dense = embed.proj(image).flatten(2).transpose(1, 2)
    expected = (embed.norm(dense) + model.pos_embed)[:, sites[0]]
    actual = compact_projection(model, image, sites)
    assert actual.shape == (1, k, 4)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    upstream = torch.randn(expected.shape, dtype=torch.float64, generator=rng)
    inputs = (image, *model.parameters())
    reference = torch.autograd.grad(expected, inputs, upstream)
    observed = torch.autograd.grad(actual, inputs, upstream)
    for got, want in zip(observed, reference, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-10)


def test_invalid_inputs(model):
    image = torch.zeros(1, 3, 518, 518, dtype=torch.float64)
    sites = torch.arange(64)[None]
    bad = [(image[:, :2], sites), (image[:, :, :-1], sites), (image[:, :, :0, :0], sites),
           (image.expand(2, -1, -1, -1), sites), (image, sites.squeeze(0)),
           (image, sites[:, :0]), (image, sites[:, :63]), (image, sites.int()),
           (image, sites - 1), (image, sites + 1306)]
    for x, ids in bad:
        with pytest.raises(ValueError):
            compact_image(x, ids)
        with pytest.raises(ValueError):
            compact_projection(model, x, ids)


@pytest.mark.parametrize(("field", "value"), [
    ("flatten", False), ("groups", 0), ("stride", (7, 7)), ("padding", (1, 1)),
])
def test_invalid_projection_layout(model, field, value):
    embed = model.patch_embed
    setattr(embed if field == "flatten" else embed.proj, field, value)
    with pytest.raises(ValueError):
        compact_projection(model, torch.zeros(1, 3, 518, 518).double(), torch.arange(64)[None])


@pytest.fixture(params=("checked", "bounded", "tiled"))
def kind(request):
    return request.param


def _check(kind, scores, size):
    expected = _argmax_from_grid(scores.clone(), size, 1).to(torch.uint8)
    actual = MaskEndpoint("cpu", kind, size=size)(scores)
    assert actual.device.type == "cpu" and actual.dtype == torch.uint8
    assert actual.shape == (1, *size)
    assert torch.equal(actual, expected)
    return actual


@pytest.mark.parametrize("size", [(7, 11), (42, 70), (3, 5)])
def test_mask_reference(kind, size):
    scores = torch.randn(1, 150, 3, 5, generator=torch.Generator().manual_seed(42))
    _check(kind, scores, size)


def test_mask_interpolation_and_cross_tile_ties(kind):
    scores = torch.full((1, 150, 2, 2), -4.0)
    scores[0, 49] = torch.tensor([2.0, 0.0])
    scores[0, 100] = torch.tensor([0.0, 2.0])
    scores[0, 99, 1] = 1.5
    assert _check(kind, scores, (2, 5))[0, :, 2].tolist() == [49, 99]


def test_mask_extremes_saturation_and_one_ulp(kind):
    f = torch.finfo(torch.float32)
    scores = torch.full((1, 150, 1, 6), f.min)
    scores[0, 49, 0] = torch.tensor([f.max, f.min, 1.0, -2.0, 256.0, f.min])
    scores[0, 50, 0] = torch.tensor([f.max, f.min, 1.0 + f.eps, -2.0, 257.0, f.min])
    scores[0, 149, 0, 1] = f.max
    scores[0, 99:101, 0, 3] = -1.0
    assert _check(kind, scores, (1, 6)).flatten().tolist() == [49, 149, 50, 99, 50, 0]


@pytest.mark.parametrize("channel", [0, 50, 149])
@pytest.mark.parametrize("bad", [torch.nan, torch.inf, -torch.inf])
def test_mask_nonfinite(kind, channel, bad):
    scores = torch.zeros(1, 150, 3, 5)
    scores[0, channel, -1, -1] = bad
    with pytest.raises(FloatingPointError):
        MaskEndpoint("cpu", kind, size=(7, 11))(scores)


@pytest.mark.parametrize("classes", [0, 1, 50, 100, 149, 151, 200])
def test_mask_invalid_classes(kind, classes):
    with pytest.raises(ValueError):
        MaskEndpoint("cpu", kind, size=(7, 11))(torch.zeros(1, classes, 3, 5))

@pytest.mark.parametrize("malformed", [torch.zeros(2, 150, 3, 3), torch.zeros(150, 3, 3),
                                      torch.zeros(1, 150, 3, 3).bfloat16()])
def test_mask_input_contract(kind, malformed):
    with pytest.raises(ValueError):
        MaskEndpoint("cpu", kind)(malformed)


def test_mask_rejects_corrupt_labels(kind):
    impl = MaskEndpoint("cpu", kind, size=(3, 5))
    impl.kernel = lambda _: torch.full((1, 3, 5), 150, dtype=torch.uint8)
    with pytest.raises(ValueError):
        impl(torch.ones(1, 150, 3, 5))


def test_no_silent_replay(kind):
    impl = MaskEndpoint("cpu", kind, size=(2, 2))
    impl.kernel = lambda _: torch.tensor([[[255, 0], [0, 0]]], dtype=torch.uint8)
    with pytest.raises(ValueError, match="Partial"):
        impl(torch.ones(1, 150, 2, 2))
    assert impl.replays == 0


@pytest.mark.parametrize("k", [64, 72])
@pytest.mark.parametrize("with_bias", [True, False])
def test_packed_order(model, k, with_bias):
    if not with_bias:
        model.patch_embed.proj.bias = None
    q = torch.Generator().manual_seed(52)
    image = torch.randn((1, 3, 518, 518), generator=q, dtype=torch.double)
    sites = torch.cat((torch.tensor([1368, 0]), torch.randperm(1367, generator=q)[:k-2] + 1))[None]
    adapter = ColumnProjection(model, dtype=torch.double)
    actual = adapter(image, sites)
    original = model.patch_embed.proj(image).flatten(2).transpose(1, 2)
    assert actual.shape == (1, k, 4) and adapter.weight.shape == (4, 3584)
    assert not adapter.state_dict() and not list(adapter.parameters())
    torch.testing.assert_close(actual, original[0][sites], rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError):
        adapter(image, sites - 1)
