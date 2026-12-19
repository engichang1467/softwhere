"""SoftWhere resampler and Perceiver baseline from textaware (torch only)."""

from types import SimpleNamespace

import pytest
import torch

from textaware.flamingo import PerceiverResampler, create_resampler
from textaware.resampler import SoftWhereResampler, pairwise_overlap


@pytest.fixture
def cfg():
    return SimpleNamespace(
        resampler_type="softwhere",
        vision_hidden_size=32,
        vision_grid_size=8,
        llm_hidden_size=16,
        connector_intermediate_size=32,
        num_foveal_tokens=4,
        softwhere_variant="v10",
        softwhere_agg="max",
        softwhere_topk_patches=8,
        softwhere_nms_min_dist=2,
        num_latent_tokens=6,
        perceiver_depth=1,
        xattn_head_dim=8,
        xattn_num_heads=2,
        xattn_ff_mult=4,
    )


@pytest.fixture
def feats():
    torch.manual_seed(0)
    return torch.randn(3, 64, 32)


def _selector_grad(resampler):
    return sum(p.grad.abs().sum().item() for p in resampler.token_learner.parameters() if p.grad is not None)


def test_pairwise_overlap_bounds():
    m = torch.rand(2, 1, 25) + 1e-3
    assert pairwise_overlap(m.expand(-1, 4, -1).contiguous()).item() == pytest.approx(1.0, abs=1e-5)
    disjoint = torch.zeros(1, 2, 8)
    disjoint[0, 0, :4] = 1.0
    disjoint[0, 1, 4:] = 1.0
    assert pairwise_overlap(disjoint).item() == pytest.approx(0.0, abs=1e-6)
    assert pairwise_overlap(torch.rand(1, 1, 8)).item() == 0.0


def test_output_shapes_and_spaced_unique_patches(cfg, feats):
    r = SoftWhereResampler(cfg)
    out = r(feats)
    assert r.num_media_tokens == 12
    assert out["media_tokens"].shape == (3, 12, 16)
    assert out["attn"].shape == (3, 4, 64)
    assert 0.0 <= out["diversity_loss"].item() <= 1.0
    idx = out["patch_indices"]
    assert idx.shape == (3, 8)
    for row in idx.tolist():
        assert row == sorted(set(row))
        yx = [(i // 8, i % 8) for i in row]
        assert all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 2 for i, a in enumerate(yx) for b in yx[i + 1:])


def test_foveal_only_and_v11_grid_free(cfg):
    cfg.softwhere_topk_patches = 0
    cfg.softwhere_variant = "v11"
    out = SoftWhereResampler(cfg)(torch.randn(2, 37, 32))
    assert out["media_tokens"].shape == (2, 4, 16)
    assert out["patch_indices"] is None and out["media_bias"] is None
    assert torch.allclose(out["attn"].sum(-1), torch.ones(2, 4), atol=1e-5)


def test_v10_needs_square_grid_and_known_variant(cfg):
    with pytest.raises(ValueError, match="square patch grid"):
        SoftWhereResampler(cfg)(torch.randn(1, 37, 32))
    cfg.softwhere_variant = "v99"
    with pytest.raises(ValueError, match="softwhere_variant"):
        SoftWhereResampler(cfg)


def test_kept_patches_are_unmodified_in_forward(cfg, feats):
    r = SoftWhereResampler(cfg)
    out = r(feats)
    rows = torch.arange(3).unsqueeze(1)
    weights = out["attn"] / (out["attn"].sum(-1, keepdim=True) + 1e-6)
    tokens = torch.cat([torch.einsum("bsn,bnd->bsd", weights, feats), feats[rows, out["patch_indices"]]], 1)
    assert torch.allclose(out["media_tokens"], r._project(tokens), atol=1e-5)
    assert torch.equal(out["media_bias"], torch.zeros(3, 12))


def test_keep_gate_gradient_survives_feature_scale(cfg, feats):
    """A multiplicative gate would be absorbed by LayerNorm and decay as 1/var."""
    r = SoftWhereResampler(cfg).double()
    grads = []
    for scale in (1.0, 20.0):
        r(feats.double() * scale)["media_bias"][:, 4:].sum().backward()
        grads.append(_selector_grad(r))
        r.zero_grad(set_to_none=True)
    assert all(g > 1e-3 for g in grads), grads
    assert grads[1] > 0.1 * grads[0]


@pytest.mark.parametrize("agg", ["max", "mean", "logsumexp"])
def test_every_aggregation_keeps_gate_differentiable(cfg, feats, agg):
    cfg.softwhere_agg = agg
    r = SoftWhereResampler(cfg)
    r(feats)["media_bias"][:, 4:].sum().backward()
    g = _selector_grad(r)
    assert g > 0 and torch.isfinite(torch.tensor(g))


def test_perceiver_baseline(cfg, feats):
    cfg.resampler_type = "perceiver"
    r = create_resampler(cfg)
    assert isinstance(r, PerceiverResampler) and r.num_media_tokens == 6
    out = r(feats)
    assert out["media_tokens"].shape == (3, 6, 16)
    assert out["diversity_loss"].item() == 0.0
    assert r(torch.randn(1, 17, 32))["media_tokens"].shape == (1, 6, 16)


@pytest.mark.parametrize("variant", ["v10", "v11"])
def test_question_conditions_scores_only_on_121_token_grid(cfg, variant):
    torch.manual_seed(42)
    cfg.selection_mode = "question_aware"
    cfg.softwhere_variant = variant
    cfg.vision_grid_size = 11
    selector = SoftWhereResampler(cfg)
    features = torch.randn(1, 121, cfg.vision_hidden_size).expand(2, -1, -1)
    out = selector(features, question=torch.randn(2, cfg.llm_hidden_size))
    assert not torch.allclose(out["attn"][0], out["attn"][1])
    selected = features[torch.arange(2)[:, None], out["patch_indices"]]
    torch.testing.assert_close(out["media_tokens"][:, cfg.num_foveal_tokens:], selector._project(selected))
