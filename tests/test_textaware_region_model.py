"""Offline, synthetic recipient/selector isolation with tiny Qwen3 and sparse ViTs."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from timm.models.vision_transformer import VisionTransformer

import modeling
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_qwen3 import tiny_qwen
from textaware.config import LLM_NAMES
from textaware.model import TextAwareForConditionalGeneration
from textaware.pilot import check_answer_path
from textaware.region_model import RegionModel
from textaware.train import load_trainable


@pytest.fixture
def models(monkeypatch):
    """Build real K72 selectors from synthetic, in-memory weights only."""
    def tiny(name, *, img_size, **kwargs):
        return VisionTransformer(img_size=img_size, patch_size=14, embed_dim=16, num_heads=2,
                                 depth=1, reg_tokens=4, no_embed_class=True, num_classes=0)

    def build(mode="question_aware"):
        def config():
            return build_config(llm_model_name=LLM_NAMES["qwen3"], text_config=tiny_qwen().to_dict(),
                                lookwhere_checkpoint="lookwhere_dinov2.pt", connector_type="mlp",
                                selection_mode=mode, softwhere_topk_patches=72)

        region = RegionModel(config())
        base = TextAwareForConditionalGeneration(config())
        assert region.state_dict().keys() == base.state_dict().keys()
        base.load_state_dict(region.state_dict(), strict=True)
        for model in (region, base):
            model.configure_trainable_parameters()
            model.train()
        return region, base

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(57)
        weights = {"selector": {"backbone": tiny("", img_size=154).state_dict(),
                                "head": modeling.SelectorHead(16, 16).state_dict()},
                   "extractor": tiny("", img_size=518).state_dict()}

        def load(path, **kwargs):
            assert path == "lookwhere_dinov2.pt"
            return weights

        monkeypatch.setattr(modeling.timm, "create_model", tiny)
        monkeypatch.setattr(modeling.torch, "load", load)
        yield build


@pytest.fixture
def batch():
    # The longer question overlaps both answer positions of the shorter row.
    ids = torch.tensor([[11, IMAGE_TOKEN_ID, 13, 14, 6, 31, 2, 0, 0, 0],
                        [12, 9, 3, IMAGE_TOKEN_ID, 17, 18, 19, 6, 33, 2]])
    return dict(input_ids=ids, attention_mask=ids.ne(0).long(),
                pixel_values=torch.randn(2, 3, 518, 518, generator=torch.Generator().manual_seed(17)),
                question_mask=torch.tensor([[0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
                                            [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]], dtype=torch.bool),
                labels=ids.masked_fill(~(ids.eq(31) | ids.eq(33) | ids.eq(2)), -100))


def prompts(batch, *, swap=False):
    attention = batch["attention_mask"].bool() & batch["labels"].eq(-100)
    fields = dict(selector_input_ids=batch["input_ids"].masked_fill(~attention, 0),
                  selector_question_mask=batch["question_mask"], selector_attention_mask=attention.long())
    return {k: (v.flip(0) if swap else v)[:, :8].clone() for k, v in fields.items()}


def same_output(actual, expected):
    for key in ("loss", "logits", "image_hidden_states", "patch_indices", "foveal_maps",
                "diversity_loss", "spatial_kl"):
        torch.testing.assert_close(getattr(actual, key), getattr(expected, key), atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
def test_same_question_and_answer_probe(models, batch, mode):
    model, base = models(mode)
    extra = {} if mode == "image_only" else prompts(batch)
    actual = model(**batch, **extra, use_cache=False)
    expected = base(**batch, use_cache=False)
    same_output(actual, expected)
    assert actual.logits.shape[:2] == (2, 10 + 72 - 1)
    if mode == "image_only":
        torch.testing.assert_close(model._media_state, base._media_state, atol=0, rtol=0)
    else:
        assert model._media_state is None
    actual.loss.backward()
    expected.loss.backward()
    for p, ref in zip(model.resampler.parameters(), base.resampler.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref.grad, rtol=0, atol=0)
    metrics = check_answer_path(model, {**batch, **extra}, SimpleNamespace(device=torch.device("cpu"), world_size=1))
    assert metrics["probe/answer_head_grad"] > 0
    if mode == "question_aware":
        assert metrics["probe/answer_question_grad"] > 0
    else:
        with pytest.raises(ValueError, match="Image-only"):
            model(**batch, **prompts(batch))
    assert model.training
    if mode == "question_aware":
        assert model._media_state is None


def test_swapped_prompt_cannot_replace_decoder_text_image_or_ce(models, batch):
    model, base = models()
    swapped = prompts(batch, swap=True)
    original = {k: v.clone() for k, v in {**batch, **swapped}.items()}
    with torch.no_grad():
        natural = model(**batch, **prompts(batch), use_cache=False)
        # Independent oracle pools just the literal donor question tokens,
        # keeps the original pixel order, and replays those K72 visual tokens.
        embed = base.get_input_embeddings()
        pooled = torch.stack([embed(torch.tensor(ids)).float().mean(0) for ids in ([17, 18, 19], [13, 14])])
        vision = base.get_image_features(batch["pixel_values"], pooled)
        text = {k: v for k, v in batch.items() if k != "pixel_values"}
        oracle = base.eval()(**text, visual_tokens=vision["media_tokens"], use_cache=False)

    out = model(**batch, **swapped, use_cache=False)
    assert (out.patch_indices != natural.patch_indices).any(1).all()
    assert torch.equal(out.patch_indices, vision["patch_indices"])
    torch.testing.assert_close(out.foveal_maps, vision["attn"], rtol=0, atol=0)
    torch.testing.assert_close(out.logits, oracle.logits, rtol=0, atol=0)
    torch.testing.assert_close(out.loss, oracle.loss, rtol=0, atol=0)
    assert all(torch.equal(original[k], v) for k, v in {**batch, **swapped}.items())
    out.loss.backward()
    for part in (model.resampler.question_projection, model.resampler.head, model.resampler.project):
        grads = [p.grad for p in part.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads) and any(g.norm() > 0 for g in grads)
    for part in (model.language_model, model.vision_encoder):
        assert all(p.grad is None for p in part.parameters())
    assert model._media_state is None


@torch.no_grad()
def test_masked_text_and_recipient_answer_do_not_condition_selection(models, batch):
    model, _ = models()
    swapped = prompts(batch, swap=True)
    out = model(**batch, **swapped, use_cache=False)
    # Change both padding and non-question chat tokens. Move the independent
    # marker by padding the whole selector beyond the recipient width.
    ids = swapped["selector_input_ids"]
    ids[~swapped["selector_question_mask"] & ids.ne(IMAGE_TOKEN_ID)] = 67
    longer = {k: torch.nn.functional.pad(v, (4, 0)) for k, v in swapped.items()}
    same_output(model(**batch, **longer, use_cache=False), out)
    edited = {**batch, "input_ids": batch["input_ids"].clone(), "labels": batch["labels"].clone()}
    edited["input_ids"][0, 5] = edited["labels"][0, 5] = 55
    other = model(**edited, **swapped, use_cache=False)
    assert torch.equal(other.foveal_maps, out.foveal_maps)
    assert torch.equal(other.patch_indices, out.patch_indices)
    assert not torch.equal(other.loss, out.loss)


@torch.no_grad()
def test_plain_model_restores_trainable_weights_for_a_normal_prompt(models, batch):
    model, base = models()
    for param in model.resampler.parameters():
        param.add_(0.001)
    load_trainable(base, dict(resampler=model.resampler.state_dict(), xattn_blocks=model.xattn_blocks.state_dict(),
                              media_marker_delta=None, llm_model_name=model.config.llm_model_name,
                              llm_revision=model.config.llm_revision))
    prompt = prompts(batch)
    normal = {k.removeprefix("selector_"): v for k, v in prompt.items()}
    normal["pixel_values"] = batch["pixel_values"]
    same_output(base.eval()(**normal, use_cache=False), model.eval()(**normal, **prompt, use_cache=False))


def test_reject_invalid_and_missing_prompts(models, batch):
    model, _ = models()
    prompt = prompts(batch)
    for missing in prompt:
        with pytest.raises(ValueError, match="all three"):
            model(**batch, **{k: v for k, v in prompt.items() if k != missing})
    with pytest.raises(ValueError, match="all three"):
        model(**batch)
    invalid = [
        {"selector_input_ids": prompt["selector_input_ids"].float()},
        {"selector_question_mask": prompt["selector_question_mask"][:1]},
        {"selector_attention_mask": prompt["selector_attention_mask"][:, 1:]},
        {"selector_attention_mask": prompt["selector_attention_mask"] * 2},
        {"selector_question_mask": torch.zeros_like(prompt["selector_question_mask"])},
        {"selector_question_mask": prompt["selector_question_mask"] | prompt["selector_attention_mask"].eq(0)},
        {"selector_question_mask": prompt["selector_question_mask"] | prompt["selector_input_ids"].eq(IMAGE_TOKEN_ID)},
        {"selector_input_ids": prompt["selector_input_ids"] - 1},
        {"selector_input_ids": prompt["selector_input_ids"] + 208},
        {"selector_question_mask": prompt["selector_input_ids"].eq(IMAGE_TOKEN_ID)},
        {"selector_labels": batch["labels"]},
        {"pixel_values": None},
        {"visual_tokens": torch.zeros(2, 72, 48)},
        {"inputs_embeds": model.get_input_embeddings()(batch["input_ids"])},
    ]
    for change in invalid:
        with pytest.raises(ValueError):
            model(**{**batch, **prompt, **change})
        assert model._media_state is None


def test_failure_clears_media_before_next_answer_probe(models, batch, monkeypatch):
    model, _ = models()
    swapped = prompts(batch, swap=True)

    def fail(**kwargs):
        raise RuntimeError("synthetic decoder failure")

    with monkeypatch.context() as patch:
        patch.setattr(model.language_model, "forward", fail)
        with pytest.raises(RuntimeError, match="synthetic decoder failure"):
            model(**batch, **swapped, use_cache=False)
    assert model._media_state is None
    ctx = SimpleNamespace(device=torch.device("cpu"), world_size=1)
    metrics = check_answer_path(model, {**batch, **swapped}, ctx)
    assert metrics["probe/answer_head_grad"] > 0
    assert metrics["probe/answer_question_grad"] > 0
    assert model._media_state is None


def test_bf16_mlp_preserves_fp32_selection_and_answer_gradient(models, batch):
    model, base = models()
    for instance in (model, base):
        instance.language_model.bfloat16()
    one = {k: v[:1] for k, v in batch.items()}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = model(**one, **prompts(one), use_cache=False)
        expected = base(**one, use_cache=False)
    same_output(actual, expected)
    assert actual.foveal_maps.dtype == actual.spatial_kl.dtype == torch.float32
    actual.loss.backward()
    grad = model.resampler.question_projection.weight.grad
    assert grad.dtype == torch.float32 and grad.isfinite().all() and grad.norm() > 0
