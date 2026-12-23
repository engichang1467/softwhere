"""Synthetic CPU parity with single-caption Qwen3 and the K72 LookWhere path."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from textaware.efficient_loss import _row_ce, loss_terms


@pytest.mark.parametrize("k", [1, 3, 72])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_caption_means_and_gradients(k, dtype):
    # Label the markers deliberately. No marker may contribute a target.
    labels = torch.tensor([[3, -100, 1, -100, -100, -100],
                           [-100, -100, 4, 2, 1, 5],
                           [-100, -100, 3, -100, 2, 1]])
    starts = (0, 2, 3)
    marker = torch.arange(6)[None] == torch.tensor(starts)[:, None]
    logits = torch.randn(3, 5 + k, 7, generator=torch.Generator().manual_seed(9),
                         dtype=dtype, requires_grad=True)
    got = _row_ce(logits, labels, marker, k)
    assert got.dtype == torch.float32
    # Independent oracle. Insert the ignore run row by row, then score each
    # individual next-token prediction at its own logit index.
    rows, tokens = [], []
    for i, start in enumerate(starts):
        row = labels[i].tolist()
        row[start:start + 1] = [-100] * k
        losses = [-logits[i, j - 1].float().log_softmax(0)[target]
                  for j, target in enumerate(row) if j and target != -100]
        rows.append(torch.stack(losses).mean())
        tokens.extend(losses)
    expected = torch.stack(rows).mean()
    torch.testing.assert_close(got, expected)
    assert not torch.isclose(got, torch.stack(tokens).mean())
    grad, = torch.autograd.grad(got, logits)
    ref, = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(grad, ref)
    assert torch.count_nonzero(grad[:, -1]) == 0


def test_reject_truncated_logits_and_never_drop_empty_answers():
    logits = torch.zeros(2, 5, 7)
    labels = torch.tensor([[-100, -100, 2], [-100, -100, -100]])
    marker = torch.tensor([[True, False, False]] * 2)
    with pytest.raises(ValueError, match="full logits"):
        _row_ce(logits[:, :-1], labels, marker, 3)
    assert torch.isnan(_row_ce(logits, labels, marker, 3))


@pytest.fixture
def model(monkeypatch):
    pytest.importorskip("transformers")
    import modeling
    from timm.models.vision_transformer import VisionTransformer
    from test_textaware_model import build_config
    from test_textaware_qwen3 import tiny_qwen
    from textaware.config import LLM_NAMES
    from textaware.model import TextAwareForConditionalGeneration

    def tiny(name, *, img_size, **kwargs):
        return VisionTransformer(img_size=img_size, patch_size=14, embed_dim=16, num_heads=2,
                                 depth=1, reg_tokens=4, no_embed_class=True, num_classes=0)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(57)
        weights = {"selector": {"backbone": tiny("", img_size=154).state_dict(),
                                "head": modeling.SelectorHead(16, 16).state_dict()},
                   "extractor": tiny("", img_size=518).state_dict()}

        def load(path, **kwargs):
            assert path == "lookwhere_dinov2.pt"
            return weights

        cfg = build_config(llm_model_name=LLM_NAMES["qwen3"], text_config=tiny_qwen().to_dict(),
                           lookwhere_checkpoint="lookwhere_dinov2.pt", connector_type="mlp",
                           selection_mode="question_aware", softwhere_topk_patches=72)
        with monkeypatch.context() as patch:
            patch.setattr(modeling.timm, "create_model", tiny)
            patch.setattr(modeling.torch, "load", load)
            net = TextAwareForConditionalGeneration(cfg)
        net.configure_trainable_parameters()
        net.language_model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        yield net.train()


def _batch(n):
    from test_textaware_model import IMAGE_TOKEN_ID
    from textaware.train import _fixed_collate

    rng = torch.Generator().manual_seed(37)
    items = []
    for i in range(n):
        prompt = [4, 8 + i] + [17] * (i % 3)
        prompt.insert(i % 3, IMAGE_TOKEN_ID)
        answer = [26 + i] * (1 + i % 4)
        ids = torch.tensor(prompt + answer)
        items.append(dict(input_ids=ids, labels=torch.tensor([-100] * len(prompt) + answer),
                          question_mask=(ids < 20) & ids.ne(4), attention_mask=torch.ones_like(ids),
                          pixel_values=torch.randn(3, 518, 518, generator=rng)))
    return _fixed_collate(items, pad_token_id=0, length=9)


class _Wrapper(nn.Module):
    """Exercise unwrapping and forward dispatch without a process group."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.calls = 0

    def forward(self, **inputs):
        self.calls += 1
        assert inputs["use_cache"] is False
        assert (inputs["labels"] is not None) == (len(inputs["input_ids"]) == 1)
        return self.module(**inputs)


@pytest.mark.parametrize("n", [1, 2, 4, 8])
def test_k72_against_native_caption_accumulation(model, n):
    batch = _batch(n)
    params = list(model.resampler.parameters())
    reference, picks = [], []
    state = torch.get_rng_state()
    for i in range(n):
        out = model(**{k: v[i:i + 1] for k, v in batch.items()}, use_cache=False)
        reference.append(torch.stack([out.loss, out.spatial_kl, out.diversity_loss]).detach())
        picks.append(out.patch_indices)
        ((out.loss + out.spatial_kl + 0 * out.diversity_loss) / n).backward()
    grads = [p.grad.clone() for p in params]
    model.zero_grad(set_to_none=True)
    wrapped = _Wrapper(model)
    ce, kl, div, ids = loss_terms(wrapped, batch, batch_per_rank=n)
    assert wrapped.calls == 1 and ids.shape == (n, 72)
    assert torch.equal(ids, torch.cat(picks))
    torch.testing.assert_close(torch.stack([ce, kl, div]), torch.stack(reference).mean(0))
    (ce + kl + 0 * div).backward()
    assert torch.equal(state, torch.get_rng_state())
    assert all(p.grad is None for p in model.language_model.parameters())
    assert all(p.grad is None for p in model.vision_encoder.parameters())
    for param, expected in zip(params, grads, strict=True):
        torch.testing.assert_close(param.grad, expected, atol=2e-6, rtol=1e-4)


def test_only_valid_question_tokens_reach_selector_and_ce_gradients(model):
    batch = _batch(2)
    # The label filter from _pool_questions must survive omitting decoder
    # labels. The model independently excludes marker and padding positions.
    batch["question_mask"] |= (batch["labels"] != -100) | (batch["attention_mask"] == 0)
    batch["question_mask"] |= batch["input_ids"] == model.image_token_id
    before = {k: v.clone() for k, v in batch.items()}
    with torch.no_grad():
        native = model(**batch, use_cache=False)
    ce, kl, _, sites = loss_terms(model, batch, batch_per_rank=2)
    torch.testing.assert_close(kl, native.spatial_kl, atol=0, rtol=0)
    assert torch.equal(sites, native.patch_indices)
    assert all(torch.equal(v, before[k]) for k, v in batch.items())
    ce.backward()
    for module in (model.resampler.question_projection, model.resampler.project, model.resampler.head):
        assert any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters())


def test_contract(model):
    batch = _batch(2)
    for invalid in (1, 3, 2.0, True):
        with pytest.raises(ValueError, match="aligned"):
            loss_terms(model, batch, batch_per_rank=invalid)
    with pytest.raises(ValueError, match="aligned"):
        loss_terms(model, dict(batch, labels=batch["labels"][:, :-1]), batch_per_rank=2)
    model.config.connector_type = "gated"
    with pytest.raises(ValueError, match="MLP"):
        loss_terms(model, batch, batch_per_rank=2)


def test_bf16_native_inserted_labels_and_row_gradients(model):
    """Hold BF16 batch kernels fixed and isolate the change of CE reduction."""
    batch = _batch(4)
    decoder = model.language_model.to(dtype=torch.bfloat16)
    captured = []

    def record(_, args, kwargs):
        captured.append(kwargs["labels"])

    hook = decoder.register_forward_pre_hook(record, with_kwargs=True)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            native = model(**batch, use_cache=False)
    finally:
        hook.remove()
    assert native.logits.dtype == torch.bfloat16
    assert captured[0].shape == (4, batch["labels"].size(1) + 71)
    reference = torch.stack([
        decoder.loss_function(logits=logit, labels=label, vocab_size=decoder.config.vocab_size)
        for logit, label in zip(native.logits.split(1), captured[0].split(1), strict=True)
    ]).mean()
    assert not torch.isclose(native.loss, reference)
    params = tuple(model.resampler.parameters())
    expected = torch.autograd.grad(reference + native.spatial_kl, params)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        ce, kl, div, sites = loss_terms(model, batch, batch_per_rank=4)
    assert all(t.dtype == torch.float32 for t in (ce, kl, div))
    assert torch.equal(sites, native.patch_indices)
    torch.testing.assert_close(ce, reference)
    torch.testing.assert_close(kl, native.spatial_kl, atol=0, rtol=0)
    actual = torch.autograd.grad(ce + kl, params)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)
