"""Tests for the TextAware Flamingo VLM, ported from expedition-tayavision.

All tests build a tiny randomly-initialised model (no HF downloads) so they
run on CPU in a few seconds. Skipped unless the ``textaware`` extra is synced.
"""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Cohere2Config, SiglipVisionConfig  # noqa: E402

from textaware.config import TextAwareConfig  # noqa: E402
from textaware.flamingo import FlamingoLayer  # noqa: E402
from textaware.model import TextAwareForConditionalGeneration  # noqa: E402
from textaware.train import load_trainable, save_trainable  # noqa: E402

IMAGE_TOKEN_ID = 199
VOCAB_SIZE = 200


def build_config(**overrides) -> TextAwareConfig:
    text_config = Cohere2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=VOCAB_SIZE,
        max_position_embeddings=128,
        sliding_window=32,
    ).to_dict()
    vision_tower_config = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=64,
        patch_size=8,
    ).to_dict()

    kwargs = dict(
        vision_hidden_size=32,
        image_size=64,
        vision_grid_size=8,
        llm_hidden_size=64,
        connector_intermediate_size=64,
        num_foveal_tokens=4,
        softwhere_topk_patches=8,
        xattn_head_dim=8,
        xattn_num_heads=2,
        cross_attn_every_n_layers=2,
        image_token_id=IMAGE_TOKEN_ID,
        torch_dtype="float32",
        llm_model_name="CohereLabs/tiny-aya-global",
        text_config=text_config,
        vision_tower_config=vision_tower_config,
    )
    kwargs.update(overrides)
    return TextAwareConfig(**kwargs)


def build_model(open_gates: bool = False, **overrides):
    torch.manual_seed(0)
    model = TextAwareForConditionalGeneration(build_config(**overrides)).eval()
    if open_gates:
        with torch.no_grad():
            for block in model.xattn_blocks:
                block.attn_gate.fill_(1.0)
                block.ff_gate.fill_(1.0)
    return model


@pytest.fixture(scope="module")
def model():
    return build_model()


@pytest.fixture(scope="module")
def open_gate_model():
    return build_model(open_gates=True)


class TestAssembly:
    def test_xattn_blocks_are_interleaved(self, model):
        assert model.xattn_layer_indices == [0, 2]
        layers = model.language_model.model.layers
        assert isinstance(layers[0], FlamingoLayer)
        assert not isinstance(layers[1], FlamingoLayer)

    def test_wrapper_delegates_unknown_attributes(self, model):
        """transformers reads attributes such as ``self_attn`` off the layer."""
        layer = model.language_model.model.layers[0]
        assert layer.self_attn is layer.decoder_layer.self_attn

    def test_media_token_count(self, model):
        assert model.num_media_tokens == 12  # 4 foveal + 8 NMS-selected patches
        assert model.config.num_media_tokens == 12

    def test_perceiver_variant_assembles(self):
        m = build_model(resampler_type="perceiver", num_latent_tokens=6, perceiver_depth=1)
        out = m(
            input_ids=torch.tensor([[5, IMAGE_TOKEN_ID, 7]]),
            pixel_values=torch.randn(1, 3, 64, 64),
        )
        assert m.num_media_tokens == 6
        assert out.image_hidden_states.shape == (1, 6, 64)


class TestGating:
    def test_zero_gates_reproduce_the_frozen_llm(self, model):
        """Flamingo's defining property: at init the VLM *is* the frozen LLM."""
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 9]])
        pixel_values = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            vlm_logits = model(input_ids=ids, pixel_values=pixel_values).logits
            lm_logits = model.language_model(
                inputs_embeds=model.get_input_embeddings()(ids)
            ).logits

        assert torch.allclose(vlm_logits, lm_logits, atol=1e-5)

    def test_open_gates_change_the_output(self, open_gate_model):
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 9]])
        pixel_values = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            vlm_logits = open_gate_model(input_ids=ids, pixel_values=pixel_values).logits
            lm_logits = open_gate_model.language_model(
                inputs_embeds=open_gate_model.get_input_embeddings()(ids)
            ).logits

        assert not torch.allclose(vlm_logits, lm_logits, atol=1e-4)

    def test_gate_values_report_zero_at_init(self, model):
        values = model.gate_values()
        assert set(values) == {
            "gates/attn_layer_0", "gates/ff_layer_0",
            "gates/attn_layer_2", "gates/ff_layer_2",
        }
        assert all(v == 0.0 for v in values.values())


class TestMediaMasking:
    def _attn_only_model(self):
        model = build_model()
        with torch.no_grad():
            for block in model.xattn_blocks:
                block.attn_gate.fill_(1.0)  # ff_gate stays 0 to isolate xattn
        return model

    def test_text_before_the_marker_is_untouched(self):
        model = self._attn_only_model()
        ids = torch.tensor([[5, 6, IMAGE_TOKEN_ID, 7, 8]])
        pixel_values = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            vlm_logits = model(input_ids=ids, pixel_values=pixel_values).logits
            lm_logits = model.language_model(
                inputs_embeds=model.get_input_embeddings()(ids)
            ).logits

        delta = (vlm_logits - lm_logits).abs().amax(-1)[0]
        assert torch.allclose(delta[:2], torch.zeros(2), atol=1e-7)
        assert delta[2:].min() > 0

    def test_only_attends_the_most_recent_image(self):
        model = self._attn_only_model()
        ids = torch.tensor([[IMAGE_TOKEN_ID, 5, 6, IMAGE_TOKEN_ID, 7, 8]])
        torch.manual_seed(1)
        pixels = torch.randn(2, 3, 64, 64)
        other = pixels.clone()
        other[1] = torch.randn(3, 64, 64)  # change only the *second* image

        with torch.no_grad():
            a = model(input_ids=ids, pixel_values=pixels).logits
            b = model(input_ids=ids, pixel_values=other).logits

        delta = (a - b).abs().amax(-1)[0]
        # Positions 0-2 follow image 1 only, so swapping image 2 cannot move them.
        assert torch.allclose(delta[:3], torch.zeros(3), atol=1e-7)
        assert delta[3:].min() > 0

    def test_attend_all_previous_media_mode(self):
        model = build_model(only_attend_immediate_media=False)
        with torch.no_grad():
            for block in model.xattn_blocks:
                block.attn_gate.fill_(1.0)

        ids = torch.tensor([[IMAGE_TOKEN_ID, 5, 6, IMAGE_TOKEN_ID, 7, 8]])
        torch.manual_seed(1)
        pixels = torch.randn(2, 3, 64, 64)
        other = pixels.clone()
        other[0] = torch.randn(3, 64, 64)  # change the *first* image

        with torch.no_grad():
            a = model(input_ids=ids, pixel_values=pixels).logits
            b = model(input_ids=ids, pixel_values=other).logits

        # With cumulative attention, later text still sees the first image.
        assert (a - b).abs().amax(-1)[0][-1] > 0

    def test_marker_count_must_match_image_count(self, model):
        with pytest.raises(ValueError, match="marker"):
            model(
                input_ids=torch.tensor([[5, IMAGE_TOKEN_ID, 7]]),
                pixel_values=torch.randn(2, 3, 64, 64),
            )

    def test_images_are_routed_to_the_right_sample(self):
        """Sample 0 has two images, sample 1 has one — slots must not cross."""
        model = self._attn_only_model()
        ids = torch.tensor(
            [
                [IMAGE_TOKEN_ID, 5, IMAGE_TOKEN_ID, 6],
                [7, IMAGE_TOKEN_ID, 8, 9],
            ]
        )
        torch.manual_seed(2)
        pixels = torch.randn(3, 3, 64, 64)
        other = pixels.clone()
        other[2] = torch.randn(3, 64, 64)  # sample 1's image

        with torch.no_grad():
            a = model(input_ids=ids, pixel_values=pixels).logits
            b = model(input_ids=ids, pixel_values=other).logits

        delta = (a - b).abs().amax(-1)
        assert torch.allclose(delta[0], torch.zeros(4), atol=1e-7)  # sample 0 untouched
        assert delta[1][1:].min() > 0  # sample 1 changed after its marker


class TestTextOnly:
    def test_text_only_forward(self, open_gate_model):
        out = open_gate_model(input_ids=torch.tensor([[5, 6, 7]]))
        assert out.logits.shape == (1, 3, VOCAB_SIZE)

    def test_text_only_equals_the_bare_llm_attention_branch(self):
        """No media -> the cross-attention contribution must be exactly zero."""
        model = build_model()
        with torch.no_grad():
            for block in model.xattn_blocks:
                block.attn_gate.fill_(1.0)

        ids = torch.tensor([[5, 6, 7]])
        with torch.no_grad():
            vlm_logits = model(input_ids=ids).logits
            lm_logits = model.language_model(
                inputs_embeds=model.get_input_embeddings()(ids)
            ).logits
        assert torch.allclose(vlm_logits, lm_logits, atol=1e-6)

    def test_text_only_training_step_keeps_resampler_in_the_graph(self):
        """DDP safety: every rank must produce resampler gradients."""
        model = build_model()
        model.configure_trainable_parameters()
        model.train()

        out = model(input_ids=torch.tensor([[5, 6, 7]]), labels=torch.tensor([[5, 6, 7]]))
        out.loss.backward()

        assert all(p.grad is not None for p in model.resampler.parameters())


class TestTraining:
    def test_only_flamingo_parameters_are_trainable(self):
        model = build_model()
        params = model.configure_trainable_parameters()

        assert all(not p.requires_grad for p in model.vision_encoder.parameters())
        assert all(p.requires_grad for p in model.resampler.parameters())
        assert all(p.requires_grad for p in model.xattn_blocks.parameters())

        assert all(not p.requires_grad for p in model.language_model.parameters())
        assert model.media_marker_delta.requires_grad
        assert any(p is model.media_marker_delta for p in params)

        # The LLM's embedding matrix must never enter the optimizer: it is
        # 262144 x 2048 for tiny-aya-global, so training it to update one row
        # would all-reduce a 1 GiB gradient per micro-step.
        embed = model.get_input_embeddings().weight
        assert not embed.requires_grad
        assert not any(p is embed for p in params)

    def test_marker_delta_trains_while_the_vocabulary_stays_frozen(self):
        model = build_model()
        model.configure_trainable_parameters()
        model.train()

        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7]])
        out = model(input_ids=ids, pixel_values=torch.randn(1, 3, 64, 64), labels=ids)
        out.loss.backward()

        assert model.media_marker_delta.grad.abs().sum() > 0
        assert model.get_input_embeddings().weight.grad is None

    def test_marker_delta_gets_a_gradient_on_text_only_batches(self):
        """DDP would hang if a trainable parameter were skipped by some ranks."""
        model = build_model()
        model.configure_trainable_parameters()
        model.train()

        ids = torch.tensor([[5, 6, 7]])
        model(input_ids=ids, labels=ids).loss.backward()

        assert model.media_marker_delta.grad is not None
        assert model.media_marker_delta.grad.abs().sum() == 0

    def test_marker_delta_shifts_the_marker_embedding_only(self):
        model = build_model(open_gates=True)
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7]])
        px = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            before = model(input_ids=ids, pixel_values=px).logits
            # Must not be a constant vector: the LLM is pre-norm, so a pure DC
            # offset is mean-subtracted away by the first LayerNorm.
            torch.manual_seed(3)
            model.media_marker_delta.normal_(std=0.5)
            after = model(input_ids=ids, pixel_values=px).logits
            text_only_before = model(input_ids=torch.tensor([[5, 6, 7]])).logits
            model.media_marker_delta.zero_()
            text_only_after = model(input_ids=torch.tensor([[5, 6, 7]])).logits

        assert not torch.allclose(before, after, atol=1e-4)
        assert torch.allclose(text_only_before, text_only_after, atol=1e-6)

    def test_backward_produces_flamingo_gradients(self):
        model = build_model()
        model.configure_trainable_parameters()
        model.train()

        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8]])
        out = model(input_ids=ids, pixel_values=torch.randn(1, 3, 64, 64), labels=ids)
        (out.loss + 0.1 * out.diversity_loss).backward()

        assert all(p.grad is not None for p in model.xattn_blocks.parameters())
        assert all(p.grad is not None for p in model.resampler.parameters())
        assert all(p.grad is None for p in model.vision_encoder.parameters())

    def test_diversity_loss_is_returned(self, model):
        out = model(
            input_ids=torch.tensor([[5, IMAGE_TOKEN_ID, 7]]),
            pixel_values=torch.randn(1, 3, 64, 64),
        )
        assert 0.0 <= out.diversity_loss.item() <= 1.0
        assert out.foveal_maps.shape == (1, 4, 64)

    def test_bf16_trainable_master_weights_stay_fp32_and_update(self):
        """BF16 training must keep trainable master weights in FP32 so small
        AdamW updates to LayerNorms (weight=1.0) and open gates (>=0.0625) do
        not round to zero, while keeping frozen encoders in BF16."""
        model = build_model()
        model.vision_encoder.to(dtype=torch.bfloat16)
        model.language_model.to(dtype=torch.bfloat16)
        model.resampler.to(dtype=torch.bfloat16)
        model.xattn_blocks.to(dtype=torch.bfloat16)
        model.media_marker_delta = torch.nn.Parameter(
            model.media_marker_delta.detach().to(dtype=torch.bfloat16)
        )

        trainable = model.configure_trainable_parameters()

        assert all(p.dtype == torch.float32 for p in trainable)
        assert all(p.dtype == torch.bfloat16 for p in model.language_model.parameters())
        assert all(p.dtype == torch.bfloat16 for p in model.vision_encoder.parameters())

        # Reproduce the BF16 quantization walls observed on LayerNorm weights (1.0,
        # half-ULP=3.9e-3) and open gates (0.0625=2^-4, half-ULP=2.44e-4) at lr=1e-4.
        block = model.xattn_blocks[0]
        with torch.no_grad():
            block.attn_gate.fill_(0.0625)
        gate_before = block.attn_gate.detach().clone()
        norm_before = block.attn.norm.weight.detach().clone()

        opt = torch.optim.AdamW(trainable, lr=1e-4)
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8]])
        px = torch.randn(1, 3, 64, 64, dtype=torch.bfloat16)

        model.train()
        out = model(input_ids=ids, pixel_values=px, labels=ids)
        out.loss.backward()
        opt.step()

        assert not torch.equal(block.attn_gate, gate_before)
        assert not torch.equal(block.attn.norm.weight, norm_before)

        # Eval forward without autocast must also work cleanly across the BF16/FP32 boundary.
        model.eval()
        with torch.no_grad():
            eval_out = model(input_ids=ids, pixel_values=px)
        assert torch.isfinite(eval_out.logits).all()


class TestGeneration:
    def test_incremental_decoding_matches_a_full_forward(self, open_gate_model):
        from transformers import DynamicCache

        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 9, 11]])
        pixel_values = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            full = open_gate_model(input_ids=ids, pixel_values=pixel_values).logits
            cache = DynamicCache(
                config=open_gate_model.config.get_text_config(decoder=True)
            )
            prefill = open_gate_model(
                input_ids=ids[:, :-1],
                pixel_values=pixel_values,
                cache=cache,
                use_cache=True,
            )
            step = open_gate_model(
                input_ids=ids[:, -1:],
                cache=prefill.cache,
                use_cache=True,
            )

        assert torch.allclose(full[:, -1], step.logits[:, -1], atol=1e-5)

    def test_generate_with_and_without_cache_agree(self, open_gate_model):
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 9]])
        pixel_values = torch.randn(1, 3, 64, 64)

        cached = open_gate_model.generate(
            input_ids=ids, pixel_values=pixel_values,
            max_new_tokens=6, do_sample=False, use_cache=True,
        )
        uncached = open_gate_model.generate(
            input_ids=ids, pixel_values=pixel_values,
            max_new_tokens=6, do_sample=False, use_cache=False,
        )

        assert cached.shape == (1, ids.shape[1] + 6)
        assert torch.equal(cached, uncached)

    def test_media_state_is_cleared_after_generate(self, open_gate_model):
        open_gate_model.generate(
            input_ids=torch.tensor([[5, IMAGE_TOKEN_ID, 7]]),
            pixel_values=torch.randn(1, 3, 64, 64),
            max_new_tokens=2,
            do_sample=False,
        )
        assert open_gate_model._media_state is None
        assert all(
            layer.media is None
            for layer in open_gate_model.language_model.modules()
            if isinstance(layer, FlamingoLayer)
        )


class TestSerialization:
    def test_save_and_reload_round_trip(self, tmp_path):
        model = build_model(open_gates=True)
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8]])
        pixel_values = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            before = model(input_ids=ids, pixel_values=pixel_values).logits

        model.save_pretrained(tmp_path)
        reloaded = TextAwareForConditionalGeneration.from_pretrained(tmp_path).eval()

        with torch.no_grad():
            after = reloaded(input_ids=ids, pixel_values=pixel_values).logits

        assert reloaded.num_media_tokens == model.num_media_tokens
        assert reloaded.xattn_layer_indices == model.xattn_layer_indices
        assert torch.allclose(before, after, atol=1e-5)

    def test_pipeline_checkpoint_round_trip(self, tmp_path):
        trained = build_model(open_gates=True)
        trained.configure_trainable_parameters()
        with torch.no_grad():
            for p in trained.xattn_blocks.parameters():
                p.add_(torch.randn_like(p) * 0.02)
            for p in trained.resampler.parameters():
                p.add_(torch.randn_like(p) * 0.02)
            trained.media_marker_delta.fill_(0.123)

        params = [p for p in trained.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        save_trainable(tmp_path / "checkpoint_7.pt", trained, optimizer, scheduler, 7)

        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8]])
        pixel_values = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            expected = trained(input_ids=ids, pixel_values=pixel_values).logits

        fresh = build_model(open_gates=True)
        with torch.no_grad():
            baseline = fresh(input_ids=ids, pixel_values=pixel_values).logits
        assert not torch.allclose(baseline, expected, atol=1e-4)

        ckpt = torch.load(tmp_path / "checkpoint_7.pt", weights_only=True)
        load_trainable(fresh, ckpt)
        with torch.no_grad():
            restored = fresh(input_ids=ids, pixel_values=pixel_values).logits

        # The wrapped decoder layers hold unregistered references to the blocks,
        # so an in-place load must be visible through them too.
        assert torch.allclose(restored, expected, atol=1e-5)
        assert ckpt["step"] == 7


class TestMediaStateHygiene:
    def test_images_without_marker_raise(self):
        model = build_model()
        with pytest.raises(ValueError, match="no <image> marker"):
            model(input_ids=torch.tensor([[5, 6, 7]]), pixel_values=torch.randn(1, 3, 64, 64))

    def test_stale_media_is_not_reused_by_a_later_decode(self):
        model = build_model(open_gates=True)
        img_ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7]])
        with torch.no_grad():
            model(input_ids=img_ids, pixel_values=torch.randn(1, 3, 64, 64))

        # A new text-only prefill must clear the previous sequence's media...
        text_ids = torch.tensor([[5, 6, 7]])
        with torch.no_grad():
            out = model(input_ids=text_ids, use_cache=True)
        assert model._media_state is None

        # ...so the following cached decode step sees no media, and matches a
        # plain text-only forward of the same sequence.
        step = torch.tensor([[9]])
        with torch.no_grad():
            cached = model(
                input_ids=step,
                cache=out.cache,
                use_cache=True,
                cache_position=torch.tensor([3]),
            ).logits[:, -1]
            full = model(input_ids=torch.cat([text_ids, step], dim=1)).logits[:, -1]
        assert torch.allclose(cached, full, atol=1e-4)


class TestBatchInvariance:
    """A mixed batch must give the same answer as running each sample alone."""

    def _samples(self):
        # (input_ids, n_images): zero, one and two images, in one batch.
        return [
            ([5, 6, 7, 8, 9], 0),
            ([5, IMAGE_TOKEN_ID, 7, 8, 9], 1),
            ([IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, 8, 9], 2),
        ]

    def test_mixed_image_counts_match_individual_forwards(self):
        torch.manual_seed(0)
        model = build_model(open_gates=True)
        samples = self._samples()
        images = torch.randn(sum(n for _, n in samples), 3, 64, 64)

        batch_ids = torch.tensor([ids for ids, _ in samples])
        with torch.no_grad():
            batched = model(input_ids=batch_ids, pixel_values=images).logits

        cursor = 0
        for row, (ids, n_img) in enumerate(samples):
            px = images[cursor : cursor + n_img] if n_img else None
            cursor += n_img
            with torch.no_grad():
                single = model(input_ids=torch.tensor([ids]), pixel_values=px).logits
            assert torch.allclose(batched[row : row + 1], single, atol=1e-5), (
                f"row {row} ({n_img} image(s)) differs when batched"
            )

    def test_second_image_does_not_leak_backwards(self):
        """Tokens before the 2nd marker must be unaffected by the 2nd image."""
        torch.manual_seed(0)
        model = build_model(open_gates=True)
        ids = torch.tensor([[IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID, 8, 9]])
        img_a = torch.randn(1, 3, 64, 64)

        with torch.no_grad():
            first = model(
                input_ids=ids, pixel_values=torch.cat([img_a, torch.randn(1, 3, 64, 64)])
            ).logits
            second = model(
                input_ids=ids, pixel_values=torch.cat([img_a, torch.randn(1, 3, 64, 64)])
            ).logits

        # Positions 0 and 1 precede the second marker -> identical.
        assert torch.allclose(first[:, :2], second[:, :2], atol=1e-6)
        # Position 2 onwards sees the second image -> must differ.
        assert not torch.allclose(first[:, 2:], second[:, 2:], atol=1e-4)


class TestSelectorLearningSignal:
    """The headline claim: the LM loss must train *which patches* are kept."""

    def _selector_grad(self, model, ids, pixel_values, labels, disable_bias):
        model.zero_grad(set_to_none=True)
        if disable_bias:
            # Drop the straight-through keep-gate, leaving only the foveal path.
            original = model.resampler.forward

            def no_bias(*args, **kwargs):
                out = original(*args, **kwargs)
                return {**out, "media_bias": None}

            model.resampler.forward = no_bias
        try:
            model(input_ids=ids, pixel_values=pixel_values, labels=labels).loss.backward()
        finally:
            if disable_bias:
                del model.resampler.forward
        return sum(
            p.grad.abs().sum().item()
            for p in model.resampler.token_learner.parameters()
            if p.grad is not None
        )

    def test_lm_loss_reaches_the_patch_selector(self):
        torch.manual_seed(0)
        model = build_model(open_gates=True).double()
        ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 9]])
        labels = ids.clone()
        pixel_values = torch.randn(1, 3, 64, 64).double()

        with_gate = self._selector_grad(model, ids, pixel_values, labels, False)
        without_gate = self._selector_grad(model, ids, pixel_values, labels, True)

        assert with_gate > 0
        # The keep-gate must contribute a *material* share of the selector's
        # gradient. When it was a multiplicative scale in front of a LayerNorm
        # the two were identical to ~3e-5 relative, i.e. it did nothing.
        rel = abs(with_gate - without_gate) / max(without_gate, 1e-12)
        assert rel > 0.01, f"keep-gate changes selector grad by only {rel:.2e}"


class TestTrainLoop:
    """textaware.train.main end to end on CPU with a tiny model and fake data."""

    def _patch(self, monkeypatch):
        import textaware.data
        import textaware.model

        class Tokenizer:
            pad_token_id = 0

            def add_special_tokens(self, _):
                return 0

            def convert_tokens_to_ids(self, _):
                return IMAGE_TOKEN_ID

        class Processor:
            def __init__(self, config):
                self.tokenizer = Tokenizer()

        class Dataset(torch.utils.data.Dataset):
            def __init__(self, processor, data_dir, max_seq_len):
                pass

            def __len__(self):
                return 6

            def __getitem__(self, i):
                ids = torch.tensor([5, IMAGE_TOKEN_ID, 7 + i, 8])
                return {
                    "input_ids": ids,
                    "attention_mask": torch.ones_like(ids),
                    "pixel_values": torch.randn(3, 64, 64, generator=torch.Generator().manual_seed(i)),
                    "labels": torch.tensor([-100, -100, 7 + i, 8]),
                }

        monkeypatch.setattr(textaware.model, "TextAwareForConditionalGeneration", lambda cfg: build_model())
        monkeypatch.setattr(textaware.data, "FlamingoProcessor", Processor)
        monkeypatch.setattr(textaware.data, "AlignmentDataset", Dataset)

    def test_complete_resume_is_a_noop(self, monkeypatch, tmp_path):
        from textaware.train import latest_checkpoint, main

        self._patch(monkeypatch)
        args = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--output-dir", str(tmp_path), "--device", "cpu",
                "--batch-size", "2", "--grad-acc-steps", "1", "--num-workers", "0",
                "--wandb-mode", "disabled", "--max-steps", "1", "--resume", "done"]
        main(args)
        path = latest_checkpoint(tmp_path / "done")
        original = path.read_bytes()
        main(args)
        assert latest_checkpoint(tmp_path / "done") == path
        assert path.read_bytes() == original

    def test_checkpoint_only_at_complete_update(self, monkeypatch, tmp_path):
        from textaware.train import latest_checkpoint, main

        self._patch(monkeypatch)
        args = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--output-dir", str(tmp_path), "--device", "cpu",
                "--batch-size", "2", "--grad-acc-steps", "2", "--num-workers", "0",
                "--wandb-mode", "disabled", "--resume", "odd"]
        main(args)  # Three microbatches provide one full update.
        assert latest_checkpoint(tmp_path / "odd").name == "checkpoint_2.pt"
        path = tmp_path / "odd" / "checkpoint_3.pt"
        state = torch.load(latest_checkpoint(path.parent), weights_only=True)
        state["step"] = 3
        torch.save(state, path)
        with pytest.raises(ValueError, match="optimizer boundary"):
            main([*args, "--epochs", "2"])  # Inside the schedule but off a boundary.

    def test_accumulation_replays_from_complete_checkpoint(self, monkeypatch, tmp_path):
        from shutil import copyfile

        from textaware.train import main

        self._patch(monkeypatch)
        args = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--output-dir", str(tmp_path), "--device", "cpu",
                "--batch-size", "2", "--grad-acc-steps", "2", "--num-workers", "0",
                "--epochs", "2", "--wandb-mode", "disabled", "--save-steps", "1"]
        main([*args, "--resume", "whole"])
        # The second update crosses the epoch boundary. Restart before it.
        (tmp_path / "restart").mkdir()
        source = tmp_path / "whole" / "checkpoint_2.pt"
        copyfile(source, tmp_path / "restart" / source.name)
        with pytest.raises(ValueError, match="optimizer boundary"):
            main([*args, "--resume", "restart", "--grad-acc-steps", "1"])
        main([*args, "--resume", "restart"])
        expected, resumed = [
            torch.load(tmp_path / folder / "checkpoint_6.pt", weights_only=True)
            for folder in ("whole", "restart")
        ]
        assert resumed["grad_acc_steps"] == 2
        for key in ("resampler", "xattn_blocks", "media_marker_delta"):
            torch.testing.assert_close(resumed[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(resumed["optimizer"]["state"], expected["optimizer"]["state"], rtol=0, atol=0)
        assert resumed["optimizer"]["param_groups"] == expected["optimizer"]["param_groups"]
        for key in ("step", "lr_scheduler", "scaler"):
            assert resumed[key] == expected[key]

    def test_fp16_trainable_parameters_support_scaling(self):
        model = build_model().half()
        params = model.configure_trainable_parameters()
        assert model.get_input_embeddings().weight.dtype == torch.float16
        optimizer = torch.optim.AdamW(params)
        # GradScaler checks for incompatible gradient dtypes on CPU too.
        scaler = torch.amp.GradScaler("cpu", init_scale=2.0)
        loss = sum(p.flatten()[0].float() for p in params)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        assert all(p.grad.dtype == torch.float32 for p in params)
        assert all(torch.isfinite(p.grad).all() for p in params)

    def test_scaled_overflow_cannot_publish_a_skipped_update(self, monkeypatch, tmp_path):
        import textaware.model
        import textaware.train as train

        self._patch(monkeypatch)

        def overflowing_model(_):
            model = build_model()
            model.media_marker_delta.register_hook(lambda g: torch.full_like(g, float("inf")))
            return model

        monkeypatch.setattr(textaware.model, "TextAwareForConditionalGeneration", overflowing_model)
        monkeypatch.setattr(train, "make_grad_scaler", lambda _: torch.amp.GradScaler("cpu", init_scale=2.0))
        args = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--output-dir", str(tmp_path), "--device", "cpu",
                "--batch-size", "2", "--grad-acc-steps", "1", "--num-workers", "0",
                "--wandb-mode", "disabled", "--max-steps", "1", "--resume", "overflow"]
        with pytest.raises(RuntimeError, match="non-finite"):
            train.main(args)
        assert train.latest_checkpoint(tmp_path / "overflow") is None

    def test_train_checkpoint_and_resume(self, monkeypatch, tmp_path):
        from textaware.train import latest_checkpoint, main

        self._patch(monkeypatch)
        args = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--output-dir", str(tmp_path), "--device", "cpu",
                "--batch-size", "2", "--grad-acc-steps", "1", "--num-workers", "0",
                "--wandb-mode", "disabled", "--save-steps", "100"]
        main([*args, "--resume", "run", "--max-steps", "2"])
        assert latest_checkpoint(tmp_path / "run").name == "checkpoint_2.pt"

        main([*args, "--resume", "run"])  # finishes the 3-step epoch
        ckpt = torch.load(latest_checkpoint(tmp_path / "run"), weights_only=True)
        assert ckpt["step"] == 3
        assert ckpt["xattn_blocks"]["0.attn_gate"].abs().item() > 0  # gates start at 0


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
def test_selection_depends_only_on_masked_question(mode):
    model = build_model(selection_mode=mode)
    image = torch.randn(1, 3, 64, 64)
    # Same image, different questions. The last row changes only the template,
    # answer and padding. Deliberately overmark the image, answer and padding.
    ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 0],
                        [5, IMAGE_TOKEN_ID, 9, 8, 0],
                        [6, IMAGE_TOKEN_ID, 7, 10, 11]])
    labels = torch.full_like(ids, -100)
    labels[:, 3] = ids[:, 3]
    out = model(input_ids=ids, pixel_values=image.expand(3, -1, -1, -1),
                attention_mask=torch.tensor([[1, 1, 1, 1, 0]] * 3),
                question_mask=torch.tensor([[0, 1, 1, 1, 1]] * 3), labels=labels)
    assert torch.equal(out.patch_indices[0], out.patch_indices[2])
    torch.testing.assert_close(out.foveal_maps[0], out.foveal_maps[2])
    assert torch.equal(out.patch_indices[0], out.patch_indices[1]) == (mode == "image_only")


def test_answer_only_gradient_reaches_question_projection():
    model = build_model(open_gates=True, selection_mode="question_aware")
    model.configure_trainable_parameters()
    out = model(input_ids=torch.tensor([[IMAGE_TOKEN_ID, 7, 8, 9]]),
                question_mask=torch.tensor([[0, 1, 1, 0]]),
                labels=torch.tensor([[-100, -100, -100, 9]]),
                pixel_values=torch.randn(1, 3, 64, 64))
    out.loss.backward()
    grad = model.resampler.question_projection.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    assert model.get_input_embeddings().weight.grad is None


@pytest.mark.parametrize("mask", [None, torch.tensor([[1, 0, 1]])])
def test_question_required_for_selection(mask):
    model = build_model(selection_mode="question_aware")
    with pytest.raises(ValueError, match="question_mask"):
        model(input_ids=torch.tensor([[IMAGE_TOKEN_ID, 7, 8]]),
              labels=torch.tensor([[-100, -100, 8]]), question_mask=mask,
              pixel_values=torch.randn(1, 3, 64, 64))


def test_question_generation_cache_parity():
    model = build_model(open_gates=True, selection_mode="question_aware")
    kwargs = dict(input_ids=torch.tensor([[IMAGE_TOKEN_ID, 7, 8]]),
                  question_mask=torch.tensor([[0, 1, 1]]),
                  pixel_values=torch.randn(1, 3, 64, 64),
                  max_new_tokens=3, do_sample=False, pad_token_id=0)
    assert torch.equal(model.generate(**kwargs, use_cache=True),
                       model.generate(**kwargs, use_cache=False))


def test_question_mask_from_rendered_chat_and_padding(tmp_path):
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from textaware.data import AlignmentDataset, FlamingoProcessor, collate_fn

    vocab = ["[UNK]", "<image>", "User", "Assistant", "Which", "bus", "red"]
    backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    processor = FlamingoProcessor.__new__(FlamingoProcessor)
    processor.chat_options = {}
    processor.question_aware = True
    processor.lookwhere_transform = None
    processor.image_processor = lambda **kwargs: {"pixel_values": torch.zeros(1, 3, 64, 64)}
    processor.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    processor.tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    processor.tokenizer.chat_template = (
        "User {{ messages[0]['content'] }} Assistant "
        "{% if messages|length > 1 %}{{ messages[1]['content'] }}{% endif %}"
    )
    Image.new("RGB", (64, 64)).save(tmp_path / "sample.png")
    dataset = AlignmentDataset.__new__(AlignmentDataset)
    dataset.processor = processor
    dataset.data_dir = tmp_path
    dataset.max_seq_len = 32
    dataset.dataset = [
        {"image": "sample.png", "conversations": [{"value": prompt}, {"value": "red bus"}]}
        for prompt in ("<image>\nWhich bus", "bus <image>")
    ]
    batch = collate_fn([dataset[0], dataset[1]], pad_token_id=0)
    assert batch["question_mask"].tolist() == [
        [False, False, True, True, False, False, False],
        [False, True, False, False, False, False, False],
    ]
    assert batch["labels"][batch["question_mask"]].eq(-100).all()
