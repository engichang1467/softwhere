"""TextAware with a frozen decoder and two visual connectors.

The gated path conditions interleaved decoder layers on separate visual media.
The LLaVA MLP replaces each sample's single image marker with its sparse sites.
"""

from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import (
    CONFIG_MAPPING,
    AutoModelForCausalLM,
    DynamicCache,
    GenerationMixin,
    PreTrainedModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)
from transformers.modeling_outputs import ModelOutput

from textaware import config as backbones
from textaware.config import LLM_NAMES, NEMOTRON, QWEN4B, REFCOCO_STOPS, TextAwareConfig, decoder_identity
from textaware.flamingo import (
    FlamingoLayer,
    add_gated_cross_attention,
    clear_layer_conditioning,
    condition_layers,
    create_resampler,
)


def insert_visual_tokens(marker, text, visual, mask, positions, labels):
    """Replace one marker per row with K embeddings, preserving left/right padding."""
    batch, length, _ = text.shape
    k = visual.shape[1]
    rows = torch.arange(batch, device=text.device)[:, None]
    start = marker.long().argmax(1, keepdim=True)
    offset = torch.arange(length + k - 1, device=text.device)[None] - start
    inside = (offset >= 0) & (offset < k)
    visual_index = offset.clamp(0, k - 1)
    source = start + offset - visual_index
    embeddings = torch.where(inside[..., None], visual.to(text.dtype)[rows, visual_index],
                             text[rows, source])
    mask = torch.ones_like(marker, dtype=torch.long) if mask is None else mask
    if positions is None:
        positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    positions = positions.expand(batch, -1)[rows, source] + visual_index
    if labels is not None:
        labels = labels[rows, source].masked_fill(inside, -100)
    return embeddings, mask[rows, source], positions, labels


class SigLIPVisionEncoder(nn.Module):
    """Frozen SigLIP2 tower returning ``(B, num_patches, vision_hidden_size)``."""

    def __init__(self, config: TextAwareConfig):
        super().__init__()
        self.feature_layer = config.vision_feature_layer
        if config.vision_tower_config is not None:
            self.vision_model = SiglipVisionModel(
                SiglipVisionConfig(**config.vision_tower_config)
            )
        else:
            self.vision_model = SiglipVisionModel.from_pretrained(
                config.vision_model_name,
                dtype=config.dtype,
                cache_dir=config.cache_dir,
            )
        self.vision_model.requires_grad_(False)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_model(
            pixel_values=pixel_values, output_hidden_states=True, return_dict=True
        )
        if isinstance(self.feature_layer, int):
            return out.hidden_states[self.feature_layer]
        return out.last_hidden_state


@dataclass
class TextAwareOutput(ModelOutput):
    """Output type for TextAwareForConditionalGeneration."""

    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor | None = None
    cache: object | None = None
    hidden_states: tuple[torch.FloatTensor, ...] | None = None
    attentions: tuple[torch.FloatTensor, ...] | None = None
    image_hidden_states: torch.FloatTensor | None = None
    diversity_loss: torch.FloatTensor | None = None
    spatial_kl: torch.FloatTensor | None = None
    foveal_maps: torch.FloatTensor | None = None
    patch_indices: torch.LongTensor | None = None


_INSTRUCT_SHAPE = ("qwen3", 36, 2560)


class TextAwareForConditionalGeneration(PreTrainedModel, GenerationMixin):
    """Flamingo-style multilingual VLM with Qwen3 or Tiny Aya."""

    config_class = TextAwareConfig
    main_input_name = "input_ids"
    _supports_flash_attn_2 = False
    _no_split_modules = ["SigLIPVisionEncoder"]
    _tied_weights_keys = {"language_model.lm_head.weight": "language_model.model.embed_tokens.weight"}

    def __init__(self, config: TextAwareConfig, **kwargs):
        super().__init__(config, **kwargs)

        if config.llm_model_name == LLM_NAMES[NEMOTRON]:
            from transformers import NemotronHForCausalLM

            if config.dtype != backbones.NEMOTRON_DTYPE:
                raise ValueError("The pinned Nemotron checkpoint requires BF16 before loading")
            self._tied_weights_keys = {}
            self.language_model, diagnostics = NemotronHForCausalLM.from_pretrained(
                config.llm_model_name, dtype=config.dtype, revision=config.llm_revision,
                cache_dir=config.cache_dir, output_loading_info=True, use_kernels=False,
            )
            if any(diagnostics.values()):
                raise ValueError(f"Incomplete Nemotron weights: {diagnostics}")
            lm = self.language_model
            cfg = lm.config
            if (cfg.model_type != "nemotron_h" or cfg.hidden_size != backbones.NEMOTRON_WIDTH
                    or cfg.layer_types != backbones.NEMOTRON_LAYERS or cfg.tie_word_embeddings
                    or [layer.block_type for layer in lm.model.layers] != cfg.layer_types
                    or lm.get_input_embeddings().weight.shape != (cfg.vocab_size, cfg.hidden_size)
                    or lm.get_output_embeddings().weight.shape != (cfg.vocab_size, cfg.hidden_size)
                    or lm.get_input_embeddings().weight is lm.get_output_embeddings().weight
                    or lm.generation_config.eos_token_id != list(REFCOCO_STOPS[config.llm_model_name])
                    or lm.generation_config.pad_token_id != 0):
                raise ValueError("Unexpected Nemotron architecture or generation settings")
            for name, param in lm.named_parameters():
                if param.dtype != config.dtype and not (
                    param.dtype == torch.float32 and name.endswith(("gate.weight", "e_score_correction_bias"))
                ):
                    raise ValueError(f"Unexpected Nemotron weight dtype for {name}: {param.dtype}")
            lm.requires_grad_(False)
        elif config.text_config is not None:
            text_config_cls = CONFIG_MAPPING[config.text_config["model_type"]]
            text_cfg = text_config_cls.from_dict(config.text_config)
            self.language_model = AutoModelForCausalLM.from_config(text_cfg)
        else:
            instruct = config.llm_model_name == LLM_NAMES[QWEN4B]
            loaded = AutoModelForCausalLM.from_pretrained(
                config.llm_model_name,
                dtype=config.dtype,
                revision=config.llm_revision,
                cache_dir=config.cache_dir,
                output_loading_info=instruct,
            )
            if instruct:
                self.language_model, diagnostics = loaded
                if any(diagnostics.values()):
                    raise ValueError(f"Incomplete Qwen3-4B-Instruct weights: {diagnostics}")
                text = self.language_model.config
                generation = self.language_model.generation_config
                stops = REFCOCO_STOPS[config.llm_model_name]
                if ((text.model_type, text.num_hidden_layers, text.hidden_size) != _INSTRUCT_SHAPE
                        or not text.tie_word_embeddings or generation.eos_token_id != list(stops)
                        or generation.pad_token_id != stops[1]):
                    raise ValueError("Unexpected Qwen3-4B-Instruct model or generation config")
            else:
                self.language_model = loaded
        if config.text_config is None:
            config.text_config = self.language_model.config.to_dict()
            config._text_config_obj = None

        config.llm_hidden_size = self.language_model.config.hidden_size
        # Opt-in only. Preserve the original FP32 draws before any cast to
        # the frozen backbone dtype. Legacy initialization keeps its rounding.
        masters = getattr(config, "trainable_precision", None)
        if masters not in (None, "fp32"):
            raise ValueError("Unknown trainable initialization precision")
        stack_dtype = torch.float32 if masters else config.dtype
        if config.lookwhere_checkpoint:
            from textaware.vision import FrozenLookWhere, SparseResampler

            self._keep_in_fp32_modules_strict = {"vision_encoder", "resampler"}
            self.vision_encoder = FrozenLookWhere(config)
            self.resampler = SparseResampler(config, self.vision_encoder)
        else:
            self.vision_encoder = SigLIPVisionEncoder(config)
            if config.vision_tower_config is None:
                config.vision_tower_config = self.vision_encoder.vision_model.config.to_dict()
            self.resampler = create_resampler(config).to(stack_dtype)
        if masters:
            self._keep_in_fp32_modules_strict = set(self._keep_in_fp32_modules_strict or ()) | {
                "resampler", "xattn_blocks", "media_marker_delta",
            }

        self.xattn_blocks, self.xattn_layer_indices = nn.ModuleList(), []
        if config.connector_type == "gated":
            self.xattn_blocks, self.xattn_layer_indices = add_gated_cross_attention(
                self.language_model,
                lm_hidden_size=config.llm_hidden_size,
                media_hidden_size=config.llm_hidden_size,
                every_n_layers=config.cross_attn_every_n_layers,
                dim_head=config.xattn_head_dim,
                heads=config.xattn_num_heads,
                ff_mult=config.xattn_ff_mult,
                only_attend_immediate_media=config.only_attend_immediate_media,
            )
            self.xattn_blocks.to(torch.float32 if masters else self.get_input_embeddings().weight.dtype)

        # An input-only offset keeps the frozen vocabulary and tied output head intact.
        self.media_marker_delta = (
            nn.Parameter(torch.zeros(config.llm_hidden_size, dtype=stack_dtype))
            if config.train_media_token_embedding
            else None
        )

        self.generation_config = deepcopy(self.language_model.generation_config)
        if self.language_model.config.model_type in ("qwen3", "nemotron_h"):
            if self.language_model.config.model_type == "nemotron_h":
                self.generation_config.use_cache = False
            # Keep the pinned stop IDs but disable the checkpoint's sampling defaults.
            self.generation_config.do_sample = False
            self.generation_config.num_beams = 1
            self.generation_config.temperature = 1.0
            self.generation_config.top_p = 1.0
            self.generation_config.top_k = 50
        self._image_token_id: int | None = config.image_token_id
        self._media_state: dict | None = None

        self.post_init()

    def _init_weights(self, module):
        pass

    # ------------------------------------------------------------------
    # Tokenizer / embeddings
    # ------------------------------------------------------------------

    @property
    def image_token_id(self) -> int:
        if self._image_token_id is None:
            raise ValueError("image_token_id not set. Call setup_tokenizer() first.")
        return self._image_token_id

    @property
    def num_media_tokens(self) -> int:
        return self.resampler.num_media_tokens

    def setup_tokenizer(self, tokenizer) -> None:
        """Register the ``<image>`` marker token and resize the embeddings.

        Initialize a newly allocated row to the pretrained embedding mean.
        When the tokenizer fits the existing padded vocabulary, preserve all
        tied output logits and let the input-only marker offset train.
        """
        num_added = tokenizer.add_special_tokens(
            {"additional_special_tokens": [self.config.image_token]}
        )
        self._image_token_id = tokenizer.convert_tokens_to_ids(self.config.image_token)
        if self.config.llm_model_name == LLM_NAMES[NEMOTRON]:
            stops = REFCOCO_STOPS[self.config.llm_model_name]
            expected = decoder_identity(self.config)["tokenizer"]
            if (self._image_token_id != expected["image_token_id"]
                    or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != expected["template_sha256"]
                    or tokenizer.eos_token_id != stops[-1] or tokenizer.pad_token_id != 0
                    or self._image_token_id in stops or self._image_token_id not in tokenizer.all_special_ids
                    or tokenizer.encode(self.config.image_token, add_special_tokens=False) != [self._image_token_id]
                    or len(tokenizer) != self.get_output_embeddings().weight.size(0) + 1):
                raise ValueError("Unexpected Nemotron special tokens or vocabulary")
            # Input-only marker. Never resize the untied output head or introduce
            # a new class into its softmax. Reusing a tokenizer is safe.
            weight = self.get_input_embeddings().weight.detach()
            if weight.size(0) == self._image_token_id:
                extended = torch.cat((weight, weight.mean(dim=0, keepdim=True)))
                self.set_input_embeddings(nn.Embedding.from_pretrained(extended, freeze=True))
            elif weight.size(0) != len(tokenizer):
                raise ValueError("Unexpected Nemotron vocabulary")
        elif self.config.llm_model_name == LLM_NAMES[QWEN4B]:
            expected = decoder_identity(self.config)["tokenizer"]
            stops = REFCOCO_STOPS[self.config.llm_model_name]
            if (self._image_token_id != expected["image_token_id"]
                    or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != expected["template_sha256"]
                    or (tokenizer.eos_token_id, tokenizer.pad_token_id) != stops
                    or self._image_token_id in stops or self._image_token_id not in tokenizer.all_special_ids):
                raise ValueError("Unexpected Qwen special tokens or vocabulary")
            self.generation_config.eos_token_id = list(stops)
            self.generation_config.pad_token_id = tokenizer.pad_token_id
        self.config.image_token_id = self._image_token_id

        if num_added > 0 and len(tokenizer) > self.get_input_embeddings().num_embeddings:
            with torch.no_grad():
                mean_embedding = self.get_input_embeddings().weight.mean(dim=0)
                self.language_model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
                self.get_input_embeddings().weight[self._image_token_id].copy_(mean_embedding)
            self.config.text_config = self.language_model.config.to_dict()
            self.config._text_config_obj = None  # invalidate cached config

        if (self.config.llm_model_name == LLM_NAMES[QWEN4B]
                and self.get_input_embeddings().weight is not self.get_output_embeddings().weight):
            raise ValueError("Qwen3-4B-Instruct embeddings must remain tied")

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    # ------------------------------------------------------------------
    # Trainable-parameter policy
    # ------------------------------------------------------------------

    def configure_trainable_parameters(self) -> list[torch.nn.Parameter]:
        """Freeze everything except the Flamingo stack, Flamingo-style.

        Trainable: the resampler and the gated cross-attention blocks.  When
        ``config.train_media_token_embedding`` is set, the ``<image>`` marker
        also gets a learned embedding offset (``media_marker_delta``).  The
        LLM's own embedding matrix stays frozen, so the rest of the vocabulary
        -- and the tied ``lm_head`` -- cannot drift.
        """
        # Keep trainable master weights in FP32 so AdamW updates are not lost to
        # BF16/FP16 rounding (e.g. LayerNorm weights at 1.0 or tanh gates above
        # 2^-5 stalling at lr<=1e-4) and GradScaler can unscale FP16 gradients.
        # Frozen encoders stay in their reduced dtype; autocast handles compute.
        low_precision = (torch.float16, torch.bfloat16)
        for module in (self.resampler, self.xattn_blocks):
            if any(p.dtype in low_precision for p in module.parameters()):
                module.float()
        if self.media_marker_delta is not None and self.media_marker_delta.dtype in low_precision:
            self.media_marker_delta = nn.Parameter(self.media_marker_delta.detach().float())
        self.requires_grad_(False)
        self.resampler.requires_grad_(True)
        self.xattn_blocks.requires_grad_(True)

        params = list(self.resampler.parameters()) + list(self.xattn_blocks.parameters())

        if self.media_marker_delta is not None:
            self.media_marker_delta.requires_grad_(True)
            params.append(self.media_marker_delta)

        return params

    # ------------------------------------------------------------------
    # Vision -> media tokens
    # ------------------------------------------------------------------

    def get_image_features(
        self, pixel_values: torch.Tensor, question: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode and resample images into media tokens.

        Returns the resampler output dict; ``media_tokens`` has shape
        ``(num_images, num_media_tokens, llm_hidden_size)``.
        """
        if self.config.lookwhere_checkpoint:
            return self.resampler(pixel_values, self.vision_encoder, question)
        features = self.vision_encoder(pixel_values)
        first_param = next(self.resampler.parameters(), None)
        if first_param is not None and features.dtype != first_param.dtype:
            try:
                autocast_on = torch.is_autocast_enabled(features.device.type)
            except RuntimeError:
                autocast_on = False
            # AMP does not necessarily cast LayerNorm inputs. A legacy
            # reduced-precision resampler cannot normalize FP32 activations
            # with BF16 weights, even inside an autocast region.
            if not autocast_on or first_param.dtype in (torch.float16, torch.bfloat16):
                features = features.to(first_param.dtype)
        if self.config.selection_mode == "question_aware":
            return self.resampler(features, question=question)
        return self.resampler(features)

    def _pool_questions(self, input_ids, question_mask, attention_mask, labels, counts):
        """Use frozen input embeddings, never contextualized decoder states."""
        if question_mask is None or question_mask.shape != input_ids.shape:
            raise ValueError("question_aware selection requires question_mask aligned with input_ids")
        valid = question_mask.bool() & input_ids.ne(self.image_token_id)
        if attention_mask is not None:
            valid = valid & attention_mask.bool()
        if labels is not None:
            valid = valid & labels.eq(-100)
        lengths = valid.sum(dim=1, keepdim=True)
        if ((counts > 0) & (lengths.squeeze(1) == 0)).any():
            raise ValueError("question_mask must include valid question tokens for each image sample")
        with torch.no_grad():
            embeddings = self.get_input_embeddings()(input_ids)
            pooled = embeddings.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1, dtype=torch.float32)
        return pooled / lengths.clamp_min(1)

    def _build_media(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        question_mask=None,
        attention_mask=None,
        labels=None,
    ) -> dict:
        """Group per-image media tokens into ``(B, M, n, D)`` batch slots.

        Images arrive flat (one row per image in the batch); each sample claims
        as many as it has ``<image>`` markers, in order.
        """
        num_images = pixel_values.shape[0]

        counts = (input_ids == self.image_token_id).sum(dim=1)  # (B,)
        batch_size = input_ids.shape[0]
        total = int(counts.sum().item())
        if total != num_images:
            raise ValueError(
                f"Got {num_images} image(s) but {total} <image> marker(s) in the batch. "
                "Each image needs exactly one <image> marker."
            )

        sample_idx = torch.repeat_interleave(
            torch.arange(batch_size, device=counts.device), counts, output_size=num_images
        )
        question = None
        if self.config.selection_mode == "question_aware":
            pooled = self._pool_questions(input_ids, question_mask, attention_mask, labels, counts)
            question = pooled[sample_idx]
        resampled = self.get_image_features(pixel_values, question)
        media_tokens = resampled["media_tokens"]
        _, n_tok, dim = media_tokens.shape
        max_images = max(1, int(counts.max().item()))
        media = media_tokens.new_zeros(batch_size, max_images, n_tok, dim)
        media_valid = torch.zeros(
            batch_size, max_images, dtype=torch.bool, device=media_tokens.device
        )
        token_bias = resampled.get("media_bias")
        media_bias = (
            None
            if token_bias is None
            else token_bias.new_zeros(batch_size, max_images, n_tok)
        )

        if num_images > 0:
            offsets = torch.cumsum(counts, dim=0) - counts
            slot_idx = torch.arange(num_images, device=counts.device) - offsets[sample_idx]
            media[sample_idx, slot_idx] = media_tokens
            media_valid[sample_idx, slot_idx] = True
            if media_bias is not None:
                media_bias[sample_idx, slot_idx] = token_bias

        return {
            "media": media,
            "media_bias": media_bias,
            "media_valid": media_valid,
            "counts": counts,
            "media_tokens": media_tokens,
            "attn": resampled["attn"],
            "spatial_kl": resampled.get("spatial_kl"),
            "patch_indices": resampled.get("patch_indices"),
            "diversity_loss": resampled["diversity_loss"],
        }

    def _empty_media(self, input_ids: torch.LongTensor) -> dict:
        """Zero media with an all-false validity mask, for text-only batches.

        A dummy image is still pushed through the vision encoder and resampler
        so that their parameters take part in the autograd graph (keeping DDP
        gradient reduction in sync across ranks).
        """
        device = input_ids.device
        batch_size = input_ids.shape[0]
        dtype = self.get_input_embeddings().weight.dtype

        if self.training:
            img_size = self.config.image_size
            dummy_pixel = torch.zeros(1, 3, img_size, img_size, device=device, dtype=dtype)
            dummy_question = dummy_pixel.new_zeros(1, self.config.llm_hidden_size)
            resampled = self.get_image_features(dummy_pixel, dummy_question)
            media_tokens = resampled["media_tokens"]
            media = media_tokens[:1].unsqueeze(0).expand(batch_size, -1, -1, -1) * 0.0
            diversity_loss = resampled["diversity_loss"] * 0.0
        else:
            media = torch.zeros(
                batch_size, 1, self.num_media_tokens, self.config.llm_hidden_size,
                device=device, dtype=dtype,
            )
            diversity_loss = torch.zeros((), device=device, dtype=dtype)

        return {
            "media": media,
            "media_bias": None,
            "media_valid": torch.zeros(batch_size, 1, dtype=torch.bool, device=device),
            "counts": torch.zeros(batch_size, dtype=torch.long, device=device),
            "media_tokens": None,
            "attn": None,
            "diversity_loss": diversity_loss,
        }

    # ------------------------------------------------------------------
    # Forward / generation
    # ------------------------------------------------------------------

    @staticmethod
    def _past_length(cache) -> int:
        if cache is None or not hasattr(cache, "get_seq_length"):
            return 0
        return int(cache.get_seq_length())

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        question_mask: torch.Tensor | None = None,
        visual_tokens: torch.Tensor | None = None,
        *,
        verified_single_image: bool = False,
        **kwargs,
    ) -> TextAwareOutput:
        """Validate each fixed caption batch before transfer for training or teacher-forced eval."""
        if input_ids is None:
            raise ValueError(
                "TextAwareForConditionalGeneration needs input_ids to locate "
                "<image> markers; pass input_ids rather than inputs_embeds."
            )

        if self.language_model.config.model_type == "nemotron_h":
            if cache is not None or use_cache:
                raise ValueError("Nemotron RefCOCO requires uncached replay")
            use_cache = False
        if type(verified_single_image) is not bool:
            raise ValueError("verified_single_image must be a bool")
        has_markers = verified_single_image or bool((input_ids == self.image_token_id).any())
        is_decode_step = not verified_single_image and self._past_length(cache) > 0
        if not is_decode_step:
            self._media_state = None

        if verified_single_image:
            from textaware.fixed_media import single_image_media

            if (type(self) is not TextAwareForConditionalGeneration or use_cache is not False
                    or cache is not None or position_ids is not None or inputs_embeds is not None
                    or visual_tokens is not None or kwargs):
                raise ValueError("Expected an uncached, full caption forward")
            self._media_state = None
            inputs_embeds, state = single_image_media(
                self, input_ids, pixel_values, attention_mask, question_mask, labels
            )
        elif visual_tokens is not None:
            # Evaluation replay uses exactly one precomputed sequence per prompt.
            counts = input_ids.eq(self.image_token_id).sum(1)
            if (self.training or pixel_values is not None or is_decode_step or not counts.eq(1).all()
                    or visual_tokens.ndim != 3 or visual_tokens.size(0) != len(input_ids)
                    or not visual_tokens.size(1) or visual_tokens.size(2) != self.config.llm_hidden_size):
                raise ValueError("Replay requires eval mode and one visual sequence per image prompt")
            state = dict(media=visual_tokens[:, None], media_tokens=visual_tokens, counts=counts,
                         media_valid=counts.bool()[:, None], attn=None, diversity_loss=None)
            offset = torch.zeros_like(counts)
        elif pixel_values is not None and has_markers:
            state = self._build_media(input_ids, pixel_values, question_mask, attention_mask, labels)
            offset = torch.zeros_like(state["counts"])
        elif is_decode_step and self._media_state is not None:
            state = self._media_state
            offset = state["counts"]
        else:
            if pixel_values is not None and pixel_values.shape[0] > 0 and not is_decode_step:
                raise ValueError(
                    f"Got {pixel_values.shape[0]} image(s) but no <image> marker in "
                    "input_ids, so they would be silently ignored. Each image needs "
                    "exactly one <image> marker."
                )
            # A fresh sequence with no images: drop any media left over from a
            # previous call so a later decode step cannot pick up stale state.
            if not is_decode_step:
                self._media_state = None
            state = self._empty_media(input_ids)
            offset = state["counts"]

        # text_time[b, t] = number of <image> markers at or before position t.
        if not verified_single_image:
            text_time = offset.unsqueeze(1) + (input_ids == self.image_token_id).cumsum(dim=1)

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if self.config.connector_type == "mlp":
            if has_markers:
                if not verified_single_image and not (state["counts"] == 1).all():
                    raise ValueError("MLP alignment expects one image per example")
                inputs_embeds, attention_mask, position_ids, labels = insert_visual_tokens(
                    input_ids == self.image_token_id, inputs_embeds, state["media_tokens"],
                    attention_mask, position_ids, labels,
                )

        if self.media_marker_delta is not None:
            # Multiply by a 0/1 mask rather than indexing, so the parameter
            # still takes part in the graph on text-only batches (a missing
            # gradient would desynchronise DDP's reducer).
            marker = (input_ids == self.image_token_id).unsqueeze(-1)
            inputs_embeds = inputs_embeds + marker.to(
                inputs_embeds.dtype
            ) * self.media_marker_delta.to(inputs_embeds.dtype)

        self._media_state = None
        try:
            if self.config.connector_type == "gated":
                condition_layers(
                    self.language_model, state["media"].to(inputs_embeds.dtype), text_time,
                    state["media_valid"], state.get("media_bias"),
                )
            outputs = self.language_model(
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                labels=labels,
                **kwargs,
            )
        finally:
            clear_layer_conditioning(self.language_model)
        if not verified_single_image and (has_markers or is_decode_step) and (
                getattr(outputs, "cache", None) is not None or (
                    self.language_model.config.model_type != "nemotron_h"
                    and self.config.llm_model_name != LLM_NAMES[QWEN4B])):
            self._media_state = state

        return TextAwareOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            cache=getattr(outputs, "cache", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            image_hidden_states=state["media_tokens"],
            diversity_loss=state["diversity_loss"],
            spatial_kl=state.get("spatial_kl"),
            foveal_maps=state["attn"],
            patch_indices=state.get("patch_indices"),
        )

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        # Force a DynamicCache: a static/compiled cache inside generate() is
        # incompatible with per-step media conditioning. With use_cache=False
        # leave it unset, or generate() trims input_ids as if filling a cache.
        if generation_config.use_cache is False or model_kwargs.get("cache") is not None:
            return
        model_kwargs["cache"] = DynamicCache(config=self.config.get_text_config(decoder=True))

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        """Generate text, resetting any media cached by a previous call."""
        if kwargs.pop("verified_single_image", False) is not False:
            raise ValueError("Fixed caption batches cannot be used for generation")
        # A decoded image marker would request a nonexistent extra image
        # on the next uncached replay. Reserve this token for prompt inputs.
        if self._image_token_id is not None and self.language_model.config.model_type != "nemotron_h":
            generation = kwargs.get("generation_config") or self.generation_config
            suppressed = kwargs.get("suppress_tokens", generation.suppress_tokens) or []
            kwargs["suppress_tokens"] = sorted({*suppressed, self.image_token_id})
        if self.config.connector_type == "mlp":
            # Generation tracks text IDs only. Replay the expanded visual prefix
            # so cache offsets never silently count a single marker as K sites.
            kwargs["use_cache"] = False
        self._media_state = None
        clear_layer_conditioning(self.language_model)
        try:
            return super().generate(*args, **kwargs)
        finally:
            self._media_state = None
            clear_layer_conditioning(self.language_model)

    def prepare_inputs_for_generation(self, input_ids, cache=None, pixel_values=None, **kwargs):
        """Prepare model inputs for autoregressive generation.

        ``input_ids`` are always forwarded (the marker positions are needed to
        build ``text_time``); pixel values are only needed on the first step,
        after which the resampled media stay cached on the model.
        """
        if kwargs.pop("verified_single_image", False) is not False:
            raise ValueError("Fixed caption batches cannot be used for generation")
        visual_tokens = kwargs.pop("visual_tokens", None)
        question_mask = kwargs.pop("question_mask", None)
        kwargs.pop("inputs_embeds", None)
        model_inputs = self.language_model.prepare_inputs_for_generation(
            input_ids, cache=cache, **kwargs
        )
        model_inputs.pop("inputs_embeds", None)
        if cache is None or model_inputs.get("input_ids") is None:
            model_inputs["input_ids"] = input_ids

        if self._past_length(cache) == 0:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["visual_tokens"] = visual_tokens
            if question_mask is not None:
                # Uncached generation replays the prompt plus generated tokens.
                extra = input_ids.shape[1] - question_mask.shape[1]
                if extra < 0:
                    raise ValueError("question_mask is longer than the prompt")
                model_inputs["question_mask"] = torch.nn.functional.pad(question_mask, (0, extra))

        return model_inputs

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def gate_values(self) -> dict[str, float]:
        """Current ``tanh`` gate magnitudes, one entry per xattn block.

        Values start at exactly 0 (the model is then equivalent to the frozen
        text-only LLM) and grow as the model learns to use vision.
        """
        values = {}
        for layer_idx, block in zip(self.xattn_layer_indices, self.xattn_blocks):
            values[f"gates/attn_layer_{layer_idx}"] = block.attn_gate.tanh().abs().item()
            values[f"gates/ff_layer_{layer_idx}"] = block.ff_gate.tanh().abs().item()
        return values


__all__ = [
    "FlamingoLayer",
    "SigLIPVisionEncoder",
    "TextAwareForConditionalGeneration",
    "TextAwareOutput",
]
