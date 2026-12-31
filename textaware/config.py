"""Model config for the TextAware Flamingo VLM (Qwen3 by default, optional Tiny Aya).

Merges expedition-tayavision's ``TinyAyaVisionConfig`` and
``TinyAyaFlamingoConfig`` and keeps only the fields the Flamingo path reads.
The LLaVA connector and MoonViT fields are dropped.
"""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import CONFIG_MAPPING, PretrainedConfig

DEFAULT_LLM = "qwen3"
QWEN3_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
QWEN4B = "qwen3-4b-instruct-2507"
QWEN4B_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
QWEN4B_MARKER = 151669
QWEN4B_TEMPLATE_SHA256 = "64f85b198065d0fba2a81f37e10ed68161ce2c19a754c7100e67e0ca2ee9c326"
NEMOTRON = "nemotron3-nano-30b-a3b-bf16"
NEMOTRON_REVISION = "bf77c3174f68ad409e1c2aa60daeb46e32d1c606"
LLM_NAMES = {
    DEFAULT_LLM: "Qwen/Qwen3-1.7B",
    QWEN4B: "Qwen/Qwen3-4B-Instruct-2507",
    NEMOTRON: "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "base": "CohereLabs/tiny-aya-base",
    "global": "CohereLabs/tiny-aya-global",
}


REFCOCO_LLMS = (DEFAULT_LLM, QWEN4B, NEMOTRON)
REFCOCO_REVISIONS = {
    LLM_NAMES[DEFAULT_LLM]: QWEN3_REVISION,
    LLM_NAMES[QWEN4B]: QWEN4B_REVISION,
    LLM_NAMES[NEMOTRON]: NEMOTRON_REVISION,
}
REFCOCO_STOPS = {
    LLM_NAMES[DEFAULT_LLM]: (151645, 151643),
    LLM_NAMES[QWEN4B]: (151645, 151643),
    LLM_NAMES[NEMOTRON]: (2, 11),
}
NEMOTRON_MARKER = 131072
NEMOTRON_TEMPLATE_SHA256 = "ab7813c3abdd9cb655905a410728b26c7884eca45ddfab8d9f931553485a7862"


NEMOTRON_DTYPE = torch.bfloat16
NEMOTRON_WIDTH = 2688
NEMOTRON_LAYERS = [
    {"M": "linear_attention", "E": "moe", "*": "full_attention"}[kind]
    for kind in "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
]


def reject_retired(name):
    if name in ("qwen35-2b", "Qwen/Qwen3.5-2B", "qwen3_5_text", "qwen3_5"):
        raise ValueError("Unsupported backbone. Use qwen3 or a supported RefCOCO engineering decoder.")


def decoder_identity(config):
    """Keep the unversioned 1.7B payload and the existing per-model checkpoint schemas."""
    if config.llm_model_name == LLM_NAMES[QWEN4B]:
        return dict(llm_model_name=config.llm_model_name, tokenizer=dict(
            name=config.llm_model_name, revision=config.llm_revision, image_token=config.image_token,
            image_token_id=QWEN4B_MARKER, template_sha256=QWEN4B_TEMPLATE_SHA256,
            enable_thinking=False, stop_ids=list(REFCOCO_STOPS[config.llm_model_name]),
        ))
    if config.llm_model_name != LLM_NAMES[NEMOTRON]:
        return {}
    from transformers import __version__
    return dict(llm_model_name=config.llm_model_name,
                code_revision=f"transformers=={__version__}",
                trainable_precision="fp32",
                gated_layout=[dict(index=i, block_type=NEMOTRON_LAYERS[i])
                              for i in range(0, len(NEMOTRON_LAYERS), config.cross_attn_every_n_layers)],
                tokenizer=dict(
                    name=config.llm_model_name, revision=config.llm_revision, image_token=config.image_token,
                    image_token_id=NEMOTRON_MARKER, template_sha256=NEMOTRON_TEMPLATE_SHA256,
                    enable_thinking=False, pad_id=0, stop_ids=list(REFCOCO_STOPS[config.llm_model_name]),
                ))


class TextAwareConfig(PretrainedConfig):
    model_type = "softwhere_textaware"

    def __init__(
        self,
        # --- Frozen vision tower ---
        vision_model_name: str = "google/siglip2-so400m-patch14-384",
        vision_hidden_size: int = 1152,
        image_size: int = 384,
        vision_grid_size: int = 27,
        vision_feature_layer: int | None = -1,
        # --- LLM (frozen) ---
        llm_model_name: str = LLM_NAMES[DEFAULT_LLM],
        llm_hidden_size: int = 2048,
        image_token: str = "<image>",
        image_token_id: int | None = None,
        torch_dtype: str = "bfloat16",
        cache_dir: str | None = None,
        text_config: dict | None = None,
        vision_tower_config: dict | None = None,
        # --- Resampler ---
        selection_mode: str = "image_only",
        resampler_type: str = "softwhere",
        connector_intermediate_size: int = 2048,
        num_foveal_tokens: int | None = None,
        softwhere_variant: str = "v10",
        softwhere_agg: str = "max",
        softwhere_topk_patches: int | None = None,
        softwhere_nms_min_dist: int = 2,
        num_latent_tokens: int = 64,
        perceiver_depth: int = 2,
        # --- Gated cross-attention ---
        cross_attn_every_n_layers: int = 4,
        xattn_num_heads: int = 8,
        xattn_head_dim: int = 64,
        xattn_ff_mult: int = 4,
        only_attend_immediate_media: bool = True,
        train_media_token_embedding: bool = True,
        lookwhere_checkpoint: str | None = None,
        selector_head: str | None = None,
        llm_revision: str | None = None,
        connector_type: str = "gated",
        **kwargs,
    ):
        self.lookwhere_checkpoint = str(lookwhere_checkpoint) if lookwhere_checkpoint else None
        self.selector_head = str(selector_head) if selector_head else None
        if num_foveal_tokens is None:
            num_foveal_tokens = 4 if lookwhere_checkpoint else 8
        if softwhere_topk_patches is None:
            softwhere_topk_patches = 72 if lookwhere_checkpoint else 32
        if lookwhere_checkpoint:
            if Path(lookwhere_checkpoint).name != "lookwhere_dinov2.pt" or resampler_type != "softwhere":
                raise ValueError("Sparse vision requires lookwhere_dinov2.pt and the SoftWhere resampler")
            if (num_foveal_tokens < 1 or not 1 <= softwhere_topk_patches <= 37**2
                    or softwhere_topk_patches % num_foveal_tokens):
                raise ValueError("Sparse budget must fit the grid and split evenly across maps")
            vision_model_name = "vit_base_patch14_reg4_dinov2.lvd142m"
            vision_hidden_size, image_size, vision_grid_size = 768, 518, 37
            vision_tower_config = None
        elif selector_head:
            raise ValueError("selector_head requires a LookWhere checkpoint")
        self.vision_model_name = vision_model_name
        self.vision_hidden_size = vision_hidden_size
        self.image_size = image_size
        self.vision_grid_size = vision_grid_size
        self.vision_feature_layer = vision_feature_layer
        reject_retired(llm_model_name)
        if text_config:
            reject_retired(text_config.get("model_type"))
        if llm_model_name == LLM_NAMES[NEMOTRON]:
            if (llm_revision not in (None, NEMOTRON_REVISION) or image_token != "<image>"
                    or kwargs.get("trainable_precision", "fp32") != "fp32"):
                raise ValueError("Expected pinned Nemotron revision, image marker and FP32 masters")
            kwargs["trainable_precision"] = "fp32"
        self.llm_model_name = llm_model_name
        if llm_revision is None:
            llm_revision = REFCOCO_REVISIONS.get(llm_model_name)
        if llm_model_name == LLM_NAMES[QWEN4B] and (llm_revision != QWEN4B_REVISION or image_token != "<image>"):
            raise ValueError("Expected pinned Qwen3-4B-Instruct-2507 revision and <image> marker")
        self.llm_revision = llm_revision
        self.llm_hidden_size = text_config["hidden_size"] if text_config else llm_hidden_size
        self.image_token = image_token
        self.image_token_id = image_token_id
        self.cache_dir = cache_dir or None
        self.text_config = text_config
        self.vision_tower_config = vision_tower_config
        if selection_mode not in ("image_only", "question_aware"):
            raise ValueError(f"Unknown selection_mode: {selection_mode}")
        if selection_mode == "question_aware" and resampler_type != "softwhere":
            raise ValueError("question_aware selection requires the SoftWhere resampler")
        if connector_type not in ("mlp", "gated"):
            raise ValueError("Expected mlp or gated connector")
        if connector_type == "mlp" and not lookwhere_checkpoint:
            raise ValueError("The MLP connector requires sparse LookWhere features")
        self.connector_type = connector_type
        self.selection_mode = selection_mode
        self.resampler_type = resampler_type
        self.connector_intermediate_size = connector_intermediate_size
        self.num_foveal_tokens = num_foveal_tokens
        self.softwhere_variant = softwhere_variant
        self.softwhere_agg = softwhere_agg
        self.softwhere_topk_patches = softwhere_topk_patches
        self.softwhere_nms_min_dist = softwhere_nms_min_dist
        self.num_latent_tokens = num_latent_tokens
        self.perceiver_depth = perceiver_depth
        self.cross_attn_every_n_layers = cross_attn_every_n_layers
        self.xattn_num_heads = xattn_num_heads
        self.xattn_head_dim = xattn_head_dim
        self.xattn_ff_mult = xattn_ff_mult
        self.only_attend_immediate_media = only_attend_immediate_media
        self.train_media_token_embedding = train_media_token_embedding and connector_type == "gated"
        self._text_config_obj = None
        super().__init__(torch_dtype=torch_dtype, **kwargs)

    @property
    def num_media_tokens(self) -> int:
        if self.lookwhere_checkpoint:
            return self.softwhere_topk_patches
        if self.resampler_type == "softwhere":
            return self.num_foveal_tokens + self.softwhere_topk_patches
        return self.num_latent_tokens

    def get_text_config(self, decoder: bool = False, **kwargs) -> PretrainedConfig:
        """The LLM's own config object, needed by generate() and DynamicCache."""
        if not isinstance(self._text_config_obj, PretrainedConfig) and self.text_config:
            cls = CONFIG_MAPPING[self.text_config["model_type"]]
            self._text_config_obj = cls.from_dict(self.text_config)
        if isinstance(self._text_config_obj, PretrainedConfig):
            return self._text_config_obj
        return self

    def to_dict(self):
        output = super().to_dict()
        output.pop("_text_config_obj", None)
        return output
