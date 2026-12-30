"""Model config for the TextAware Flamingo VLM (Qwen3 by default, optional Llama and Tiny Aya).

Merges expedition-tayavision's ``TinyAyaVisionConfig`` and
``TinyAyaFlamingoConfig`` and keeps only the fields the Flamingo path reads.
The LLaVA connector and MoonViT fields are dropped.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from transformers import CONFIG_MAPPING, PretrainedConfig

DEFAULT_LLM = "qwen3"
QWEN3_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LLAMA32 = "llama32-3b-instruct"
LLAMA32_REVISION = "0cb88a4f764b7a12671c53f0838cd831a0843b95"
REFCOCO_LLMS = (DEFAULT_LLM, LLAMA32)
LLM_NAMES = {
    DEFAULT_LLM: "Qwen/Qwen3-1.7B",
    LLAMA32: "meta-llama/Llama-3.2-3B-Instruct",
    "base": "CohereLabs/tiny-aya-base",
    "global": "CohereLabs/tiny-aya-global",
}


LLM_REVISIONS = {LLM_NAMES[DEFAULT_LLM]: QWEN3_REVISION, LLM_NAMES[LLAMA32]: LLAMA32_REVISION}
QWEN3_STOPS = (151645, 151643)

LLAMA32_TEMPLATE_SHA256 = "5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4"
# The Llama template otherwise consults the wall clock at every render.
LLAMA_CHAT_OPTIONS = {"date_string": "26 Jul 2024"}


def _llama_tokens(config, tokenizer, generation):
    """Read the pinned tokenizer, setting up its marker and padding before use."""
    from transformers import AutoTokenizer, GenerationConfig

    if config.llm_revision != LLAMA32_REVISION or config.image_token != "<image>":
        raise ValueError("Expected the pinned Llama revision and <image> marker")
    options = dict(revision=config.llm_revision, cache_dir=config.cache_dir)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name, **options)
    if generation is None:
        generation = GenerationConfig.from_pretrained(config.llm_model_name, **options)
    if (not isinstance(tokenizer.chat_template, str)
            or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != LLAMA32_TEMPLATE_SHA256):
        raise ValueError("Unexpected Llama chat template")
    vocab = tokenizer.get_vocab()
    eot = vocab.get("<|eot_id|>")
    stops = generation.eos_token_id
    if isinstance(stops, int):
        stops = [stops]
    if (not stops or eot is None or eot not in stops or tokenizer.eos_token_id != eot
            or any(type(t) is not int or not 0 <= t < len(tokenizer) for t in stops)):
        raise ValueError("Invalid Llama generation stops or missing end-of-turn")
    if tokenizer.pad_token_id is None:
        if generation.pad_token_id is not None:
            tokenizer.pad_token = tokenizer.convert_ids_to_tokens(generation.pad_token_id)
        elif "<|finetune_right_pad_id|>" in vocab:
            tokenizer.pad_token = "<|finetune_right_pad_id|>"
    tokenizer.add_special_tokens({"extra_special_tokens": [config.image_token]}, replace_extra_special_tokens=False)
    marker = tokenizer.convert_tokens_to_ids(config.image_token)
    pad = tokenizer.pad_token_id
    if (pad is None or pad in stops or generation.pad_token_id not in (None, pad)
            or marker in (*stops, pad, tokenizer.bos_token_id) or marker not in tokenizer.all_special_ids
            or tokenizer.encode(config.image_token, add_special_tokens=False) != [marker]):
        raise ValueError("Invalid Llama padding or image marker")
    return dict(name=config.llm_model_name, revision=config.llm_revision,
                template_sha256=LLAMA32_TEMPLATE_SHA256,
                chat_options=dict(LLAMA_CHAT_OPTIONS), image_token=config.image_token, image_token_id=marker,
                bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=pad, eot_token_id=eot, stop_ids=list(stops))


def decoder_identity(config, tokenizer=None, generation=None):
    if config.llm_model_name == LLM_NAMES[LLAMA32]:
        return dict(llm_model_name=config.llm_model_name, tokenizer=_llama_tokens(config, tokenizer, generation))
    return {}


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
        self.llm_model_name = llm_model_name
        if llm_revision is None:
            llm_revision = LLM_REVISIONS.get(llm_model_name)
        if llm_model_name == LLM_NAMES[LLAMA32] and llm_revision != LLAMA32_REVISION:
            raise ValueError("Expected the pinned Llama revision")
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
