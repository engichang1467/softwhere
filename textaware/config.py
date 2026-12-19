"""Model config for the TextAware Flamingo VLM (SigLIP2 tower + Tiny Aya LLM).

Merges expedition-tayavision's ``TinyAyaVisionConfig`` and
``TinyAyaFlamingoConfig`` and keeps only the fields the Flamingo path reads.
The LLaVA connector and MoonViT fields are dropped.
"""

from __future__ import annotations

from transformers import CONFIG_MAPPING, PretrainedConfig

LLM_NAMES = {
    "base": "CohereLabs/tiny-aya-base",
    "global": "CohereLabs/tiny-aya-global",
}


class TextAwareConfig(PretrainedConfig):
    model_type = "softwhere_textaware"

    def __init__(
        self,
        # --- Vision tower (frozen SigLIP2) ---
        vision_model_name: str = "google/siglip2-so400m-patch14-384",
        vision_hidden_size: int = 1152,
        image_size: int = 384,
        vision_grid_size: int = 27,
        vision_feature_layer: int | None = -1,
        # --- LLM (frozen) ---
        llm_model_name: str = LLM_NAMES["global"],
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
        num_foveal_tokens: int = 8,
        softwhere_variant: str = "v10",
        softwhere_agg: str = "max",
        softwhere_topk_patches: int = 32,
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
        **kwargs,
    ):
        self.vision_model_name = vision_model_name
        self.vision_hidden_size = vision_hidden_size
        self.image_size = image_size
        self.vision_grid_size = vision_grid_size
        self.vision_feature_layer = vision_feature_layer
        self.llm_model_name = llm_model_name
        self.llm_hidden_size = llm_hidden_size
        self.image_token = image_token
        self.image_token_id = image_token_id
        self.cache_dir = cache_dir or None
        self.text_config = text_config
        self.vision_tower_config = vision_tower_config
        if selection_mode not in ("image_only", "question_aware"):
            raise ValueError(f"Unknown selection_mode: {selection_mode}")
        if selection_mode == "question_aware" and resampler_type != "softwhere":
            raise ValueError("question_aware selection requires the SoftWhere resampler")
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
        self.train_media_token_embedding = train_media_token_embedding
        self._text_config_obj = None
        super().__init__(torch_dtype=torch_dtype, **kwargs)

    @property
    def num_media_tokens(self) -> int:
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
