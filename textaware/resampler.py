"""SoftWhere multi-foveal resampler for Flamingo-style conditioning.

Flamingo compresses the frozen vision grid with a Perceiver Resampler of
learned latent queries. SoftWhere replaces those latents with ``S`` learned
foveae: TokenLearner emits S soft spatial maps over the grid, each map pools
one visual token, and a diversity penalty keeps the maps apart.

On top of the S soft tokens the resampler forwards ``K`` raw patch tokens
chosen by per-map top-k with spatial NMS (``patch_selection``). Selection is
discrete, so the kept patches carry a straight-through gate derived from the
foveal maps. That gate lets the language-modelling loss train the selector.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import textaware  # noqa: F401  (puts lookwhere/ on sys.path)
from patch_selection import select_per_map_nms_native


class TokenLearnerV10(nn.Module):
    """Four 3x3 convs + sigmoid over a square grid, returning ``(B, S, N)`` maps.

    Sigmoid gating (not a spatial softmax) keeps the maps blobby and distinct,
    which makes them usable as foveae.
    """

    def __init__(self, in_channels: int, num_tokens: int):
        super().__init__()
        self.num_tokens = num_tokens
        self.norm = nn.LayerNorm(in_channels)
        channels = [in_channels] + [num_tokens] * 4
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, kernel_size=3, padding=1, bias=False)
            for a, b in zip(channels, channels[1:])
        )

    def forward(self, x: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        b, n, c = x.shape
        attn = self.norm(x).transpose(1, 2).reshape(b, c, *grid_hw)
        for i, conv in enumerate(self.convs):
            attn = conv(attn)
            if i < len(self.convs) - 1:
                attn = F.gelu(attn, approximate="tanh")
        return torch.sigmoid(attn).reshape(b, self.num_tokens, n)


class TokenLearnerV11(nn.Module):
    """MLP + softmax over space. Grid-free, so it accepts any token count."""

    def __init__(self, in_channels: int, num_tokens: int, bottleneck_dim: int = 64):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.fc1 = nn.Linear(in_channels, bottleneck_dim)
        self.fc2 = nn.Linear(bottleneck_dim, num_tokens)

    def forward(self, x: torch.Tensor, grid_hw: tuple[int, int] | None = None) -> torch.Tensor:
        h = F.gelu(self.fc1(self.norm(x)), approximate="tanh")
        return F.softmax(self.fc2(h).transpose(-1, -2), dim=-1)


def pairwise_overlap(attn: torch.Tensor) -> torch.Tensor:
    """Mean off-diagonal histogram intersection of ``(B, S, N)`` maps.

    0 means disjoint foveae and 1 means identical ones. Differentiable, so it
    doubles as the diversity loss.
    """
    s = attn.shape[1]
    if s < 2:
        return attn.new_zeros(())
    p = attn / (attn.sum(dim=-1, keepdim=True) + 1e-8)
    inter = torch.minimum(p.unsqueeze(2), p.unsqueeze(1)).sum(-1)
    eye = torch.eye(s, device=attn.device, dtype=torch.bool)
    return inter.masked_select(~eye).mean()


class SoftWhereResampler(nn.Module):
    """Frozen vision grid -> ``S`` foveal tokens + ``K`` NMS-selected patches.

    SigLIP defaults (S=8, K=32)::

        (B, 729, 1152) -> TokenLearner (B, 8, 729) maps
          -> pooled foveal tokens (B, 8, 1152) + kept patches (B, 32, 1152)
          -> SwiGLU projection (B, 40, D_llm) media tokens
    """

    def __init__(self, config):
        super().__init__()
        self.num_foveal_tokens = config.num_foveal_tokens
        self.variant = config.softwhere_variant
        self.agg = config.softwhere_agg
        self.topk_patches = config.softwhere_topk_patches
        self.nms_min_dist = config.softwhere_nms_min_dist
        self.grid_size = config.vision_grid_size

        if self.variant not in ("v10", "v11"):
            raise ValueError(f"softwhere_variant must be 'v10' or 'v11', got '{self.variant}'")
        if self.agg not in ("max", "mean", "logsumexp"):
            raise ValueError(
                f"softwhere_agg must be 'max', 'mean' or 'logsumexp', got '{self.agg}'"
            )

        tl_cls = TokenLearnerV10 if self.variant == "v10" else TokenLearnerV11
        self.token_learner = tl_cls(config.vision_hidden_size, self.num_foveal_tokens)
        self.norm_media = nn.LayerNorm(config.vision_hidden_size)
        self.linear_1 = nn.Linear(config.vision_hidden_size, config.connector_intermediate_size)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(config.connector_intermediate_size // 2, config.llm_hidden_size)

        self.question_projection = None
        if getattr(config, "selection_mode", "image_only") == "question_aware":
            self.question_projection = nn.Linear(config.llm_hidden_size, config.vision_hidden_size, bias=False)

    @property
    def num_media_tokens(self) -> int:
        return self.num_foveal_tokens + self.topk_patches

    def _aggregate(self, attn: torch.Tensor) -> torch.Tensor:
        if self.agg == "max":
            return attn.amax(dim=1)
        if self.agg == "mean":
            return attn.mean(dim=1)
        return torch.logsumexp(attn, dim=1)

    def _infer_grid(self, num_patches: int) -> int:
        if self.grid_size and self.grid_size**2 == num_patches:
            return self.grid_size
        side = math.isqrt(num_patches)
        if side * side != num_patches:
            raise ValueError(
                f"SoftWhere needs a square patch grid for the v10 selector and NMS, got "
                f"{num_patches} patches. Use softwhere_variant='v11' with "
                "softwhere_topk_patches=0 for non-square encoders."
            )
        return side

    def _project(self, tokens: torch.Tensor) -> torch.Tensor:
        x, gate = self.linear_1(self.norm_media(tokens)).chunk(2, dim=-1)
        return self.linear_2(self.act(gate) * x)

    def forward(
        self, vision_features: torch.Tensor, question: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Returns ``media_tokens`` (B, S+K, D_llm), ``media_bias`` (B, S+K) or
        None, ``attn`` (B, S, N), scalar ``diversity_loss`` and
        ``patch_indices`` (B, K) or None."""
        b, n, _ = vision_features.shape
        grid = None
        if self.variant == "v10" or self.topk_patches > 0:
            grid = self._infer_grid(n)

        # Condition only the scorer. Pool and gather from the original features
        # so the question cannot bypass selection through the visual values.
        scoring_features = vision_features
        if self.question_projection is not None:
            if question is None or question.shape != (b, self.question_projection.in_features):
                raise ValueError("Expected one pooled question per image")
            # Frozen LM embedding scales can be tiny relative to normalized vision features.
            question = F.layer_norm(question, (question.shape[-1],))
            context = self.question_projection(question.to(self.question_projection.weight.dtype))
            scoring_features = vision_features + context.unsqueeze(1)
        attn = self.token_learner(scoring_features, None if grid is None else (grid, grid))

        # Averaging (not SoftWhere's sum pooling) keeps token norms in the
        # range the frozen LLM's cross-attention expects.
        weights = attn / (attn.sum(dim=-1, keepdim=True) + 1e-6)
        tokens = torch.einsum("bsn,bnd->bsd", weights, vision_features)

        patch_indices = None
        media_bias = None
        if self.topk_patches > 0:
            patch_indices = select_per_map_nms_native(
                attn.detach(), self.topk_patches, grid, self.nms_min_dist
            ).sort(dim=-1).values
            rows = torch.arange(b, device=vision_features.device).unsqueeze(1)
            tokens = torch.cat([tokens, vision_features[rows, patch_indices]], dim=1)

            # Straight-through keep-gate as an additive bias on the
            # cross-attention logits. A multiplicative gate on the token would
            # be absorbed exactly by the scale-invariant LayerNorms downstream,
            # leaving the selector with no gradient. log(gate) on the logits
            # scales the patch's share of attention mass instead. softplus
            # keeps the gate positive for every aggregation, and subtracting
            # the detached copy makes the forward bias exactly 0.0.
            log_gate = torch.log(F.softplus(self._aggregate(attn)[rows, patch_indices]) + 1e-6)
            patch_bias = log_gate - log_gate.detach()
            media_bias = torch.cat(
                [patch_bias.new_zeros(b, self.num_foveal_tokens), patch_bias], dim=1
            )

        return {
            "media_tokens": self._project(tokens),
            "media_bias": media_bias,
            "attn": attn,
            "diversity_loss": pairwise_overlap(attn),
            "patch_indices": patch_indices,
        }
