"""Frozen LookWhere vision and the trainable sparse TextAware selector."""

import torch
from torch import nn
from torch.nn import functional as F

from device_utils import load_state_dict_cpu
from modeling import LookWhereDownstream, TokenLearnerSelectorHead
from patch_selection import select_per_map_nms_native
from softwhere_experiment_utils import DEFAULT_HIGH_RES
from stage2_model import _keep_gate
from textaware.resampler import pairwise_overlap


def student_head(config, selector):
    return TokenLearnerSelectorHead(
        dim=selector.model.embed_dim, num_tokens=config.num_foveal_tokens, variant=config.softwhere_variant,
        agg=config.softwhere_agg, sr_mode="conv", sr_ratio=selector.resolution_multiplier,
    )


def spatial_scores(head, tokens, target, grid):
    """The identical FP32 map objective for distillation and answer tuning."""
    # Match Stage2Model.maps at the full resolution: resize logits before softplus.
    raw = head(tokens, return_sr_logits=True)
    logits = F.interpolate(raw, size=(grid, grid), mode="bilinear", align_corners=False)
    maps = (F.softplus(logits) + 1e-6).flatten(2)
    scores = head._aggregate(maps).squeeze(1)
    spatial_kl = F.kl_div(
        F.log_softmax(scores, dim=-1), F.softmax(target, dim=-1),
        reduction="batchmean",
    )
    return maps, scores, spatial_kl


class FrozenLookWhere(LookWhereDownstream):
    """One shared low-resolution teacher and one frozen sparse extractor."""

    def __init__(self, config):
        super().__init__(config.lookwhere_checkpoint, DEFAULT_HIGH_RES, num_classes=0,
                         k=config.softwhere_topk_patches, is_cls=False, device=torch.empty(0).device)
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)


class SparseResampler(nn.Module):
    """Select on the 11x11 grid, then extract exactly K sites at their original positions."""

    def __init__(self, config, encoder):
        super().__init__()
        self.num_media_tokens = config.softwhere_topk_patches
        self.grid = encoder.high_res_grid_size
        self.distance = config.softwhere_nms_min_dist
        width = encoder.selector.model.embed_dim
        self.head = student_head(config, encoder.selector)
        if config.selector_head and not encoder.selector.model.pos_embed.is_meta:
            self.head.load_state_dict(load_state_dict_cpu(config.selector_head))
        if config.connector_type == "mlp":
            from transformers import LlavaConfig
            from transformers.models.llava.modeling_llava import LlavaMultiModalProjector

            projector_config = LlavaConfig(
                vision_config={"model_type": "clip_vision_model", "hidden_size": width,
                               "num_attention_heads": encoder.extractor.model.blocks[0].attn.num_heads},
                text_config=dict(config.text_config),
            )
            self.project = LlavaMultiModalProjector(projector_config)
        else:
            self.project = nn.Linear(width, config.llm_hidden_size)
        self.question_projection = None
        if config.selection_mode == "question_aware":
            # Keep the decoder RNG stream identical in B and D, and initialize
            # the question path identically in C and D regardless of connector.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x5151)
                self.question_projection = nn.Linear(config.llm_hidden_size, width, bias=False)

    def selection_maps(self, images, encoder, question=None):
        """Return the unconditioned prefix and differentiable maps, before budget allocation."""
        with torch.autocast(images.device.type, enabled=False):
            with torch.no_grad():
                teacher = encoder.selector(images.float(), fp32_resize=True)
            tokens = teacher["patch_tokens"]
            if self.question_projection is not None:
                if question is None or question.shape != (len(images), self.question_projection.in_features):
                    raise ValueError("Expected one pooled question per image")
                context = self.question_projection(F.layer_norm(question.float(), (question.size(-1),)))
                tokens = tokens + context[:, None]

            maps, scores, spatial_kl = spatial_scores(self.head, tokens, teacher["selector_map"], self.grid)
        return teacher["prefix_tokens"], maps, scores, spatial_kl

    def select(self, maps, budget):
        return select_per_map_nms_native(maps.detach(), budget, self.grid, self.distance)

    def extract_sites(self, images, encoder, prefix, ids, gate=None):
        """Recompute the transformer sequence with the supplied ordered original sites."""
        patches = encoder.extractor(images.float(), prefix, ids, keep_gate=gate, return_sparse=True)
        return self.project(patches)

    def forward(self, images, encoder, question=None):
        prefix, maps, scores, spatial_kl = self.selection_maps(images, encoder, question)
        with torch.autocast(images.device.type, enabled=False):
            ids = self.select(maps, self.num_media_tokens)
            gate = _keep_gate(scores, ids)

        # Frozen parameters still allow answer gradients through the keep gate.
        return {
            "media_tokens": self.extract_sites(images, encoder, prefix, ids, gate),
            "attn": maps,
            "patch_indices": ids,
            "spatial_kl": spatial_kl,
            "diversity_loss": pairwise_overlap(maps),
        }
