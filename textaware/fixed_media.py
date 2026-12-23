"""Single-marker K72 caption training and full-sequence teacher-forced evaluation.

Validate the exact CPU batch immediately before transfer. Do not mutate or
reorder fields between validation and forward. This flag is a trust contract,
not a substitute for the untimed input_sha256 pixel and order checks.
"""
from __future__ import annotations

import numpy as np
import torch

from .config import LLM_NAMES, QWEN3_REVISION
from .step_input import _FIELDS, _WIDTHS, _shape, _token


def validate_single_image(batch, *, pad_token_id: int, image_token_id: int) -> None:
    """Check CPU metadata and text only, before any omission of decoder labels."""
    _shape(batch)
    if not (_token(pad_token_id) and _token(image_token_id) and pad_token_id != image_token_id):
        raise ValueError("Expected distinct integer pad and marker IDs")
    ids, attention, labels, question = (
        batch[k].numpy() for k in ("input_ids", "attention_mask", "labels", "question_mask")
    )
    used = attention == 1
    answer = labels != -100
    marker = ids == image_token_id
    if ((ids < 0).any() or not (used | (attention == 0)).all() or not used[:, 0].all()
            or (used[:, 1:] & ~used[:, :-1]).any() or (ids[~used] != pad_token_id).any()):
        raise ValueError("Expected valid right-padded text")
    if (not answer.any(axis=1).all() or (answer & ~used).any()
            or (answer[:, :-1] & used[:, 1:] & ~answer[:, 1:]).any()
            or not np.array_equal(labels[answer], ids[answer])):
        raise ValueError("Expected a supervised answer suffix per row")
    if (not (marker.sum(axis=1) == 1).all() or (marker & (~used | answer)).any()):
        raise ValueError("Expected one image marker in each prompt")
    if ((question.view(np.uint8) > 1).any() or not question.any(axis=1).all()
            or (question & (marker | ~used | answer)).any()):
        raise ValueError("Expected prompt-only question masks")


def single_image_media(model, input_ids, pixel_values, attention_mask, question_mask, labels):
    """Keep the ordinary Qwen expansion and loss. Never read a device scalar here."""
    cfg = model.config
    if (cfg.connector_type != "mlp" or cfg.selection_mode != "question_aware"
            or not cfg.lookwhere_checkpoint or cfg.llm_model_name != LLM_NAMES["qwen3"]
            or cfg.llm_revision != QWEN3_REVISION or model.language_model.config.model_type != "qwen3"
            or cfg.num_foveal_tokens != 4 or model.num_media_tokens != 72
            or model.resampler.distance != 2 or model.resampler.grid != 37
            or model.media_marker_delta is not None or model.get_input_embeddings().weight.requires_grad):
        raise ValueError("Expected fixed K72 question-aware Qwen3 MLP caption forward")
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or input_ids.size(0) not in _WIDTHS:
        raise ValueError("Expected a registered local batch size")
    batch = dict(input_ids=input_ids, attention_mask=attention_mask, question_mask=question_mask,
                 pixel_values=pixel_values, labels=labels)
    for key, (dtype, shape) in _FIELDS.items():
        value = batch[key]
        if key == "labels" and value is None:
            continue  # Host validation already excludes all answer tokens from the question.
        if (not isinstance(value, torch.Tensor) or value.device != input_ids.device
                or value.dtype != dtype or value.shape != (len(input_ids), *shape)
                or value.layout != torch.strided or value.requires_grad):
            raise ValueError("Invalid fixed caption tensor metadata")

    # One image per row makes the sample-index gather an identity. Reuse
    # the frozen lookup for the decoder and the native FP32 question mean.
    valid = question_mask & input_ids.ne(model.image_token_id) & attention_mask.bool()
    if labels is not None:
        valid = valid & labels.eq(-100)
    with torch.no_grad():
        text = model.get_input_embeddings()(input_ids)
        pooled = text.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1, dtype=torch.float32)
        question = pooled / valid.sum(dim=1, keepdim=True).clamp_min(1)
    return text, model.get_image_features(pixel_values, question)
