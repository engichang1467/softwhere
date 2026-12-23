"""Unscaled caption losses for the question-aware LookWhere MLP pilot."""

import torch
from torch.nn import functional as F


def _row_ce(logits, labels, marker, k):
    """Use the native causal shift after replacing each marker with K ignored tokens."""
    batch, length = labels.shape
    expanded = length + k - 1
    if logits.ndim != 3 or logits.shape[:2] != (batch, expanded):
        raise ValueError("Expected full logits after MLP image insertion")

    # Same source indices as model.insert_visual_tokens. Every visual position
    # gathers the (ignored) marker. Shift targets, never slice/copy the vocab axis.
    pos = torch.arange(expanded, device=labels.device)[None, :]
    start = marker.long().argmax(1, keepdim=True)
    source = pos - (pos - start).clamp(0, k - 1)
    targets = labels.masked_fill(marker, -100).gather(1, source)
    shifted = F.pad(targets, (0, 1), value=-100)[:, 1:].contiguous()
    token_loss = F.cross_entropy(
        logits.float().flatten(0, 1), shifted.flatten(), ignore_index=-100, reduction="none"
    ).view(batch, expanded)
    # The pilot preflight requires a nonempty answer on every row. As in B1,
    # an empty row must never silently contribute a zero training loss.
    return (token_loss.sum(1) / shifted.ne(-100).sum(1)).mean()


def loss_terms(model, batch, *, batch_per_rank: int, fixed_media: bool = False):
    """Return mean CE, spatial KL, diversity and ordered sites for one local batch.

    Use the #59 fixed collator and pilot validation, inside the caller's autocast
    context. Labels ignore prompts and padding. The caller applies the objective
    coefficients (1, 1, 0) and divides by the accumulation count exactly once.
    """
    raw = getattr(model, "module", model)
    if raw.config.connector_type != "mlp" or raw.config.selection_mode != "question_aware":
        raise ValueError("Expected question-aware MLP arm C")
    ids, labels = batch["input_ids"], batch["labels"]
    if (type(batch_per_rank) is not int or batch_per_rank not in (1, 2, 4, 8)
            or ids.ndim != 2 or ids.shape[0] != batch_per_rank
            or any(batch[key].shape != ids.shape for key in ("labels", "attention_mask", "question_mask"))
            or batch["pixel_values"].shape[0] != batch_per_rank):
        raise ValueError("Expected a complete, aligned caption batch for this rank")

    if type(fixed_media) is not bool:
        raise ValueError("Expected a boolean fixed-media option")
    extra = {"verified_single_image": True} if fixed_media else {}
    if batch_per_rank == 1:
        out = model(**batch, use_cache=False, **extra)
        ce = out.loss.float()
    else:
        # Keep DDP's forward hooks. Suppress only the decoder's pooled token CE.
        # _pool_questions normally applies this label exclusion itself.
        inputs = dict(batch)
        inputs["labels"] = None
        inputs["question_mask"] = batch["question_mask"].bool() & labels.eq(-100)
        out = model(**inputs, use_cache=False, **extra)
        ce = _row_ce(out.logits, labels, ids.eq(raw.image_token_id), raw.num_media_tokens)
    # spatial_scores already uses batchmean. The number of map pairs per row
    # in the diversity diagnostic is constant, so both are already row means.
    return ce, out.spatial_kl.float(), out.diversity_loss.float(), out.patch_indices
