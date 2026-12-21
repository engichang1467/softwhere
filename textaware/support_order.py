"""Frozen K72 support and ordering diagnostic on one private question pair.

Only the projected vectors are rasterized. They retain global extractor context.
A change in the decoder's familiar token order can itself change the scores.
"""

import math

import torch

from textaware import offline
from textaware.localized import normalize, validate_pair


_K = 72


def _same_bits(left, right):
    """Do the bit reinterpretation on the host, including for BF16 signed zeros."""
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.cpu().contiguous().view(torch.uint8),
                            right.cpu().contiguous().view(torch.uint8)))


def _raster(media, sites):
    """Reindex each recipient's projected sequence independently, then undo it."""
    # Small CPU permutation, one device index per token (not per hidden element).
    order = torch.tensor(sites, dtype=torch.long).argsort(dim=1)
    order = (order + torch.arange(2)[:, None] * _K).flatten()

    def take(x, index):
        return x.flatten(0, 1).index_select(0, index.to(x.device)).reshape_as(x)

    raster = take(media, order)
    if not _same_bits(take(raster, order.argsort()), media):
        raise ValueError("Raster permutation changed projected media")
    return raster


@torch.inference_mode()
def evaluate_pair(model, processor, pixels, questions):
    """Score true and paired foil token sums in nats, without EOS or decoding.

    Use the same caller autocast context as offline.evaluate_image. Both rows
    stay in recipient order, even for the swapped layouts and foil references.
    Returns private sites, token counts and five pairs of log likelihoods per row.
    """
    validate_pair(questions)
    if normalize(questions[0]["answer"]) == normalize(questions[1]["answer"]):
        raise ValueError("Distinct paired answers required")
    cfg = model.config
    if (model.training or cfg.selection_mode not in ("image_only", "question_aware")
            or cfg.connector_type != "mlp" or cfg.softwhere_topk_patches != _K
            or cfg.softwhere_nms_min_dist != 2 or cfg.vision_grid_size != 37):
        raise ValueError("Expected the frozen K72 D2 MLP pilot in eval mode")
    if (pixels.shape != (1, 3, 518, 518) or not pixels.is_floating_point()
            or not torch.isfinite(pixels).all().item()):
        raise ValueError("Expected one finite 518-pixel crop")

    tokenizer = processor.tokenizer
    answers = [tokenizer(q["answer"], add_special_tokens=False)["input_ids"] for q in questions]
    forbidden = {*tokenizer.all_special_ids, model.image_token_id, tokenizer.pad_token_id}
    if answers[0] == answers[1] or any(not 1 <= len(a) <= offline.MAX_NEW or forbidden.intersection(a)
                                       for a in answers):
        raise ValueError("Expected distinct nonempty references without special tokens")
    prompts = offline.prepare(processor, questions, pixels.device)
    text = offline.prepare(processor, questions, pixels.device, visual=False)
    if text["input_ids"].eq(model.image_token_id).any().item():
        raise ValueError("Unexpected marker in text-only prompt")

    pair = pixels.repeat(2, 1, 1, 1)
    prefix, maps = offline.selection(model, prompts, pair)
    ids, sites, own = offline.extract(model, pair, prefix, maps, _K)
    if (ids.shape != (2, _K) or own.shape != (2, _K, cfg.llm_hidden_size)
            or not own.is_floating_point() or not torch.isfinite(own).all().item()):
        raise ValueError("Invalid projected media")
    other = model.resampler.extract_sites(pair, model.vision_encoder, prefix, ids.flip(0))
    if not _same_bits(other, own.flip(0)):
        raise ValueError("Recomputed swapped media differ from flipped projections")

    rows = [dict(sites=sites[i], tokens=[len(answers[i]), len(answers[1-i])], scores={})
            for i in range(2)]
    foils = [{"answer": q["answer"]} for q in reversed(questions)]
    for key, media in (("MN", own), ("SN", other), ("MR", _raster(own, sites)),
                       ("SR", _raster(other, sites[::-1])), ("T", None)):
        inputs = text if key == "T" else prompts
        true = offline.score_answers(model, tokenizer, inputs, questions, media)
        foil = offline.score_answers(model, tokenizer, inputs, foils, media)
        for row, (a, n), (b, m) in zip(rows, true, foil, strict=True):
            if [n, m] != row["tokens"] or not all(math.isfinite(x) and x <= 0 for x in (a, b)):
                raise ValueError("Invalid reference length or log probability")
            row["scores"][key] = [a, b]

    if sites[0] == sites[1]:
        for row in rows:
            scores = row["scores"]
            if scores["MN"] != scores["SN"] or scores["MR"] != scores["SR"]:
                raise ValueError("Equal ordered sites produced different scores")
    return rows
