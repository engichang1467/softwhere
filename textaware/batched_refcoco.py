"""Private, fixed-shape RefCOCO replay of a frozen TextAware Qwen3.

The caller supplies the projected visual sequences and the surrounding AMP
context. Run one condition and K per batch. Compare tokens against scalar
generate on the target backend before combining measurements across paths.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F
from transformers import StaticCache

from textaware.flamingo import clear_layer_conditioning, condition_layers
from textaware.model import insert_visual_tokens


LIMIT = 24


def _generation(model, vocab):
    """Mirror the pilot's greedy policy. Reject other logits processors."""
    cfg = model.generation_config
    for name in ("forced_bos_token_id", "forced_eos_token_id"):
        if getattr(cfg, name, None) is not None:
            raise ValueError(f"Unsupported generation option {name}")
    for name in ("sequence_bias", "bad_words_ids", "begin_suppress_tokens",
                 "exponential_decay_length_penalty", "stop_strings",
                 "watermarking_config", "min_length", "min_new_tokens", "remove_invalid_values",
                 "no_repeat_ngram_size", "encoder_no_repeat_ngram_size", "max_time"):
        if getattr(cfg, name, None):
            raise ValueError(f"Unsupported generation option {name}")
    for name in ("repetition_penalty", "encoder_repetition_penalty", "guidance_scale",
                 "num_beams", "num_return_sequences"):
        if getattr(cfg, name, None) not in (None, 1):
            raise ValueError(f"Unsupported generation option {name}")
    eos = cfg.eos_token_id
    stops = [] if eos is None else [eos] if type(eos) is int else list(eos)
    suppressed = [model.image_token_id, *(cfg.suppress_tokens or [])]
    if (any(type(i) is not int or not 0 <= i < vocab for i in stops + suppressed)
            or len(set(suppressed)) >= vocab):
        raise ValueError("Invalid generation token IDs")
    return set(stops), sorted(set(suppressed))


def _pack(model, tokenizer, prompts, visual, targets, foils, width, *, marker_only=False):
    """Validate unpadded CPU inputs before a fixed-width transfer. Never truncate."""
    batch = len(prompts)
    if model.training or model.language_model.training:
        raise ValueError("Batched replay requires eval mode")
    cfg = model.language_model.config
    if (cfg.model_type != "qwen3" or set(cfg.layer_types) != {"full_attention"}
            or cfg._attn_implementation not in ("eager", "sdpa")
            or model.config.connector_type not in ("mlp", "gated")):
        raise ValueError("Expected full-attention Qwen3 with eager or SDPA attention")
    if (not batch or len(targets) != batch or len(foils) != batch
            or type(width) is not int or width <= 0):
        raise ValueError("Expected aligned, nonempty prompts, targets and foils")
    table = model.get_input_embeddings().weight
    device = table.device
    vocab = table.shape[0]
    pad = tokenizer.pad_token_id
    if type(pad) is not int or pad == model.image_token_id or not 0 <= pad < vocab:
        raise ValueError("Invalid text padding ID")
    if type(marker_only) is not bool or (marker_only and (
            visual is not None or model.config.connector_type != "gated")):
        raise ValueError("marker_only requires a gated connector and no visual tokens")
    expected_markers = int(visual is not None or marker_only)
    if visual is not None and (
            visual.ndim != 3 or visual.shape[0] != batch or visual.shape[1] not in (16, 32, 72)
            or visual.shape[2] != table.shape[1] or visual.device != device or not visual.is_floating_point()):
        raise ValueError("Expected [B,K,H] projected media at a supported budget")
    extra = visual.size(1)-1 if visual is not None and model.config.connector_type == "mlp" else 0
    if width + extra + LIMIT - 1 > cfg.max_position_embeddings:
        raise ValueError("Prompt width exceeds the decoder context")
    text = torch.full((batch, width), pad, dtype=torch.long)
    mask = torch.zeros_like(text, dtype=torch.bool)
    for row, prompt in enumerate(prompts):
        ids, live = prompt["input_ids"], prompt["attention_mask"]
        if (ids.device.type != "cpu" or live.device.type != "cpu" or ids.ndim != 1
                or ids.dtype != torch.long or live.shape != ids.shape or not 0 < len(ids) <= width
                or not live.eq(1).all() or ids.eq(model.image_token_id).sum() != expected_markers
                or (ids < 0).any() or (ids >= vocab).any()):
            raise ValueError("Invalid unpadded CPU prompt, marker count or prompt width")
        text[row, -len(ids):] = ids
        mask[row, -len(ids):] = True
    # References never enter free generation. Padding is excluded from each sum.
    answers = torch.full((2, batch, LIMIT), pad, dtype=torch.long)
    valid = torch.zeros_like(answers, dtype=torch.bool)
    for side, boxes in enumerate((targets, foils)):
        for row, box in enumerate(boxes):
            ids = tokenizer(box, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
            if (not 0 < len(ids) <= LIMIT or ids.eq(model.image_token_id).any()
                    or (ids < 0).any() or (ids >= vocab).any()):
                raise ValueError("Invalid or overlong reference tokens")
            answers[side, row, :len(ids)] = ids
            valid[side, row, :len(ids)] = True
    stops, suppressed = _generation(model, vocab)
    blocked = torch.zeros(vocab, dtype=torch.bool)
    blocked[suppressed] = True
    return (text.to(device), mask.to(device), answers.to(device), valid.to(device),
            blocked.to(device), stops)


def _prefix(model, ids, live, visual):
    """Mirror TextAware.forward without reading a scalar from the accelerator."""
    text = model.get_input_embeddings()(ids)
    marker = ids.eq(model.image_token_id)
    positions = (live.long().cumsum(-1) - 1).clamp_min(0)
    media = None
    if model.config.connector_type == "mlp":
        if visual is not None:
            text, live, positions, _ = insert_visual_tokens(marker, text, visual, live, positions, None)
    else:
        # Marker time and media validity are independent. The no-media
        # control keeps the marker and FF residual but masks all image slots.
        if visual is None:
            empty = model._empty_media(ids)
            media = empty["media"], empty["media_valid"]
        else:
            media = visual[:, None].to(text.dtype), marker.any(dim=1, keepdim=True)
    if model.media_marker_delta is not None:
        if text.size(1) != marker.size(1):
            raise ValueError("Unexpected marker delta on expanded MLP media")
        text = text + marker.unsqueeze(-1).to(text.dtype) * model.media_marker_delta.to(text.dtype)
    return text, live, positions, media, marker.long().cumsum(-1)


def _mask(allowed, text, lm):
    # Pass the final mask directly. HF's 2-D mask optimization can read a
    # device boolean on every step. SDPA uses True for allowed positions.
    if lm.config._attn_implementation == "eager":
        allowed = text.new_zeros(allowed.shape).masked_fill(~allowed, torch.finfo(text.dtype).min)
    return {"full_attention": allowed}


def _condition(lm, media, time):
    if media is not None:
        tokens, valid = media
        condition_layers(lm, tokens, time, valid)


def _greedy(model, prefix, blocked):
    """One prefill and 23 single-token calls. Each call has a bounded KV shape."""
    text, live, positions, media, time = prefix
    lm = model.language_model
    width = text.size(1)
    span = width + LIMIT - 1
    cache = StaticCache(config=lm.config, max_cache_len=span)
    axis = torch.arange(span, device=text.device)
    keys = axis[None, None, None, :]
    key_live = F.pad(live, (0, LIMIT-1), value=True)[:, None, None, :]
    queries = axis[:width][None, None, :, None]
    # Padded queries attend to themselves only. Real queries cannot see them.
    allowed = ((keys <= queries) & key_live) | (keys == queries)
    _condition(lm, media, time)
    token_pos = positions[:, -1:]
    cursor = axis[width-1]
    tokens = []
    finite = torch.ones((), dtype=torch.bool, device=text.device)
    for step in range(LIMIT):
        if step:
            if step == 1:
                _condition(lm, media, time[:, -1:])
            cursor = cursor + 1
            token_pos = token_pos + 1
            positions = token_pos
            text = model.get_input_embeddings()(tokens[-1])
            allowed = key_live & (keys <= cursor)
        logits = lm(inputs_embeds=text, attention_mask=_mask(allowed, text, lm),
                    position_ids=positions, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
        finite = finite & torch.isfinite(logits).all()
        token = logits.float().masked_fill(blocked, -torch.inf).argmax(-1, keepdim=True)
        tokens.append(token)
    # Keep the loop device-only. Discard post-EOS tokens when rendering.
    return torch.cat(tokens, dim=1), finite


def _scores(model, prefix, answers, valid):
    """Score true and donor boxes under the same recipient. Exclude EOS and padding."""
    text, live, positions, media, time = prefix
    lm = model.language_model
    axis = torch.arange(text.size(1) + LIMIT - 1, device=text.device)
    keys, queries = axis[None, :], axis[:, None]
    key_live = F.pad(live, (0, LIMIT-1), value=True)[:, None, None, :]
    mask = _mask(((keys <= queries) & key_live) | (keys == queries), text, lm)
    offsets = torch.arange(1, LIMIT, device=text.device)
    pos = torch.cat((positions, positions[:, -1:] + offsets), dim=1)
    _condition(lm, media, torch.cat((time, time[:, -1:].expand(-1, LIMIT-1)), dim=1))
    sums = []
    # Bound vocabulary logits to B x 24. Causality hides any right padding.
    for ids, keep in zip(answers.unbind(), valid.unbind(), strict=True):
        inputs = torch.cat((text, model.get_input_embeddings()(ids[:, :-1])), dim=1)
        logits = lm(inputs_embeds=inputs, attention_mask=mask, position_ids=pos,
                    use_cache=False, logits_to_keep=LIMIT).logits
        values = logits.float().log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        sums.append(values.masked_fill(~keep, 0).sum(-1))
        del logits, values
    return torch.stack(sums, dim=1)


@torch.inference_mode()
def decode_and_margin(model, tokenizer, prompts, visual, targets, foils, *, prompt_width=128,
                      marker_only=False):
    """Return one private result per recipient in input order.

    prompts is a list of unpadded CPU refcoco.prompt dicts. visual is one
    projected [B,K,H] tensor on the model device, or None for text only.
    For gated no-media replay, pass visual=None and marker_only=True with
    the original one-marker prompts. Ordinary text-only prompts have none.
    targets and foils are lists of Frame.encode strings. The caller controls
    autocast and pads the last batch with complete valid rows if necessary.
    Positive margin_nats favors the target. Tokens include the first EOS, if
    produced. at_limit counts length 24 even for EOS on the final step.
    Keep tokens and text private. Batch shapes can change floating-point
    reductions, so check token parity and score deviations independently.
    """
    ids, live, answers, valid, blocked, stops = _pack(
        model, tokenizer, prompts, visual, targets, foils, prompt_width, marker_only=marker_only)
    lm = model.language_model
    model._media_state = None
    clear_layer_conditioning(lm)
    try:
        prefix = _prefix(model, ids, live, visual)
        tokens, finite = _greedy(model, prefix, blocked)
        scores = _scores(model, prefix, answers, valid)
    finally:
        clear_layer_conditioning(lm)
        model._media_state = None

    if not finite.cpu():
        raise FloatingPointError("Nonfinite greedy logits")
    results = []
    for row, (true, foil) in zip(tokens.cpu().tolist(), scores.cpu().tolist(), strict=True):
        if not (math.isfinite(true) and math.isfinite(foil)):
            raise FloatingPointError("Nonfinite box score")
        length = next((j+1 for j, token in enumerate(row) if token in stops), LIMIT)
        row = row[:length]
        results.append(dict(tokens=row, text=tokenizer.decode(row, skip_special_tokens=True),
                            at_limit=length == LIMIT, true_logp=true, foil_logp=foil, margin_nats=true-foil))
    return results
