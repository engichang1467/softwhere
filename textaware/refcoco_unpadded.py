"""Opt-in natural-width RefCOCO replay. Group only equal-length prompts.

Native generation preserves #68's uncached forward. Cached generation runs
the existing KV loop without left padding. Neither path pads the two box
scores or shares them between recipients. Both require backend parity checks.
"""

import math

import torch

from textaware import batched_refcoco as fixed
from textaware.evaluate_refcoco import score
from textaware.flamingo import clear_layer_conditioning


def groups(prompts):
    """Return original row indices in first-seen order within each exact length."""
    buckets = {}
    for i, prompt in enumerate(prompts):
        buckets.setdefault(len(prompt["input_ids"]), []).append(i)
    return list(buckets.values())


@torch.inference_mode()
def decode_and_margin(model, tokenizer, prompts, visual, targets, foils, *, prompt_width=128,
                      marker_only=False, cached=False):
    """Same private row schema as batched_refcoco. prompt_width is a ceiling.

    The surrounding autocast scope is supplied by the caller. No access to
    targets or foils for generation. Keep complete prompts even for no-media
    replay. The marker-only control is gated and has no visual sequence.
    """
    n = len(prompts)
    if (not n or len(targets) != n or len(foils) != n or type(cached) is not bool
            or (visual is not None and (visual.ndim != 3 or visual.size(0) != n))
            or type(prompt_width) is not int or prompt_width < 1):
        raise ValueError("Expected aligned nonempty inputs and a positive maximum prompt width")
    buckets = groups(prompts)
    if any(not 0 < len(p["input_ids"]) <= prompt_width for p in prompts):
        raise ValueError("Invalid prompt width")
    generated = [None] * n
    device = model.get_input_embeddings().weight.device
    model._media_state = None
    clear_layer_conditioning(model.language_model)
    try:
        for group in buckets:
            items = [prompts[i] for i in group]
            width = len(items[0]["input_ids"])
            media = None if visual is None else torch.cat([visual[i:i+1] for i in group])
            ids, live, _, _, blocked, stops = fixed._pack(
                model, tokenizer, items, media, [targets[i] for i in group], [foils[i] for i in group],
                width, marker_only=marker_only)
            if cached:
                prefix = fixed._prefix(model, ids, live, media)
                tokens, finite = fixed._greedy(model, prefix, blocked)
                clear_layer_conditioning(model.language_model)
                if not finite.cpu():
                    raise FloatingPointError("Nonfinite greedy logits")
            else:
                # Preserve 2-D text masks, implicit native position preparation,
                # full-prefix attention and the full vocabulary projection.
                inputs = {key: torch.stack([p[key] for p in items]).to(device) for key in items[0]}
                full = model.generate(**inputs, visual_tokens=media, use_cache=False,
                                      do_sample=False, max_new_tokens=fixed.LIMIT)
                tokens = full[:, width:]
            for i, row in zip(group, tokens.cpu().tolist(), strict=True):
                end = next((j+1 for j, token in enumerate(row) if token in stops), len(row))
                if not 1 <= end <= fixed.LIMIT or (end < fixed.LIMIT and row[end-1] not in stops):
                    raise ValueError("Incomplete greedy response")
                generated[i] = row[:end]

        # Score at the original B1 width, with the final answer token in the
        # input and no extra right padding, exactly as in evaluate_refcoco.score.
        results = []
        for i, tokens in enumerate(generated):
            inputs = {key: t[None].to(device) for key, t in prompts[i].items()}
            media = None if visual is None else visual[i:i+1]
            true = score(model, tokenizer, inputs, media, targets[i])
            foil = score(model, tokenizer, inputs, media, foils[i])
            if not math.isfinite(true - foil):
                raise FloatingPointError("Nonfinite reference margin")
            results.append(dict(tokens=tokens, text=tokenizer.decode(tokens, skip_special_tokens=True),
                                at_limit=len(tokens) == fixed.LIMIT, true_logp=true, foil_logp=foil,
                                margin_nats=true-foil))
        return results
    finally:
        clear_layer_conditioning(model.language_model)
        model._media_state = None
