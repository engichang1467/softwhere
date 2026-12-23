"""Batched development replay using the pilot's native, uncached Qwen decoder.

One task per training-side image. Two recipient questions share one crop.
The only intervention is an exchange of ordered patch IDs before extraction.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from textaware.evaluate import prompt_inputs
from textaware.localized import normalize, validate_pair


MAX_NEW = 16
PROMPT_WIDTH = 48


def check_sites(sites: list[int], k: int) -> None:
    if (len(sites) != k or any(type(i) is not int or not 0 <= i < 1369 for i in sites)
            or len(set(sites)) != k):
        raise ValueError("Wrong number, range or uniqueness of selected sites")
    if k == 1369:
        if sites != list(range(k)):
            raise ValueError("Dense control requires raster order")
        return
    # Even at K136 there must be an available site after 135 D2 decisions.
    occupied = set()
    for i in sites:
        y, x = divmod(i, 37)
        if any((y + dy, x + dx) in occupied for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
            raise ValueError("D2 exclusion violated")
        occupied.add((y, x))


def prepare(processor, questions, device, *, visual=True, width=PROMPT_WIDTH):
    """Left pad before the user message, never between the question and answer."""
    tokenizer = processor.tokenizer
    pad = tokenizer.pad_token_id
    if pad is None:
        raise ValueError("Tokenizer has no padding token")
    prompts = [prompt_inputs(tokenizer, processor.chat_options, q["question"], "cpu", visual)
               for q in questions]
    n = max(p["input_ids"].shape[1] for p in prompts)
    if width is None:
        width = n
    if n > width:
        raise ValueError("Prompt exceeds registered width. Refusing to truncate")
    reserved = set(tokenizer.all_special_ids)
    for prompt in prompts:
        ids = prompt["input_ids"][prompt["question_mask"]].tolist()
        if not ids or reserved.intersection(ids):
            raise ValueError("Invalid special token inside question")
    return {key: torch.cat([torch.nn.functional.pad(p[key], (width - p[key].shape[1], 0),
                                                    value=pad if key == "input_ids" else 0)
                            for p in prompts]).to(device) for key in prompts[0]}


def score_answers(model, tokenizer, prompts, questions, visual):
    """Score the fixed references separately. No reference enters generation or selection."""
    ids = prompts["input_ids"]
    mask = prompts["attention_mask"]
    if len(ids) != len(questions):
        raise ValueError("Reference batch differs from prompts")
    ref = [tokenizer(q["answer"], add_special_tokens=False)["input_ids"] for q in questions]
    if any(not r or len(r) > MAX_NEW or set(r).intersection(tokenizer.all_special_ids) for r in ref):
        raise ValueError("Empty, special or overlong reference")
    width = max(map(len, ref))
    response = torch.tensor([r + [tokenizer.pad_token_id] * (width - len(r)) for r in ref],
                            dtype=ids.dtype, device=ids.device)
    live = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in ref],
                        dtype=mask.dtype, device=ids.device)
    full_mask = torch.cat((mask, live[:, :-1]), 1)
    # Feed the reference only up to its penultimate token. The last width
    # positions line up after the MLP expands its marker to K embeddings.
    logits = model(input_ids=torch.cat((ids, response[:, :-1]), 1), attention_mask=full_mask,
                   position_ids=(full_mask.long().cumsum(1) - 1).clamp_min(0), visual_tokens=visual,
                   use_cache=False, logits_to_keep=width).logits[:, -width:].float()
    values = logits.log_softmax(-1).gather(-1, response.unsqueeze(-1)).squeeze(-1)
    scores = values.masked_fill(~live.bool(), 0).sum(1).cpu().tolist()
    if any(not math.isfinite(x) for x in scores):
        raise ValueError("Nonfinite reference log probability")
    return list(zip(scores, map(len, ref)))


def decode(model, processor, prompts, questions, visual):
    tokenizer = processor.tokenizer
    generated = model.generate(**prompts, visual_tokens=visual, use_cache=False,
                               do_sample=False, max_new_tokens=MAX_NEW)
    suffix = generated[:, prompts["input_ids"].shape[1]:].cpu()
    if suffix.shape[0] != len(questions) or suffix.shape[1] > MAX_NEW:
        raise ValueError("Generated the wrong batch or number of tokens")
    answers = tokenizer.batch_decode(suffix, skip_special_tokens=True)
    refs = score_answers(model, tokenizer, prompts, questions, visual)
    return [dict(prediction=answer, correct=bool(normalize(answer)) and
                 normalize(answer) == normalize(q["answer"]),
                 reference_logp=logp, reference_tokens=tokens)
            for answer, q, (logp, tokens) in zip(answers, questions, refs, strict=True)]


def selection(model, prompts, pixels):
    aware = model.config.selection_mode == "question_aware"
    counts = prompts["input_ids"].eq(model.image_token_id).sum(1)
    if not counts.eq(1).all().item():
        raise ValueError("Each question must have one image marker")
    question = None
    if aware:
        question = model._pool_questions(prompts["input_ids"], prompts["question_mask"],
                                         prompts["attention_mask"], None, counts)
        if torch.equal(question[0], question[1]):
            raise ValueError("Different questions produced the same pooled embedding")
    prefix, maps, scores, kl = model.resampler.selection_maps(pixels, model.vision_encoder, question)
    if not (torch.isfinite(maps).all() & torch.isfinite(scores).all() & torch.isfinite(kl)).item():
        raise FloatingPointError("Nonfinite selector output")
    if not torch.equal(prefix[0], prefix[1]):
        raise ValueError("Prefix changed between identical crops")
    return prefix, maps


def check_replay(model, prompts, pair, own, vision):
    """The original path and the ordered-site path must agree on identical inputs."""
    positions = (prompts["attention_mask"].long().cumsum(-1) - 1).clamp_min(0)
    direct = model(**prompts, position_ids=positions, pixel_values=pair, use_cache=False, logits_to_keep=1)
    replay = model(**prompts, position_ids=positions, visual_tokens=vision, use_cache=False, logits_to_keep=1)
    if not torch.equal(direct.patch_indices, own):
        raise ValueError("Native and replay IDs differ")
    if not torch.equal(direct.image_hidden_states, vision):
        raise ValueError("Native and replay embeddings differ")
    if not torch.equal(direct.logits, replay.logits) or not torch.isfinite(direct.logits).all().item():
        raise ValueError("Native and replay next-token logits differ or are nonfinite")
    return dict(ordered_sites=True, visual_embeddings=True, first_token_logits=True)


def extract(model, pair, prefix, maps, k, swapped=False):
    ids = model.resampler.select(maps, k)
    if swapped:
        ids = ids.flip(0)
    sites = ids.cpu().tolist()
    for row in sites:
        check_sites(row, k)
    if model.config.selection_mode == "image_only" and sites[0] != sites[1]:
        raise ValueError("Image-only sites changed with the question")
    visual = model.resampler.extract_sites(pair, model.vision_encoder, prefix, ids)
    return ids, sites, visual


@torch.inference_mode()
def evaluate_image(model, processor, pixels, questions, budgets=(72,), *, smoke=False, dense=False):
    """Score two questions. A swap changes the order of the ID rows only."""
    validate_pair(questions)
    if normalize(questions[0]["answer"]) == normalize(questions[1]["answer"]):
        raise ValueError("Distinct paired answers required")
    if tuple(pixels.shape) != (1, 3, 518, 518):
        raise ValueError("Provide one 518-pixel crop")
    if len(set(budgets)) != len(budgets) or not budgets or not set(budgets) <= {16, 72, 128, 136}:
        raise ValueError("Expected distinct pilot budgets")
    if model.training:
        raise ValueError("Replay requires eval mode")
    aware = model.config.selection_mode == "question_aware"
    pair = pixels.repeat(2, 1, 1, 1)
    prompts = prepare(processor, questions, pixels.device)
    prefix, maps = selection(model, prompts, pair)
    results: list[dict[str, Any]] = []
    parity = None

    def measure(condition, k, sites, visual, inputs):
        outputs = decode(model, processor, inputs, questions, visual)
        for i, output in enumerate(outputs):
            hit = bool(set(questions[i]["target"]).intersection(sites[i]))
            results.append(dict(question=i, budget=k, condition=condition, sites=sites[i], hit=hit, **output))
        return outputs

    for k in budgets:
        ids, sites, visual = extract(model, pair, prefix, maps, k)
        if smoke and k == 72:
            parity = check_replay(model, prompts, pair, ids, visual)
        own = measure("matched" if aware else "image_only", k, sites, visual, prompts)
        if aware:
            # No swapped question or pooled state enters this forward pass.
            donor_ids = ids.flip(0)
            other = model.resampler.extract_sites(pair, model.vision_encoder, prefix, donor_ids)
            swapped = measure("swapped", k, sites[::-1], other, prompts)
            if sites[0] == sites[1] and swapped != own:
                raise ValueError("Equal ordered sites produced different answers or scores")
    text = prepare(processor, questions, pixels.device, visual=False)
    measure("question_only", 0, [[], []], None, text)
    if dense:
        ids = torch.arange(1369, device=pixels.device)[None].repeat(2, 1)
        seq = model.resampler.extract_sites(pair, model.vision_encoder, prefix, ids)
        measure("dense", 1369, ids.cpu().tolist(), seq, prompts)
    return results, parity
