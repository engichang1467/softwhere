"""Same-prompt batch diagnostic. Never write a registered replay receipt.

Language cache off. Every input row is the full, exact same unpadded prefix.
Each row receives separately prepared visual media for a different condition.
Only the output suffix after the first stop may be padded by HF generation.
Use an independent scalar sham. Report all mismatches without replacing any
candidate output by its scalar control.
"""

from __future__ import annotations

import json
import math

import torch
from textaware import refcoco_donor_sites as ds

REUSE = ("matched", "swapped", "wrong_image")
WIDTHS = (1, 2, 4, 8)


def ensure(test, message="Invalid unpadded batch"):
    if not test:
        raise ValueError(message)


def make_groups(width, *, reuse=False, anchor=False):
    ensure(type(width) is int and width in WIDTHS, "Expected width 1, 2, 4 or 8")
    ensure(
        type(reuse) is bool and type(anchor) is bool and (not anchor or reuse),
        "Regenerated anchors require reference predictions",
    )
    cells = tuple(
        k for k in ds.CELLS if k != "sham" and (not reuse or anchor or k not in REUSE)
    )
    groups = []
    while cells:
        n = max(n for n in WIDTHS if n <= min(width, len(cells)))
        groups.append(cells[:n])
        cells = cells[n:]
    groups.append(("sham",))
    return tuple(groups)


def source(entry, name):
    stem = name.removesuffix("_raster")
    role = "sham" if stem == "sham" else ds.SOURCES[stem]
    return entry["media"][role + ("_raster" if stem != name else "")]


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def through_stop(tokens, stops, pad):
    ensure(1 <= len(tokens) <= ds.LIMIT, "Invalid generated length")
    for i, token in enumerate(tokens):
        if token in stops:
            ensure(
                all(t == pad for t in tokens[i + 1 :]),
                "Unexpected nonpad token after stop",
            )
            return tokens[: i + 1]
    ensure(len(tokens) == ds.LIMIT, "Missing stop")
    return tokens


def _one_group(model, tokenizer, entry, group, stops, blocked):
    if len(group) == 1:
        return {
            group[0]: ds._decode(
                model, tokenizer, entry, source(entry, group[0]), stops, blocked
            )
        }
    ensure("sham" not in group and len(set(group)) == len(group))
    prompt = entry["item"]
    b = len(group)
    width = prompt["input_ids"].size(1)
    rows = {k: v.expand(b, -1).contiguous() for k, v in prompt.items()}
    visuals = [source(entry, name) for name in group]
    ensure(
        all(
            v.shape == visuals[0].shape
            and v.dtype == visuals[0].dtype
            and v.device == visuals[0].device
            for v in visuals
        )
    )
    media = torch.cat(visuals, dim=0)
    pad = model.generation_config.pad_token_id
    if pad is None:
        pad = tokenizer.pad_token_id
    ensure(
        type(pad) is int
        and 0 <= pad < model.get_input_embeddings().weight.size(0)
        and pad != model.image_token_id,
        "Invalid stop padding",
    )
    output = model.generate(
        **rows,
        visual_tokens=media,
        max_new_tokens=ds.LIMIT,
        do_sample=False,
        use_cache=False,
        pad_token_id=pad,
    )
    ensure(
        output.ndim == 2
        and output.dtype == torch.long
        and output.shape[0] == b
        and torch.equal(output[:, :width], rows["input_ids"]),
        "Changed prefix",
    )
    answers = {}
    for name, tokens in zip(group, output[:, width:].tolist(), strict=True):
        tokens = through_stop(tokens, stops, pad)
        p = ds._prediction(tokens, tokenizer, stops, blocked, entry)
        if p["eos"] is not None:
            p["eos"] = list(p["eos"])
        answers[name] = p
    return answers


@torch.inference_mode()
def candidate(
    model, processor, entry, width, *, previous=None, anchor=False, category_box=None
):
    groups = make_groups(width, reuse=bool(previous), anchor=anchor)
    ensure(
        not model.training
        and not model.language_model.training
        and model.config.connector_type == "gated"
        and model.num_media_tokens == 72,
        "Expected frozen gated K72",
    )
    ensure(
        previous is None or (type(previous) is dict and set(previous) == set(REUSE)),
        "Bad D history",
    )
    tok = processor.tokenizer
    stops, blocked = ds._generation(model, model.get_input_embeddings().weight.size(0))
    prompt = entry["item"]
    ensure(set(prompt) == {"input_ids", "attention_mask", "question_mask"})
    ids = prompt["input_ids"]
    ensure(
        ids.dtype == torch.long
        and ids.ndim == 2
        and ids.size(0) == 1
        and ids.size(1) > 0
        and (ids == model.image_token_id).sum().item() == 1
        and all(
            v.shape == ids.shape and v.device == ids.device for v in prompt.values()
        )
        and torch.all(prompt["attention_mask"] == 1).item(),
        "Expected an unpadded one-image prompt",
    )
    for k in ds.CELLS:
        media = source(entry, k)
        ensure(
            media.shape == (1, 72, model.config.llm_hidden_size)
            and media.is_floating_point()
            and media.device == ids.device
            and torch.isfinite(media).all().item(),
            "Invalid visual entry",
        )
    extra = None if category_box is None else entry["frame"].encode(category_box)
    answers = tuple(
        a
        for a in dict.fromkeys((entry["target"], entry["foil"], extra))
        if a is not None
    )
    predictions = {} if anchor or not previous else dict(previous)
    try:
        for group in groups:
            decoded = _one_group(model, tok, entry, group, stops, blocked)
            ensure(not predictions.keys() & decoded.keys())
            predictions.update(decoded)
        ensure(set(predictions) == set(ds.CELLS))
        data = {}
        for name in ds.CELLS:
            values = {
                a: ds.score(model, tok, prompt, source(entry, name), a) for a in answers
            }
            ensure(
                all(math.isfinite(v) and v <= 0 for v in values.values()),
                "Nonfinite likelihood",
            )
            data[name] = dict(
                prediction=predictions[name],
                true=values[entry["target"]],
                foil=values[entry["foil"]],
                same_foil=values.get(extra),
            )
        return data
    finally:
        ds.clear_layer_conditioning(model.language_model)
        model._media_state = None


@torch.inference_mode()
def compare(
    model, processor, entry, width, *, previous=None, anchor=False, category_box=None
):
    groups = make_groups(width, reuse=bool(previous), anchor=anchor)
    kwargs = dict(category_box=category_box, previous=previous, anchor=anchor)
    scalar = ds.measure(model, processor, entry, **kwargs)
    other = candidate(model, processor, entry, width, **kwargs)
    mismatches = [k for k in ds.CELLS if wire(other[k]) != wire(scalar[k])]
    failed = []
    if wire(other["matched"]) != wire(other["sham"]):
        failed.append("sham")
    if entry["same"]:
        for postfix in ("", "_raster"):
            for key, peer in (
                ("matched", "swapped"),
                ("wrong_image", "wrong_swapped"),
                ("blank", "blank_swapped"),
            ):
                if wire(other[key + postfix]) != wire(other[peer + postfix]):
                    failed.append("same_" + key + postfix)
    if anchor:
        for k in REUSE:
            if wire(other[k]["prediction"]) != wire(previous[k]):
                failed.append("anchor_" + k)
    return dict(
        scalar=scalar,
        candidate=other,
        mismatches=mismatches,
        failed_controls=failed,
        group_sizes=[len(v) for v in groups],
        exact=not mismatches and not failed,
    )
