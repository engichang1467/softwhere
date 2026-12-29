"""Frozen B-reader menu evaluation for #75. No training, selection on replays or file I/O.

The public histogram counts pairs of four-bit success masks. Bit j means option
j succeeded, including every tie. H, R and R4 always refer to the SAME layout.
All other outputs, including tensor digests and ordered sites, are private.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from textaware.refcoco import Frame, iou, prompt


PATCH, GRID, K, CORE, LIMIT = 14, 37, 72, 68, 24
PAYLOADS = ("H", "R", "R4")
MODES = ("bilinear", "bicubic")
OPTIONS = ("default", "next", "block", "random")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def tensor_sha(tensor):
    """Include dtype and shape, preserving BF16 bits and signed zero."""
    digest = hashlib.sha256(str((tensor.dtype, tuple(tensor.shape))).encode())
    digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def valid_sites(frame):
    """Require the entire 14 by 14 half-open patch inside the rounded content."""
    require(isinstance(frame, Frame) and all(type(x) is int and x > 0
            for x in (frame.width, frame.height)), "Invalid frame")
    w, h, left, top = frame.layout
    return tuple(r*GRID+c for r in range(GRID) for c in range(GRID)
                 if left <= c*PATCH and (c+1)*PATCH <= left+w
                 and top <= r*PATCH and (r+1)*PATCH <= top+h)


def _draw(remaining, image_key, seed, role):
    # The caller supplies a stable source ID, never a content hash, request or fit.
    key = fingerprint(["menu-v1", image_key, seed, role])
    generator = torch.Generator(device="cpu").manual_seed(int(key[:16], 16))
    pool = sorted(remaining)
    order = torch.randperm(len(pool), generator=generator, device="cpu")[:4].tolist()
    return sorted(pool[i] for i in order)


def _blocks(remaining):
    for start in sorted(remaining):
        if start % GRID == GRID-1:
            continue
        block = [start, start+1, start+GRID, start+GRID+1]
        if remaining.issuperset(block):
            yield block


def _key(image_key, seed):
    require((type(image_key) is str and bool(image_key.strip())
             or type(image_key) is int and image_key >= 0)
            and type(seed) is int and 0 <= seed < 2**63, "Invalid menu identity")


def build_menu(scores, frame, *, image_key, seed):
    """One frozen LookWhere map. No D2 restriction on this contiguous-block menu."""
    _key(image_key, seed)
    require(isinstance(scores, torch.Tensor) and scores.dtype == torch.float32
            and tuple(scores.shape) in ((GRID**2,), (1, GRID**2)), "Expected one FP32 teacher map")
    values = scores.detach().cpu().reshape(-1).tolist()
    require(all(map(math.isfinite, values)), "Nonfinite teacher map")
    valid = valid_sites(frame)
    require(len(valid) >= CORE + 4*4, "Insufficient full patches for a disjoint menu")
    ranked = sorted(valid, key=lambda i: (-values[i], i))
    core = sorted(ranked[:CORE])
    choices = [sorted(ranked[68:72]), sorted(ranked[72:76])]
    remaining = set(ranked[76:])
    # Summing four scores ranks the blocks exactly as their mean does.
    block = min(_blocks(remaining), key=lambda b: (-math.fsum(values[i] for i in b), b[0]),
                default=None)
    choices.append(block if block is not None else _draw(remaining, image_key, seed, "fallback"))
    remaining.difference_update(choices[-1])
    choices.append(_draw(remaining, image_key, seed, "uniform"))
    return dict(core=core, options=choices, layouts=[sorted(core+x) for x in choices],
                fallback=block is None, valid_count=len(valid))


def validate_menu(menu, frame, *, image_key, seed):
    """Check all geometry and deterministic sampling without touching the teacher."""
    _key(image_key, seed)
    valid = set(valid_sites(frame))
    require(set(menu) == {"core", "options", "layouts", "fallback", "valid_count"}
            and type(menu["valid_count"]) is int and menu["valid_count"] == len(valid)
            and type(menu["fallback"]) is bool, "Bad menu metadata")
    core, choices = menu["core"], menu["options"]
    require(len(core) == CORE and len(choices) == 4 and all(len(x) == 4 for x in choices),
            "Incomplete menu")
    for group in [core, *choices]:
        require(all(type(x) is int and x in valid for x in group) and group == sorted(set(group)),
                "Padding, duplicate or noncanonical site")
        valid.difference_update(group)
    require(fingerprint(menu["layouts"]) == fingerprint([sorted(core+x) for x in choices]),
            "Wrong ordered layout")
    remaining = valid.union(choices[2], choices[3])
    blocks = list(_blocks(remaining))
    require(menu["fallback"] == (not blocks) and
            (choices[2] in blocks if blocks else choices[2] == _draw(remaining, image_key, seed, "fallback")),
            "Incorrect contiguous block or fallback")
    require(choices[3] == _draw(valid.union(choices[3]), image_key, seed, "uniform"),
            "Incorrect random option")


def _image(x, size):
    require(isinstance(x, torch.Tensor) and x.shape == (1, 3, size, size)
            and x.dtype == torch.float32 and torch.isfinite(x).all().item(),
            "Expected one finite FP32 image")


@torch.inference_mode()
def preview_and_teacher(model, image):
    """Observe the deployed normalized resize at the teacher patch-embedding input."""
    _image(image, 518)
    selector = model.vision_encoder.selector
    require(not model.training and not selector.training, "Frozen reader required")
    seen = []

    def observe(_module, args):
        seen.append(args[0].detach().clone())

    with torch.autocast(image.device.type, enabled=False), selector.model.patch_embed.register_forward_pre_hook(observe):
        original = selector(image.float(), fp32_resize=True)
    require(len(seen) == 1, "Missing or repeated selector preview")
    preview = seen[0]
    _image(preview, 154)
    prefix, scores = original["prefix_tokens"], original["selector_map"]
    require(prefix.ndim == 3 and prefix.shape[:2] == (1, 5) and torch.isfinite(prefix).all().item()
            and scores.shape == (1, GRID**2) and scores.dtype == torch.float32
            and torch.isfinite(scores).all().item(), "Unexpected frozen selector outputs")
    return preview, prefix, scores


def _replace(image, replay, additions):
    require(len(additions) == 4 and all(type(i) is int and 0 <= i < GRID**2 for i in additions)
            and len(set(additions)) == 4, "Expected four distinct additions")
    mask = torch.zeros(GRID**2, dtype=torch.bool, device="cpu")
    mask[list(additions)] = True
    mask = mask.view(GRID, GRID).repeat_interleave(PATCH, 0).repeat_interleave(PATCH, 1)
    return torch.where(mask.to(image.device)[None, None], replay, image)


def payload_image(image, preview, additions, *, payload, interpolation="bilinear"):
    """R4 replaces pixels at four raster IDs, never the last four sequence slots."""
    _image(image, 518)
    _image(preview, 154)
    require(payload in PAYLOADS and interpolation in MODES and preview.device == image.device,
            "Invalid replay request")
    if payload == "H":
        return image
    with torch.autocast(image.device.type, enabled=False):
        replay = F.interpolate(preview, size=(518, 518), mode=interpolation, align_corners=False)
    _image(replay, 518)
    return replay if payload == "R" else _replace(image, replay, additions)


def _extract(model, source, prefix, sites, additions):
    """Hash pre-block tokens. After self-attention other sites may legitimately change."""
    ids = torch.tensor([sites], device=source.device, dtype=torch.long)
    encoder = model.vision_encoder
    seen = []

    def observe(_module, args):
        seen.append(args[0].detach().cpu().clone())

    with encoder.extractor.model.blocks.register_forward_pre_hook(observe):
        media = model.resampler.extract_sites(source, encoder, prefix, ids)
    require(len(seen) == 1 and seen[0].shape == (1, 5+K, prefix.shape[-1])
            and media.shape == (1, K, model.config.llm_hidden_size)
            and torch.isfinite(media).all().item() and torch.isfinite(seen[0]).all().item(),
            "Invalid physical sparse sequence")
    tokens = seen[0]
    core = [5+j for j, i in enumerate(sites) if i not in additions]
    extra = [5+j for j, i in enumerate(sites) if i in additions]
    require(len(core) == CORE and len(extra) == 4, "Addition positions changed")
    return media, dict(prefix_sha256=tensor_sha(tokens[:, :5]), core_sha256=tensor_sha(tokens[:, core]),
                       additions_sha256=tensor_sha(tokens[:, extra]), media_sha256=tensor_sha(media))


def check_pair(frame, refs):
    require(len(refs) == 2, "Expected one directed pair")
    for ref in refs:
        text = ref["text"]
        require(isinstance(text, str) and text.strip() and "<image>" not in text,
                "Invalid referring expression")
        box = ref["box"]
        require(len(box) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in box)
                and 0 <= box[0] < box[2] <= frame.width and 0 <= box[1] < box[3] <= frame.height,
                "Invalid original-pixel box")
    a, b = refs
    require(a["ann_id"] != b["ann_id"] and a["sent_id"] != b["sent_id"]
            and a["text"].strip().casefold() != b["text"].strip().casefold()
            and iou(a["box"], b["box"]) == 0, "Require two distinct nonoverlapping targets")


def _requests(model, processor, frame, refs):
    tok = processor.tokenizer
    inputs, answers, lengths = [], [], []
    device = model.get_input_embeddings().weight.device
    for ref in refs:
        p = prompt(processor, ref["text"], visual=True)
        answer = frame.encode(ref["box"])
        tokens = tok(answer, add_special_tokens=False)["input_ids"]
        require(0 < len(tokens) <= LIMIT and model.image_token_id not in tokens
                and len(p["input_ids"]) + LIMIT <= model.language_model.config.max_position_embeddings,
                "Unusable reference or context length")
        inputs.append({k: v[None].to(device) for k, v in p.items()})
        answers.append(answer)
        lengths.append(len(tokens))
    return inputs, answers, lengths


def _parse_tokens(model, tokenizer, frame, target, tokens):
    eos = model.generation_config.eos_token_id
    stops = set(() if eos is None else [eos] if type(eos) is int else eos)
    blocked = {model.image_token_id, *(model.generation_config.suppress_tokens or [])}
    vocab = model.get_input_embeddings().weight.shape[0]
    require(type(tokens) is list and 0 < len(tokens) <= LIMIT
            and all(type(t) is int and 0 <= t < vocab and t not in blocked for t in tokens)
            and not stops.intersection(tokens[:-1]) and (tokens[-1] in stops or len(tokens) == LIMIT),
            "Invalid scalar token sequence")
    box, error = frame.parse(tokenizer.decode(tokens, skip_special_tokens=True))
    overlap = iou(box, target)
    return dict(tokens=tokens, eos=tokens[-1] in stops, at_limit=len(tokens) == LIMIT,
                box=box, error=error, valid=box is not None, iou=overlap, correct=overlap >= .5)


def _recipient(model, tokenizer, frame, inputs, visual, target, true, foil):
    from textaware.evaluate_refcoco import decode, score

    # Observe the single call made by the original scalar decoder. Do not decode twice.
    seen = []

    def generate(**kwargs):
        ids = model.generate(**kwargs)
        seen.append(ids)
        return ids

    direct = decode(SimpleNamespace(generate=generate), tokenizer, inputs, visual, frame, target)
    prefix = inputs["input_ids"]
    require(len(seen) == 1 and seen[0].shape[:1] == (1,) and seen[0].ndim == 2
            and torch.equal(seen[0][:, :prefix.size(1)], prefix), "Scalar prefix drift")
    record = _parse_tokens(model, tokenizer, frame, target, seen[0][0, prefix.size(1):].tolist())
    require(all(record[k] == direct[k] for k in ("valid", "iou", "correct", "at_limit")),
            "Independent box check failed")
    a, b = (score(model, tokenizer, inputs, visual, answer, prefill=prefix.size(1))
            for answer in (true, foil))
    return dict(**record, true_logp=a, foil_logp=b, margin_nats=a-b)


def fixed_h_choices(payloads):
    """Replay every H winner at its original option, including all ties.

    Empty lists mean no H success. All four failed or successful choices remain
    individually available in the private payload table.
    """
    pairs = []
    for side in (0, 1):
        winners = [j for j, opt in enumerate(payloads["H"]) if opt["recipients"][side]["correct"]]
        replay = []
        for j in winners:
            r4 = payloads["R4"][j]["recipients"][side]
            replay.append(dict(option=j, correct=r4["correct"], valid=r4["valid"],
                               iou=r4["iou"], margin_nats=r4["margin_nats"]))
        pairs.append(dict(h_winners=winners, r4_at_h=replay))
    return pairs


@torch.inference_mode()
def evaluate_pair(model, processor, image, row, refs, *, image_key, seed, interpolation="bilinear"):
    """One B fit and photo. Run twelve independent sequences, sharing each across both prompts."""
    require(not model.training and model.config.connector_type == "gated"
            and model.config.selection_mode == "image_only" and model.num_media_tokens == K
            and model.config.softwhere_topk_patches == K, "Expected frozen image-only K72 gated reader")
    frame = Frame(*row["size"])
    check_pair(frame, refs)
    preview, prefix, scores = preview_and_teacher(model, image)
    menu = build_menu(scores, frame, image_key=image_key, seed=seed)
    validate_menu(menu, frame, image_key=image_key, seed=seed)
    inputs, answers, lengths = _requests(model, processor, frame, refs)
    replay = payload_image(image, preview, (), payload="R", interpolation=interpolation)
    result = dict(menu=menu, interpolation=interpolation, answer_lengths=lengths,
                  image_sha256=tensor_sha(image), preview_sha256=tensor_sha(preview),
                  prefix_sha256=tensor_sha(prefix), map_sha256=tensor_sha(scores),
                  payloads={name: [] for name in PAYLOADS})
    for j, (sites, additions) in enumerate(zip(menu["layouts"], menu["options"], strict=True)):
        hybrid = _replace(image, replay, additions)
        for name, source in zip(PAYLOADS, (image, replay, hybrid), strict=True):
            # The per-photo cache lives for exactly two recipients and never crosses layouts.
            media, hashes = _extract(model, source, prefix, sites, additions)
            require(hashes["prefix_sha256"] == result["prefix_sha256"], "Prefix changed")
            if name == "R4":
                require(hashes["core_sha256"] == result["payloads"]["H"][j]["core_sha256"]
                        and hashes["additions_sha256"] == result["payloads"]["R"][j]["additions_sha256"],
                        "Replay leaked into the core or missed an addition")
            recipients = [_recipient(model, processor.tokenizer, frame, inputs[i], media,
                                     ref["box"], answers[i], answers[1-i]) for i, ref in enumerate(refs)]
            result["payloads"][name].append(dict(option=j, **hashes, recipients=recipients))
    result["fixed_h"] = fixed_h_choices(result["payloads"])
    return result


def validate_result(result, model, processor, row, *, image_key, seed, interpolation):
    """Recompute discrete outcomes and cache invariants without another model forward."""
    frame, refs = Frame(*row["size"]), row["expressions"]
    check_pair(frame, refs)
    require(set(result) == {"menu", "interpolation", "answer_lengths", "image_sha256", "preview_sha256",
                            "prefix_sha256", "map_sha256", "payloads", "fixed_h"}, "Bad photo receipt")
    validate_menu(result["menu"], frame, image_key=image_key, seed=seed)
    require(interpolation in MODES and result["interpolation"] == interpolation
            and set(result["payloads"]) == set(PAYLOADS), "Wrong payloads")
    lengths = [len(processor.tokenizer(frame.encode(r["box"]), add_special_tokens=False)["input_ids"])
               for r in refs]
    require(fingerprint(result["answer_lengths"]) == fingerprint(lengths), "Reference token count drift")
    for key in ("image_sha256", "preview_sha256", "prefix_sha256", "map_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", result[key]), "Malformed tensor digest")
    for name, options in result["payloads"].items():
        require(len(options) == 4, "Incomplete choices")
        for j, opt in enumerate(options):
            require(set(opt) == {"option", "prefix_sha256", "core_sha256", "additions_sha256",
                                 "media_sha256", "recipients"}
                    and type(opt["option"]) is int and opt["option"] == j and len(opt["recipients"]) == 2
                    and opt["prefix_sha256"] == result["prefix_sha256"], "Invalid option binding")
            for key in ("core_sha256", "additions_sha256", "media_sha256"):
                require(re.fullmatch("[0-9a-f]{64}", opt[key]), "Malformed feature digest")
            if name == "R4":
                require(opt["core_sha256"] == result["payloads"]["H"][j]["core_sha256"]
                        and opt["additions_sha256"] == result["payloads"]["R"][j]["additions_sha256"],
                        "Invalid R4 receipt")
            for ref, pred in zip(refs, opt["recipients"], strict=True):
                expected = _parse_tokens(model, processor.tokenizer, frame, ref["box"], pred["tokens"])
                a, b = pred["true_logp"], pred["foil_logp"]
                require(all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in (a, b))
                        and fingerprint(pred) == fingerprint(dict(**expected, true_logp=a, foil_logp=b,
                                                                 margin_nats=a-b)),
                        "Changed box or score receipt")
    require(fingerprint(result["fixed_h"]) == fingerprint(fixed_h_choices(result["payloads"])),
            "Changed R4 outcomes at fixed H choices")


def public_summary(results):
    """Aggregate the 16 x 16 joint success sets without IDs. Bit j denotes option j.

    For each photo the separate oracle exceeds the shared oracle by one correct
    answer (out of two) iff both masks are nonempty and their intersection is empty.
    """
    retained = [[0]*16 for _ in range(16)]
    out = {p: dict(winning_sets=[[0]*16 for _ in range(16)], correct=[0]*4, valid=[0]*4,
                   reoptimized_descriptive_only=p != "H",
                   separate_hits=0, shared_hits=0, disjoint_photos=0) for p in PAYLOADS}
    photos = fallbacks = 0
    for result in results:
        photos += 1
        require(type(result["menu"]["fallback"]) is bool, "Bad fallback flag")
        fallbacks += int(result["menu"]["fallback"])
        by_payload = {}
        for name, summary in out.items():
            opts = result["payloads"][name]
            require(len(opts) == 4, "Incomplete options")
            masks = [0, 0]
            for j, opt in enumerate(opts):
                require(opt["option"] == j and len(opt["recipients"]) == 2, "Incomplete option")
                for i, row in enumerate(opt["recipients"]):
                    hit, valid = row["correct"], row["valid"]
                    require(type(hit) is type(valid) is bool and (not hit or valid), "Invalid success")
                    masks[i] |= int(hit) << j
                    summary["correct"][j] += int(hit)
                    summary["valid"][j] += int(valid)
            by_payload[name] = masks
            a, b = masks
            summary["winning_sets"][a][b] += 1
            summary["separate_hits"] += int(bool(a)) + int(bool(b))
            summary["shared_hits"] += 2 if a & b else int(bool(a | b))
            summary["disjoint_photos"] += int(bool(a and b and not a & b))
        # Each recipient contributes once. Keep the complete original mask and
        # the subset of those same choices still successful after replacing pixels.
        for h, r4 in zip(by_payload["H"], by_payload["R4"], strict=True):
            retained[h][h & r4] += 1
    require(photos > 0, "Empty menu panel")
    return dict(photos=photos, recipients=2*photos, fallback_photos=fallbacks, payloads=out,
                h_winners_by_r4_retained=retained)
