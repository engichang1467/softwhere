"""Frozen, two-contrast K72 variance experiment. No optimizer or training path."""

from __future__ import annotations

import torch

from textaware import refcoco_menu as menu
from textaware.refcoco import Frame, iou
from tools.refclef_variance_stats import check, pack_block


def axes(lo, hi, size, extent, pad):
    """Integer overlap numerators in original pixel units, including padding."""
    # The immutable UNC roster uses JSON floats for whole native pixels.
    # Fractional bounds cannot be rounded without changing the layout.
    check(all(type(v) is int for v in (size, extent, pad)) and
          all(type(v) is int or (type(v) is float and v.is_integer()) for v in (lo, hi))
          and 0 <= lo < hi <= size and 0 < extent <= 518 and 0 <= pad <= 518-extent,
          "bad native extent")
    lo, hi = int(lo), int(hi)
    l, r = lo*extent + pad*size, hi*extent + pad*size
    return [max(0, min(r, (i+1)*14*size) - max(l, i*14*size)) for i in range(37)]


def extras(frame, core, box, image_key):
    w, h, dx, dy = frame.layout
    xs = axes(box[0], box[2], frame.width, w, dx)
    ys = axes(box[1], box[3], frame.height, h, dy)
    valid = set(menu.valid_sites(frame))
    check(len(core) == 68 and sorted(set(core)) == list(core) and valid.issuperset(core),
          "bad core")
    pool = valid.difference(core)
    check(len(pool) >= 4, "too few sites")
    chosen = sorted(pool, key=lambda j: (-xs[j % 37]*ys[j // 37], j))[:4]
    control = menu._draw(pool, image_key, 42, "variance-v1")
    return sorted(chosen), control


def site_plan(scores, frame, image_key):
    spec = menu.build_menu(scores, frame, image_key=image_key, seed=42)
    menu.validate_menu(spec, frame, image_key=image_key, seed=42)
    values = scores.detach().cpu().reshape(-1).tolist()
    ranked = sorted(menu.valid_sites(frame), key=lambda k: (-values[k], k))
    check(spec["core"] == sorted(ranked[:68]) and spec["layouts"][0] == sorted(ranked[:72]),
          "recipient ranking changed")
    return spec["core"], spec["options"][0]


def check_tokens(rr, dr, target, control, expected_prefix):
    """Hashes cover physical sparse input before transformer self-attention."""
    check(all(x["prefix_sha256"] == expected_prefix for x in (rr, dr, target, control)),
          "recipient prefix changed")
    check(rr["core_sha256"] == target["core_sha256"] == control["core_sha256"],
          "addition core drift")
    check(rr["media_sha256"] != dr["media_sha256"] and
          (rr["core_sha256"], rr["additions_sha256"]) !=
          (dr["core_sha256"], dr["additions_sha256"]), "donor content collision")


def scalar(model, processor, frame, inputs, visual, target):
    from textaware.evaluate_refcoco import decode
    from types import SimpleNamespace

    check(inputs["input_ids"].shape[0] == 1 and visual.shape[:2] == (1, 72)
          and bool(inputs["attention_mask"].all().item()) and
          int((inputs["input_ids"] == model.image_token_id).sum().item()) == 1,
          "padded, batched or incorrect marker")
    seen = []

    def observe(**kwargs):
        check(kwargs["do_sample"] is False and kwargs["use_cache"] is False
              and kwargs["max_new_tokens"] == 24, "scalar policy drift")
        ids = model.generate(**kwargs)
        seen.append(ids)
        return ids

    # The original decoder uses the live model for forward-length hooks.
    from textaware.refcoco_budget import decoder_lengths
    with decoder_lengths(model) as lengths:
        result = decode(SimpleNamespace(generate=observe), processor.tokenizer, inputs,
                        visual, frame, target)
    width = inputs["input_ids"].shape[1]
    check(len(seen) == 1 and tuple(seen[0].shape[:1]) == (1,)
          and torch.equal(seen[0][:, :width], inputs["input_ids"]), "prompt changed")
    tokens = seen[0][0, width:].tolist()
    check(lengths == list(range(width, width+len(tokens))), "cache or sequence length drift")
    verified = menu._parse_tokens(model, processor.tokenizer, frame, target, tokens)
    check(all(verified[k] == result[k] for k in ("correct", "valid", "iou", "at_limit"))
          and result["correct"] == (iou(verified["box"], target) >= .5), "decoder mismatch")
    return bool(result["correct"]), tokens


def verify_physical(tokens, prefix, dense, sites):
    check(tokens.ndim == 3 and tokens.shape[:2] == (1, 77) and
          dense.ndim == 3 and dense.shape[:2] == (1, 1369) and
          tokens.shape[-1] == dense.shape[-1], "wrong sparse physical extent")
    ids = torch.tensor(sites, device=dense.device, dtype=torch.long)
    gathered = dense.index_select(1, ids)
    check(torch.equal(tokens[:, :5], prefix.to(tokens.dtype)) and
          torch.equal(tokens[:, 5:], gathered.to(tokens.dtype)), "ordered patch provenance")


def physical(model, source, prefix, sites, additions):
    """Compare actual tokens against the same source in dense raster order."""
    encoder = model.vision_encoder.extractor.model
    dense = encoder.patch_embed(source) + encoder.pos_embed
    calls = []

    def check_input(module, args):
        verify_physical(args[0], prefix, dense, sites)
        calls.append(True)

    with encoder.blocks.register_forward_pre_hook(check_input):
        output = menu._extract(model, source, prefix, sites, additions)
    check(calls == [True], "wrong extractor call count")
    return output


def project_cells(model, x, other, prefix, core, additions):
    """The caller supplies no donor prefix. Reuse the ordered recipient sites."""
    sites = sorted(core + additions)
    check(len(sites) == len(set(sites)) == 72 and min(sites) >= 0 and max(sites) < 1369,
          "invalid layout")
    return tuple(physical(model, pixels, prefix, sites, additions)
                 for pixels in (x, other))


def score_photo(model, processor, row, x, other):
    check(not model.training and model.config.connector_type == "gated"
          and model.config.selection_mode == "image_only" and model.num_media_tokens == 72
          and model.config.softwhere_topk_patches == 72 and x.shape == other.shape == (1, 3, 518, 518)
          and x.dtype == other.dtype == torch.float32 and not torch.equal(x, other),
          "wrong reader or image type")
    frame, refs = Frame(*row["size"]), row["expressions"]
    menu.check_pair(frame, refs)
    image_key = "refclef:" + str(row["image_id"])
    _, prefix, scores = menu.preview_and_teacher(model, x)
    core, tail = site_plan(scores, frame, image_key)
    fixed = menu.tensor_sha(prefix)
    (rr, a), (dr, b) = project_cells(model, x, other, prefix, core, tail)
    # The rule is image-only. Neither question enters the selection or control.
    prompts, _, _ = menu._requests(model, processor, frame, refs)
    _, control = extras(frame, core, refs[0]["box"], image_key)
    uniform, u = physical(model, x, prefix, sorted(core+control), control)
    seen, bits = [], []
    for prompt, ref in zip(prompts, refs, strict=True):
        chosen, same = extras(frame, core, ref["box"], image_key)
        check(same == control, "question-dependent random control")
        targeted, t = physical(model, x, prefix, sorted(core+chosen), chosen)
        check_tokens(a, b, t, u, fixed)
        cases = [scalar(model, processor, frame, prompt, media, ref["box"])
                 for media in (rr, dr, targeted, uniform)]
        # Check repeated identical layouts even outside the twice-run anchors.
        if chosen == control:
            check(cases[2] == cases[3], "same layout disagrees")
        if chosen == tail:
            check(cases[0] == cases[2], "target equals fixed layout but differs")
        if control == tail:
            check(cases[0] == cases[3], "control equals fixed layout but differs")
        bits.append([w[0] for w in cases])
        seen.append([chosen, t, [w[1] for w in cases]])
    return bits, [core, tail, control, a, b, u, seen]


@torch.inference_mode()
def evaluate_block(model, processor, rows, tensors):
    from device_utils import amp_autocast
    from tools.refclef_variance_cohort import validate_geometry
    validate_geometry(*rows)
    check(len(tensors) == 2, "two photos required")
    with amp_autocast(tensors[0].device):
        left, a = score_photo(model, processor, rows[0], tensors[0], tensors[1])
        right, b = score_photo(model, processor, rows[1], tensors[1], tensors[0])
    return pack_block(left + right), (a, b)
