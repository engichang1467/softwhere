"""Frozen B/D donor-by-site interventions. All per-recipient observations are private.

The original #71 preparation and its source fingerprint stay intact. Each recipient
retains its own question, frame, marker, answer and foil. Only media vary.
"""
from __future__ import annotations

from functools import partial

import torch

from textaware import evaluate_pathways as paths
from textaware import refcoco_reuse as reuse
from textaware.batched_refcoco import LIMIT, _generation
from textaware.evaluate_refcoco import raster, score
from textaware.flamingo import clear_layer_conditioning
from textaware.offline import check_sites
from textaware.refcoco import SIZE
from textaware.refcoco_budget import extract
from tools.refcoco_shadow_panel import _prediction

# The second member in each pair is the paired expression's layout on the
# recipient photo. "wrong" changes BOTH the photo and its five prefix tokens.
SOURCES = {"matched": "own", "swapped": "other", "wrong_image": "wrong",
           "wrong_swapped": "wrong_other", "blank": "blank", "blank_swapped": "blank_other"}
CELLS = (*SOURCES, *(k + "_raster" for k in SOURCES), "sham")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def source_prefix(model, pixels):
    """Evaluate the immutable preview encoder without selecting student sites."""
    _require(not model.training and pixels.shape == (1, 3, SIZE, SIZE)
             and pixels.dtype == torch.float32, "Invalid prefix source")
    with torch.no_grad(), torch.autocast(pixels.device.type, enabled=False):
        prefix = model.vision_encoder.selector(pixels, fp32_resize=True)["prefix_tokens"]
    _require(prefix.shape[:2] == (1, 5) and torch.isfinite(prefix).all().item(),
             "Invalid DINOv2 prefix")
    return prefix


def project_at_sites(model, pixels, prefix, ids):
    """Uncached handoff for #80. Call inside inference_mode and the reader AMP context.

    Pixel and prefix sources are independent. Validate 72 unique in-grid IDs.
    Callers enforce the layout-specific rule (native D2 for #74, menus for #80).
    """
    _require(torch.is_inference_mode_enabled() and not model.training and
             pixels.shape == (1, 3, SIZE, SIZE) and pixels.dtype == torch.float32
             and prefix.ndim == 3 and prefix.shape[:2] == (1, 5)
             and ids.shape == (1, 72) and ids.dtype == torch.long
             and ids.device == pixels.device == prefix.device, "Expected frozen K72 inputs")
    sites = ids[0].tolist()
    _require(len(set(sites)) == 72 and min(sites) >= 0 and max(sites) < 1369
             and torch.isfinite(prefix).all().item() and torch.isfinite(pixels).all().item(),
             "Invalid sites or source")
    return extract(model, pixels, prefix, ids)


def blank_canvas(image):
    """Constant normalized letterbox fill, exactly as Frame.pixels on RGB (124,116,104)."""
    color = torch.tensor([124, 116, 104], dtype=torch.float32) / 255
    color = (color - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    return color.to(image.device).view(1, 3, 1, 1).expand_as(image).contiguous()


@torch.inference_mode()
def prepare_donor_batch(model, processor, cases):
    """Keep the old entries, adding independently controlled blank and donor media.

    prepare_batch already extracts the donor at each side's native ordered IDs.
    Reuse the partner's donor tensor only inside this exact two-recipient pair.
    Verify both routes independently on every parity case. Blank changes only
    patch pixels. Its prefix is always from the recipient's original image.
    """
    _require(not model.training and not model.language_model.training and
             model.config.connector_type == "gated" and model.num_media_tokens == 72
             and all(block._pathways == (True, True) for block in model.xattn_blocks)
             and cases and all(c["budget"] == 72 for c in cases), "Require native gated K72")
    reference = partial(paths.prepare_pair, model, processor, conditions=paths.CONDITIONS, audit=True)
    entries = reuse.prepare_batch(model, processor, cases, gated=True, audit=True,
                                  reference=lambda case: reference(**case))
    _require(len(entries) == 2 * len(cases), "Incomplete recipient pairs")
    blank = blank_canvas(cases[0]["image"])
    for n, case in enumerate(cases):
        image, donor = case["image"], case["wrong_image"]
        pair = entries[2*n:2*n+2]
        prefix = source_prefix(model, image)
        if case["parity"]:
            donor_prefix = source_prefix(model, donor)
        for side, entry in enumerate(pair):
            other = pair[1-side]
            _require(entry["ref"] == case["refs"][side] and
                     entry["frame"].encode(other["ref"]["box"]) == entry["foil"],
                     "Changed expression, frame or foil")
            check_sites(entry["sites"], 72)
            ids = torch.tensor([entry["sites"]], dtype=torch.long, device=image.device)
            media = entry["media"]
            _require(media["own"] is not media["sham"] and torch.equal(media["own"], media["sham"])
                     and torch.equal(media["other"], other["media"]["own"]),
                     "Independent sham or paired extraction failed")
            media["wrong_other"] = other["media"]["wrong"]
            media["blank"] = project_at_sites(model, blank, prefix, ids)
            if case["parity"]:
                partner = torch.tensor([other["sites"]], dtype=torch.long, device=image.device)
                _require(torch.equal(project_at_sites(model, image, prefix, ids), media["own"])
                         and torch.equal(project_at_sites(model, donor, donor_prefix, partner),
                                         media["wrong_other"]), "Prefix or crossed donor drift")
        for side, entry in enumerate(pair):
            other = pair[1-side]
            entry["paired_sites"] = other["sites"]
            media = entry["media"]
            media["blank_other"] = other["media"]["blank"]
            entry["same"] = entry["sites"] == entry["paired_sites"]
            _require(entry["same"] or model.config.selection_mode == "question_aware",
                     "Image-only site drift")
            for key, source in SOURCES.items():
                layout = entry["paired_sites"] if key.endswith("swapped") else entry["sites"]
                ids = torch.tensor([layout], dtype=torch.long, device=image.device)
                media[source + "_raster"] = raster(media[source], ids)
    return entries


def _decode(model, tokenizer, entry, visual, stops, blocked):
    prompt = entry["item"]
    ids = model.generate(**prompt, visual_tokens=visual, max_new_tokens=LIMIT,
                         do_sample=False, use_cache=False)
    width = prompt["input_ids"].size(1)
    _require(ids.ndim == 2 and len(ids) == 1 and torch.equal(ids[:, :width], prompt["input_ids"]),
             "Scalar prefix drift")
    pred = _prediction(ids[0, width:].tolist(), tokenizer, stops, blocked, entry)
    # Canonicalize tuple-valued stop markers for comparisons with sealed JSON.
    if pred["eos"] is not None:
        pred["eos"] = list(pred["eos"])
    return pred


@torch.inference_mode()
def measure(model, processor, entry, *, category_box=None, previous=None, anchor=False):
    """Return private per-cell predictions and summed true/foil log likelihoods.

    Only sealed D generations may be reused. All teacher-forced sums are fresh.
    On anchors regenerate and require exact through-stop and box equality.
    """
    _require(not model.training and not model.language_model.training, "Evaluation only")
    tok = processor.tokenizer
    stops, blocked = _generation(model, model.get_input_embeddings().weight.size(0))
    previous = {} if previous is None else previous
    _require(not previous or set(previous) == {"matched", "swapped", "wrong_image"},
             "Incomplete scalar reference")
    extra = None if category_box is None else entry["frame"].encode(category_box)
    scores = {}
    try:
        for key in CELLS:
            name = key.removesuffix("_raster")
            src = "sham" if name == "sham" else SOURCES[name]
            visual = entry["media"][src + ("_raster" if name != key else "")]
            if key in previous and not anchor:
                pred = previous[key]
            else:
                pred = _decode(model, tok, entry, visual, stops, blocked)
                if key in previous:
                    _require(pred == previous[key], "Historical D anchor mismatch")
            likelihood = {answer: score(model, tok, entry["item"], visual, answer)
                          for answer in dict.fromkeys((entry["target"], entry["foil"], extra))
                          if answer is not None}
            scores[key] = dict(prediction=pred, true=likelihood[entry["target"]],
                               foil=likelihood[entry["foil"]], same_foil=likelihood.get(extra))
        _require(scores["matched"] == scores["sham"], "Independent scalar sham failed")
        if entry["same"]:
            for suffix in ("", "_raster"):
                for a, b in (("matched", "swapped"), ("wrong_image", "wrong_swapped"),
                             ("blank", "blank_swapped")):
                    _require(scores[a+suffix] == scores[b+suffix], "Identical layouts changed scores")
    finally:
        clear_layer_conditioning(model.language_model)
        model._media_state = None
    return scores
