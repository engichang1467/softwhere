"""Frozen RefCOCO inference diagnostics. Never alter the trained K72 configuration."""

import math
from contextlib import contextmanager

import torch

from patch_selection import select_per_map_nms_batched
from textaware.refcoco import iou


BUDGETS = (16, 32, 72)
TRAINING_K = 72


def check_request(model, image, refs, k):
    if type(k) is not int or k not in BUDGETS:
        raise ValueError("Expected an inference budget of 16, 32 or 72")
    if (model.training or model.config.softwhere_topk_patches != TRAINING_K
            or model.num_media_tokens != TRAINING_K or model.resampler.distance != 2
            or model.resampler.grid != 37):
        raise ValueError("Expected a frozen K72 D2 checkpoint on the 37x37 lattice")
    if image.shape != (1, 3, 518, 518) or len(refs) != 2:
        raise ValueError("Expected one letterboxed image and two recipients")
    a, b = refs
    if (a["ann_id"] == b["ann_id"] or a["text"].casefold() == b["text"].casefold()
            or iou(a["box"], b["box"]) >= 0.5):
        raise ValueError("Expected a distinct, eligible RefCOCO pair")


def select(resampler, maps, k):
    """Audit the native device selection against stable CPU ranks at this K.

    At most 9 sites are excluded per pick. D2 cannot exhaust the lattice
    within 72 decisions. Each of the four maps must take exactly K/4 turns.
    """
    if maps.shape != (1, 4, 1369) or maps.dtype != torch.float32:
        raise ValueError("Expected four FP32 selector maps")
    host = maps.detach().cpu()
    if not torch.isfinite(host).all():
        raise ValueError("Nonfinite selector maps")
    ids = resampler.select(maps, k)
    reference = select_per_map_nms_batched(host, k, 37, 2)
    if ids.dtype != torch.long or not torch.equal(ids.cpu(), reference):
        raise ValueError("Ordered sites differ from the four-map D2 reference")
    return ids


def extract(model, image, prefix, ids):
    """Observe the actual sparse transformer input, before the media projection."""
    encoder = model.vision_encoder
    k = ids.shape[1]
    seen = []

    def observe(_module, args):
        seen.append(tuple(args[0].shape))

    with encoder.extractor.model.blocks.register_forward_pre_hook(observe):
        media = model.resampler.extract_sites(image, encoder, prefix, ids)
    if prefix.shape[:2] != (1, 5) or seen != [(1, 5 + k, prefix.shape[2])]:
        raise ValueError("Expected a single DINOv2 sequence of five prefixes plus K sites")
    if media.shape != (1, k, model.config.llm_hidden_size) or not torch.isfinite(media).all():
        raise ValueError("Invalid projected visual sequence")
    return media


@contextmanager
def decoder_lengths(model):
    """Observe actual uncached decoder inputs after visual marker expansion."""
    lengths = []

    def observe(_module, _args, kwargs):
        shape = kwargs["inputs_embeds"].shape[:2]
        # Transformers may omit an all-ones mask for an unpadded prompt.
        mask = kwargs["attention_mask"]
        if shape[0] != 1 or (mask is not None and shape != mask.shape):
            raise ValueError("Invalid decoder mask or batch shape")
        lengths.append(shape[1])

    with model.language_model.register_forward_pre_hook(observe, with_kwargs=True):
        yield lengths


def inside(frame, box, ids=None):
    """Half-open boxes and patch centers in the actual rounded 518px letterbox."""
    left, top, right, bottom = frame.project(box)
    if ids is None:
        axis = range(7, 518, 14)
        return sum(left <= x < right for x in axis) * sum(top <= y < bottom for y in axis)
    return sum(left <= 14*(i % 37)+7 < right and top <= 14*(i // 37)+7 < bottom for i in ids)


def geometry(frame, target, donor, selected, own, other):
    """All K sites remain in the primary denominator, including padding.

    Valid-only measures are undefined for zero valid sites. Area refers to
    continuous image area. Grid availability counts discrete valid centers.
    Overlapping boxes can both contain the same center.
    """
    k = len(selected)
    whole = (0, 0, frame.width, frame.height)
    valid = inside(frame, whole, selected)
    lattice = inside(frame, whole)
    shared = len(set(own).intersection(other))
    result = dict(valid_count=valid, padding_count=k-valid, padding_fraction=1-valid/k,
                  valid_grid_count=lattice, no_valid_sites=valid == 0,
                  center_fraction=inside(frame, (frame.width/4, frame.height/4,
                                                 3*frame.width/4, 3*frame.height/4), selected)/k,
                  jaccard=shared/(2*k-shared), turnover_fraction=(k-shared)/k,
                  order_changed=own != other, set_changed=shared != k)
    for name, box in (("target", target), ("donor", donor)):
        x, y, right, bottom = box
        if not (0 <= x < right <= frame.width and 0 <= y < bottom <= frame.height):
            raise ValueError("Invalid reference geometry")
        count = inside(frame, box, selected)
        possible = inside(frame, box)
        area = (right-x)*(bottom-y)/(frame.width*frame.height)
        result[name+"_count"] = count
        result[name+"_fraction"] = count/k
        result[name+"_area_fraction"] = area
        result[name+"_grid_count"] = possible
        result[name+"_reachable"] = possible > 0
        result[name+"_valid_fraction"] = count/valid if valid else None
        result[name+"_area_excess"] = count/valid - area if valid else None
        result[name+"_grid_excess"] = count/valid - possible/lattice if valid else None
    result["hit"] = result["target_count"] > 0
    result["target_minus_donor"] = (result["target_count"]-result["donor_count"])/k
    return result


def mean_defined(values):
    """Average within a recipient group or across images with defined support."""
    defined = [x for x in values if x is not None]
    return math.fsum(defined) / len(defined) if defined else None


def panel_size(rows):
    """Reject repeat photos or reused recipients before weighting images equally."""
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("Repeated RefCOCO image")
    pairs = 0
    for row in rows:
        used = set()
        for pair in row["pairs"]:
            if (len(pair) != 2 or any(type(i) is not int or not 0 <= i < len(row["expressions"]) for i in pair)
                    or pair[0] == pair[1] or used.intersection(pair)):
                raise ValueError("Invalid or repeated pair indices")
            used.update(pair)
            pairs += 1
    return pairs


def summarize(report, key, totals, rows_sha256):
    """Diagnostics use equal image weights and cannot promote a checkpoint."""
    k = report["inference_k"]
    report["means"][key] = {
        f"{condition}/{metric}": mean_defined(values)
        for (condition, metric), values in totals.items()
    }
    report["checks"][key] = dict(
        anchor_k=TRAINING_K, native_parity_recipients=2, rows_sha256=rows_sha256,
        vit_tokens=5+k, media_tokens=k,
        valid_support_images={
            condition: sum(x is not None for x in values)
            for (condition, metric), values in totals.items() if metric == "target_valid_fraction"
        })
    report["matched_minus_swapped"][key] = {
        metric: mean_defined([a-b for a, b in zip(totals["matched", metric],
                                                 totals["swapped", metric], strict=True)])
        for metric in ("hit", "target_fraction", "donor_fraction", "target_minus_donor",
                       "padding_fraction", "valid", "iou", "correct", "margin_nats")
    }
