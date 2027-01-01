"""Issue #80 physical patch-by-prefix intervention. No reader, targets or release."""
from __future__ import annotations

import torch

from textaware import refcoco_menu as menu
from textaware.variance_cells import physical


def check_cross(records, prefix_r, prefix_d):
    """Validate at the extractor input. A transformer's final states may mix sources."""
    menu.require(set(records) == {"RR", "DR", "RD", "DD"}, "incomplete crossing")
    menu.require(prefix_r != prefix_d, "unidentifiable prefixes")
    for key, expected in (("RR", prefix_r), ("DR", prefix_r), ("RD", prefix_d), ("DD", prefix_d)):
        menu.require(records[key]["prefix_sha256"] == expected, "incorrect prefix source")
    for name in ("core_sha256", "additions_sha256"):
        for a, b in (("RR", "RD"), ("DR", "DD")):
            menu.require(records[a][name] == records[b][name], "pixel drift under prefix change")
    signature = lambda key: (records[key]["core_sha256"], records[key]["additions_sha256"])
    menu.require(signature("RR") != signature("DR"), "indistinguishable patch inputs")


@torch.inference_mode()
def cross(model, recipient, donor, frame, donor_frame, image_key):
    """First letter specifies pixels, second specifies prefix. Never rerank on the donor."""
    menu._image(recipient, 518)
    menu._image(donor, 518)
    menu.require(not model.training and recipient.device == donor.device, "frozen paired inputs")
    menu.require(frame.layout == donor_frame.layout, "different letterbox")
    _, a, scores = menu.preview_and_teacher(model, recipient)
    _, b, _ = menu.preview_and_teacher(model, donor)
    plan = menu.build_menu(scores, frame, image_key=image_key, seed=42)
    menu.validate_menu(plan, frame, image_key=image_key, seed=42)
    sites, extra = plan["layouts"][0], plan["options"][0]
    fixed = tuple(sites)
    media, provenance = {}, {}
    for key, source, summary in (("RR", recipient, a), ("DR", donor, a),
                                 ("RD", recipient, b), ("DD", donor, b)):
        media[key], provenance[key] = physical(model, source, summary, list(fixed), list(extra))
    check_cross(provenance, menu.tensor_sha(a), menu.tensor_sha(b))
    return fixed, media, provenance


def contrasts(values):
    """Per-request values only. Aggregate RR minus DR in reciprocal blocks."""
    menu.require(set(values) == {"RR", "DR", "RD", "DD"}, "incomplete cells")
    rr, dr, rd, dd = (values[k] for k in ("RR", "DR", "RD", "DD"))
    return dict(patches=rr-dr, prefix=rr-rd, interaction=(rr-dr)-(rd-dd))


def coverage(frame, box, core, target):
    """Count positive-overlap sites using exact integer intersections."""
    from textaware.variance_cells import axes

    w, h, left, top = frame.layout
    xs = axes(box[0], box[2], frame.width, w, left)
    ys = axes(box[1], box[3], frame.height, h, top)
    valid = set(menu.valid_sites(frame))
    menu.require(len(core) == len(set(core)) == 68 and len(target) == len(set(target)) == 4
                 and set(core).isdisjoint(target) and set(core+target) <= valid, "invalid sites")
    gain = {i: xs[i % 37]*ys[i // 37] for i in valid}
    positive = {i for i in valid if gain[i] > 0}
    available = positive.difference(core)
    best = sorted(valid.difference(core), key=lambda i: (-gain[i], i))[:4]
    menu.require(sorted(best) == target, "addition ranking changed")
    return dict(no_valid_overlap=not positive, saturated=bool(positive) and not available,
                useful=len(positive.intersection(target)), shortage=len(available) < 4)
