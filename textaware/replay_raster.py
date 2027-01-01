"""Check four-patch replay at rendered and pre-attention boundaries. No decoder."""
from __future__ import annotations

import torch

from textaware import refcoco_menu as menu
from textaware.variance_cells import physical


def check_render(frame, core, tail, source, enlarged, mixed):
    """Build an independent raster mask by slicing rectangles, without token order."""
    for tensor in (source, enlarged, mixed):
        menu._image(tensor, 518)
    valid = set(menu.valid_sites(frame))
    menu.require(len(core) == 68 and len(tail) == 4 and len(set(core+tail)) == 72
                 and all(type(i) is int and i in valid for i in core+tail), "invalid raster IDs")
    mask = torch.zeros((518, 518), dtype=torch.bool, device=source.device)
    for site in tail:
        row, col = divmod(site, 37)
        mask[row*14:(row+1)*14, col*14:(col+1)*14] = True
    menu.require(mask.sum().item() == 784, "wrong area")
    menu.require(torch.equal(mixed[..., mask], enlarged[..., mask]), "replacement drift")
    menu.require(torch.equal(mixed[..., ~mask], source[..., ~mask]), "unselected pixel changed")
    # An identical replay is a valid null contrast. Never require 784 observed differences.
    return int((source != mixed).any(dim=1).sum().item())


def check_tokens(rows, prefix_sha):
    menu.require(set(rows) == set(menu.PAYLOADS), "missing H, R or R4")
    menu.require(all(r["prefix_sha256"] == prefix_sha for r in rows.values()),
                 "global prefix changed")
    menu.require(rows["R4"]["core_sha256"] == rows["H"]["core_sha256"],
                 "replay changed core tokens")
    menu.require(rows["R4"]["additions_sha256"] == rows["R"]["additions_sha256"],
                 "addition source changed")


@torch.inference_mode()
def inspect(model, image, frame, key):
    preview, prefix, scores = menu.preview_and_teacher(model, image)
    original = (menu.tensor_sha(image), menu.tensor_sha(preview), menu.tensor_sha(prefix))
    plan = menu.build_menu(scores, frame, image_key=key, seed=42)
    menu.validate_menu(plan, frame, image_key=key, seed=42)
    cases = []
    for layout, tail in zip(plan["layouts"], plan["options"], strict=True):
        menu.require(layout == sorted(plan["core"]+tail), "wrong site order")
        h_sha = None
        for mode in menu.MODES:
            rendered = {name:menu.payload_image(image,preview,tail,payload=name,interpolation=mode)
                        for name in menu.PAYLOADS}
            expected = torch.nn.functional.interpolate(preview.float(), size=(518, 518),
                                                         mode=mode, align_corners=False)
            menu.require(torch.equal(rendered["H"], image) and torch.equal(rendered["R"], expected),
                         "source or enlarged preview changed")
            changed = check_render(frame,plan["core"],tail,image,rendered["R"],rendered["R4"])
            traces = {k:physical(model,pixels,prefix,layout,tail)[1] for k,pixels in rendered.items()}
            check_tokens(traces, original[2])
            if h_sha is not None:
                menu.require(traces["H"] == h_sha, "changing interpolation changed original media")
            h_sha = traces["H"]
            cases.append(dict(interpolation=mode, changes=changed, interleaved=layout[-4:] != tail))
    menu.require(original == (menu.tensor_sha(image), menu.tensor_sha(preview), menu.tensor_sha(prefix)),
                 "source mutation")
    return cases
