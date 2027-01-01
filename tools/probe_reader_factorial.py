"""Probe the frozen extractor with deterministic artificial images. No data entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from textaware.reader_factorial import cross, coverage
from textaware.refcoco import Frame, digest
from textaware.refcoco_menu import require, tensor_sha
from textaware.variance_cells import extras, physical

TEACHER = "14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1"


class BareExtractor:
    def extract_sites(self, image, encoder, prefix, ids):
        return encoder.extractor(image.float(), prefix, ids, return_sparse=True)


def fixture_model(path):
    from textaware.vision import FrozenLookWhere
    require(digest(path) == TEACHER, "teacher changed")
    cfg = SimpleNamespace(lookwhere_checkpoint=str(path), softwhere_topk_patches=72)
    vision = FrozenLookWhere(cfg).eval()
    width = vision.extractor.model.embed_dim
    return SimpleNamespace(vision_encoder=vision, training=False,
                           config=SimpleNamespace(llm_hidden_size=width), resampler=BareExtractor())


def patterns(frame):
    pixels = torch.zeros(2, 3, 518, 518)
    w, h, x, y = frame.layout
    gen = torch.Generator().manual_seed(42)
    pixels[:, :, y:y+h, x:x+w] = torch.randn(2, 3, h, w, generator=gen)
    return pixels.split(1)


@torch.inference_mode()
def exercise(model):
    from textaware.refcoco_menu import preview_and_teacher
    cases, overlaps = [], []
    for frame in (Frame(518,518), Frame(518,350), Frame(350,518)):
        pair = patterns(frame)
        for i in (0, 1):
            x, d = pair[i], pair[1-i]
            key = f"artificial-{frame.width}-{frame.height}-{i}"
            ids, media, audit = cross(model, x, d, frame, frame, key)
            again, repeated, _ = cross(model, x, d, frame, frame, key)
            require(ids == again and all(torch.equal(media[k], repeated[k]) for k in media),
                    "repeated crossing changed")
            _, prefix, scores = preview_and_teacher(model, x)
            from textaware.variance_cells import site_plan
            core, _ = site_plan(scores, frame, key)
            picks = []
            controls = []
            for box in ([0,0,19,19], [frame.width-19,frame.height-19,frame.width,frame.height]):
                targets, control = extras(frame, core, box, key)
                overlaps.append(coverage(frame, box, core, targets))
                controls.append(control)
                for tail in (targets, control):
                    _, witness = physical(model, x, prefix, sorted(core+tail), tail)
                    require(witness["prefix_sha256"] == tensor_sha(prefix)
                            and witness["core_sha256"] == audit["RR"]["core_sha256"],
                            "addition changed shared inputs")
                picks.append(targets)
            require(controls[0] == controls[1], "control depends on requested box")
            # A separate positive control places targets inside different unused sites.
            # It never replaces either of the original corner cases.
            from textaware.refcoco_menu import valid_sites
            pool = sorted(set(valid_sites(frame)).difference(core))
            w, h, left, top = frame.layout
            checks = []
            for sid in (pool[len(pool)//4], pool[3*len(pool)//4]):
                y, col = divmod(sid, 37)
                cx = round((col*14+7-left)*frame.width/w)
                cy = round((y*14+7-top)*frame.height/h)
                box = [cx-1,cy-1,cx+1,cy+1]
                chosen, _ = extras(frame, core, box, key)
                require(coverage(frame, box, core, chosen)["useful"] == 1 and sid in chosen,
                        "positive control missed")
                checks.append(chosen)
            require(checks[0] != checks[1], "positive controls coincided")
            cases.append(dict(ordered=len(ids)==len(set(ids))==72, repeatable=True,
                              distinct_target_groups=picks[0]!=picks[1],
                              unique_media=len({v["media_sha256"] for v in audit.values()})))
    return dict(source="artificial_patterns", teacher=TEACHER, exposures=len(cases),
                crossed_cells=4*len(cases), repeat_checks=4*len(cases), additions=4*len(cases),
                unique_layouts_valid=sum(c["ordered"] for c in cases),
                all_cells_distinct=sum(c["unique_media"] == 4 for c in cases),
                distinct_targets=sum(c["distinct_target_groups"] for c in cases),
                no_valid_overlap=sum(o["no_valid_overlap"] for o in overlaps),
                saturated=sum(o["saturated"] for o in overlaps),
                shortage=sum(o["shortage"] for o in overlaps),
                useful_additions=sum(o["useful"] for o in overlaps),
                corner_targets=len(overlaps), positive_control_differences=len(cases),
                real_photos=0, reader_calls=0, training_updates=0, gate_decision=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", required=True, action="store_true")
    parser.add_argument("--teacher", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(exercise(fixture_model(args.teacher)), sort_keys=True))


if __name__ == "__main__":
    main()
