"""Frozen geometry-only coverage on previously used UNC engineering inputs."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
import argparse
from pathlib import Path
from statistics import fmean

import torch

from textaware.refcoco import Frame, load_manifest, iou, digest, pixels
from textaware.synthetic_reader import _overlaps
from textaware.refcoco_menu import (build_menu, require, preview_and_teacher, valid_sites,
                                   validate_menu, _draw)
from tools.probe_reader_factorial import TEACHER, fixture_model

AUDIT = "239a4cc145f3368e92dab1ca43ae0f9ebb8ab2fac181766d885ce26822586d73"
MANIFEST = "c0014117d7937cd0f5be013cafa3afa669ff3147bc04513ce30f7adcd9cd8a12"


def distinct(row):
    boxes = {}
    for ref in row["expressions"]:
        k = ref["ann_id"]
        require(boxes.setdefault(k, ref["box"]) == ref["box"], "conflicting reference geometry")
    return boxes


def probe(frame, box, core, tail, random):
    """The decoder and expression do not participate in the teacher ranking."""
    valid = set(valid_sites(frame))
    require(len(core) == len(set(core)) == 68 and valid.issuperset(core), "core error")
    pool = valid.difference(core)
    for sites in (tail, random):
        require(len(sites) == len(set(sites)) == 4 and pool.issuperset(sites), "addition error")
    weights, scale = _overlaps(frame, tuple(box))
    require(sum(weights.values()) == scale > 0, "lost reference area")
    order = sorted(pool, key=lambda i: (-weights.get(i, 0), i))
    oracle = tuple(sorted(order[:4]))
    support = valid.intersection(weights)
    left = pool.intersection(weights)
    require(len(left) >= max(0, len(support)-68), "impossible overlap count")

    def area(sites):
        return float(Fraction(sum(weights.get(i, 0) for i in sites), scale))

    gain = area(oracle)
    require(gain >= max(area(tail), area(random)), "oracle ranking drift")
    return dict(core=area(core), default_gain=area(tail), random_gain=area(random),
                oracle_gain=gain, expected_random=4*area(pool)/len(pool),
                saturated=int(bool(support) and not left), no_overlap=int(not support),
                shortfall=int(len(left)<4), independent_support=int(len(support)>=72),
                available=len(left), unreachable=1.-area(valid)), oracle


def summary(rows):
    require(bool(rows), "empty cohort")
    # No image reweighting until after the per-object statistics have been computed.
    cells = [row for image in rows for row in image]
    require(all(rows), "missing photo")
    means = {field: fmean(row[field] for row in cells) for field in cells[0]}
    by_photo = {field:fmean(fmean(r[field] for r in image) for image in rows) for field in cells[0]}
    counts = {field:sum(row[field] for row in cells)
              for field in ("saturated","no_overlap","shortfall","independent_support")}
    return dict(photos=len(rows), targets=len(cells), counts=counts,
                object_mean=means, photo_mean=by_photo)


def public_summary(groups):
    # Suppress statistics in both arms of every size split. Otherwise subtraction
    # could recover a singleton's measurements from the overall statistic.
    result = {"all": summary(groups["all"])}
    for k in ("small","larger","small_projected","larger_projected"):
        group = groups.get(k, [])
        result[k] = dict(photos=len(group), targets=sum(map(len,group)))
    return result


@torch.inference_mode()
def run(data, teacher):
    require(digest(data/"audit.json")==AUDIT and digest(data/"engineering.jsonl")==MANIFEST,
            "engineering split changed")
    rows = load_manifest(data, "engineering")
    require(len(rows)==32 and sum(len(r["expressions"]) for r in rows)==205,
            "historical roster changed")
    model = fixture_model(teacher)
    groups = defaultdict(list)
    require(len({r["image_id"] for r in rows})==32, "repeated engineering image")
    mapping = {}
    for row in rows:
        for ref in row["expressions"]:
            key = (row["image_id"], ref["ann_id"])
            require(mapping.setdefault(ref["ref_id"], key) == key, "inconsistent referent")
    require(len(mapping)==len(set(mapping.values()))==74, "referent alias")
    pair_counts = defaultdict(int)
    for row in rows:
        frame = Frame(*row["size"])
        key = "refcoco-engineering:" + str(row["image_id"])
        _, _, scores = preview_and_teacher(model, pixels(data,row)[None])
        plan = build_menu(scores, frame, image_key=key, seed=42)
        validate_menu(plan,frame,image_key=key,seed=42)
        core = plan["core"]
        control = _draw(set(valid_sites(frame))-set(core),key,42,"engineering-coverage")
        per_photo = defaultdict(list)
        choices = {}
        for k,box in distinct(row).items():
            result, choices[k] = probe(frame, box, core, plan["options"][0], control)
            per_photo["all"].append(result)
            small = (box[2]-box[0])*(box[3]-box[1]) < 9216
            per_photo["small" if small else "larger"].append(result)
            w,h,_,_ = frame.layout
            projected = (box[2]-box[0])*(box[3]-box[1])*w*h/(frame.width*frame.height)
            per_photo["small_projected" if projected < 9216 else "larger_projected"].append(result)
        for group, records in per_photo.items():
            groups[group].append(records)
        for i,j in row["pairs"]:
            a,b = (row["expressions"][idx] for idx in (i,j))
            same = choices[a["ann_id"]] == choices[b["ann_id"]]
            pair_counts["pairs"] += 1
            pair_counts["distinct"] += int(not same)
            if iou(a["box"],b["box"])==0:
                pair_counts["zero_overlap"] += 1
                pair_counts["zero_overlap_distinct"] += int(not same)
    results = public_summary(groups)
    require(results["all"]["targets"]==74 and pair_counts["pairs"]==85, "denominator drift")
    return dict(scope="previous engineering inputs only", seed=42, teacher=TEACHER,
                panel_access=False, training_updates=0, reader_calls=0, release=False,
                by_size=results, pair_counts=dict(pair_counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--engineering",type=Path,required=True)
    parser.add_argument("--teacher",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.engineering,args.teacher),allow_nan=False,sort_keys=True))


if __name__ == "__main__":
    main()
