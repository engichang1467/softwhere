"""Add a private ticket-to-mask lookup without exposing study roles or predictions.

The source is the exclusive UNC training projection. No model input is loaded.
The key is the queue's opaque ticket and the original order of its two targets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re

import numpy as np
from pycocotools import mask

from reserve import CANONICAL, pinned, raw, require, separate, sha

QUEUE = "82cedcc5471bcf4bde4db39d63165b7f69b44f0433b4bbf0a50b4bd7bcfc9035"


def target_mask(ref, choices, size):
    """A sentence may repeat within one target. A second matching target is fatal."""
    matching=[]
    for row in choices:
        x,y,w,h=row["bbox"]
        if ([x,y,x+w,y+h] == ref["box"] and
                ref["text"] in {s.strip() for s in row["sentences"]}):
            matching.append(row)
    require(len(matching)==1,"No unique image, expression and box join")
    record=matching[0]
    require(record["split"]=="train" and size==[record["width"],record["height"]],
            "Wrong split or frame")
    item, = record["segmentation"]
    require(set(item)=={"size","counts"} and item["size"]==size[::-1]
            and re.fullmatch("[0-o]+",item["counts"]), "Bad canonical RLE")
    binary=mask.decode(dict(size=item["size"],counts=item["counts"].encode("ascii")))
    require(list(binary.shape)==item["size"] and np.isin(binary,(0,1)).all(), "Invalid mask")
    ys=np.flatnonzero(binary.any(axis=1))
    xs=np.flatnonzero(binary.any(axis=0))
    require(len(xs)>0 and len(ys)>0 and
            [int(xs[0]),int(ys[0]),int(xs[-1])+1,int(ys[-1])+1]==ref["box"],
            "Decoded foreground and stored box disagree")
    return record["ann_id"], {"size":item["size"], "counts":item["counts"]}


def bind(ticket,rows):
    require(set(ticket)=={"ticket","image","sha256","size","expressions"}
            and re.fullmatch("[0-9a-f]{64}",ticket["ticket"])
            and re.fullmatch("[0-9a-f]{64}",ticket["sha256"])
            and re.fullmatch("[1-9][0-9]*[.]jpg",ticket["image"]),
            "Invalid or unblinded ticket")
    i=int(ticket["image"][:-4])
    require(rows and all(r["image_id"]==i for r in rows),"Wrong image")
    refs=ticket["expressions"]
    require(len(refs)==2 and all(set(r)=={"box","text"} for r in refs)
            and separate(refs[0]["box"],refs[1]["box"]), "Wrong target pair")
    a,b=[target_mask(r,rows,ticket["size"]) for r in refs]
    require(a[0]!=b[0],"Repeated target")
    return dict(ticket=ticket["ticket"],masks=[a[1],b[1]])


def main():
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("queue","canonical","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    root=args.output
    require(".." not in root.parts and not any(f.is_symlink() for f in (root,*root.parents)),
            "Unsafe path")
    queue=[json.loads(line) for line in pinned(args.queue,QUEUE).splitlines()]
    require(len(queue)==3888 and len({r["image"] for r in queue})==len(queue) and
            len({r["ticket"] for r in queue})==len(queue), "Queue coverage")
    ids={int(r["image"][:-4]) for r in queue}
    catalog=defaultdict(list)
    for line in pinned(args.canonical,CANONICAL).splitlines():
        row=json.loads(line)
        require(row["split"]=="train","Source drift")
        if row["image_id"] in ids:
            catalog[row["image_id"]].append(row)
    data=b"".join(raw(bind(r,catalog[int(r["image"][:-4])])) for r in queue)
    public=raw(dict(version="refclef-review-mask-lookup-v1",queue_sha256=QUEUE,
                    source_sha256=CANONICAL, private_masks_sha256=sha(data),
                    tickets=len(queue), unique_joins=2*len(queue), all_boxes_verified=True,
                    orientation="stored pixels, no EXIF transpose", semantic_review_complete=False,
                    training_cleared=False,scoring_cleared=False))
    files={"review-masks.jsonl":data, "lookup.json":public}
    if not args.verify:
        root.mkdir(mode=0o700,exist_ok=False)
        for k,b in files.items():
            with (root/k).open("xb") as f:
                f.write(b)
                f.flush()
                os.fsync(f.fileno())
    require(set(p.name for p in root.iterdir())==set(files) and
            not root.stat().st_mode&0o077,"Unexpected output")
    for k,b in files.items():
        require(pinned(root/k,sha(b))==b and not (root/k).stat().st_mode&0o077,
                "Changed or nonprivate handoff")
    print(public.decode(),end="")
    print("LOOKUP_RECEIPT",sha(public))


if __name__=="__main__":
    main()
