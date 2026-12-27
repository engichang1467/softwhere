"""Align sampled hardware display percentages with verified receipt counts.

No prompt, expression, prediction or trace is needed. The interval ends at a
separately verified performance-only snapshot; the last bins can be partial.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from statistics import median
import json
import math

from tracking74 import PIN,TAGS,guard,checked_json


def bins(points,stamp,duration,max_bins=84):
    guard(stamp>=duration>0 and 1<=max_bins<=200)
    width=max(60,60*math.ceil(duration/(max_bins*60)))
    rows=[[] for _ in range(math.ceil(duration/width))]
    last=None
    for second,stats in points:
        if not 0<=second<=duration:
            continue
        guard(last is None or second>last)
        last=second
        guard(len(stats)==4 and all(len(z)==3 and all(type(f) in (int,float) and 0<=f<=100 for f in z)
                                   for z in stats))
        rows[min(int(second//width),len(rows)-1)].append(stats)
    out=[]
    for i,pack in enumerate(rows):
        row=dict(t0=i*width,t1=min(duration,(i+1)*width),samples=len(pack))
        if pack:
            flat=[[triplet[c] for observation in pack for triplet in observation] for c in range(3)]
            row.update(hbm_pct=median(flat[0]),peak_display_pct=max(flat[0]),mxu_pct=median(flat[1]),
                       duty_pct=median(flat[2]),low_duty_pct=min(median(t[r][2] for t in pack) for r in range(4)),
                       high_duty_pct=max(median(t[r][2] for t in pack) for r in range(4)))
        out.append(row)
    return width,out


def load(p):
    with p.open("rb") as stream:
        for ln in stream:
            if not ln.endswith(b"\n"):
                break
            item=json.loads(ln)
            ts=datetime.fromisoformat(item["time_utc"]).timestamp()
            yield ts,[item["hbm_mxu_duty_pct"][str(i)] for i in range(4)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--snapshot",required=True,type=Path)
    p.add_argument("--work",required=True,type=Path)
    args=p.parse_args()
    s=checked_json(args.snapshot)
    guard(s["registration_sha256"]==PIN and s["stage"]=="performance_only" and s["prefix_verified"]
          and s["training_updates"]==s["conflicts"]==0 and sum(sum(v) for v in s["by_rank"].values())==s["rank_receipts"])
    begin=float((args.work/"initial.start").read_text())
    end=datetime.fromisoformat(s["snapshot_utc"]).timestamp()
    guard(abs(end-begin-s["elapsed_seconds"])<=2)
    width,series=bins(((t-begin,rows) for t,rows in load(args.work/"telemetry.jsonl")),end,end-begin)
    guard(0<=s["samples"]["samples"]-sum(v["samples"] for v in series)<=1)
    completed=[]
    for key in TAGS:
        for rank,count in enumerate(s["by_rank"][key]):
            for j in range(count):
                path=args.work/"frozen"/key/f"rank-{rank}"/f"batch-{j:06d}.json"
                guard(path.is_file() and not path.is_symlink())
                t=path.stat().st_mtime
                guard(begin<=t<end+1)
                completed.append(t-begin)
    completed.sort()
    for row in series:
        row["rank_receipts"]=sum(r<row["t1"] for r in completed)
    if series:
        series[-1]["rank_receipts"]=len(completed)
    print(json.dumps(dict(version="display-samples-v1",snapshot_utc=s["snapshot_utc"],
             committed_prefix=s["receipt_set_sha256"],bin_seconds=width,
             scope="tpu-top display percentages and verified receipt counts only",
             series=series),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
