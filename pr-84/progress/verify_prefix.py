"""Validate a fixed prefix of committed #74 receipts, without outcome analysis."""
from __future__ import annotations
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from statistics import median
import json
import math
import os
import time

from tracking74 import BASE,TAGS,PIN,SMOKE,INPUT,digest,fp,guard,metadata
from tools import report_refcoco_donor_sites as audit

def committed(root,work,stamp):
    inventory=[]
    for tag in TAGS:
        for rank,w in enumerate(work):
            d=root/tag/("rank-"+str(rank))
            if not d.is_dir():
                continue
            guard(not d.is_symlink())
            entries={p for p in d.glob("batch-*.json") if p.stat().st_mtime<=stamp}
            guard(len(entries)<=len(w) and entries=={d/f"batch-{i:06d}.json" for i in range(len(entries))})
            inventory.extend((tag,rank,i) for i in range(len(entries)))
    guard(inventory and not any(root.glob("*/rank-*/conflict-*")),"Empty or conflicting prefix")
    return inventory


def clock_samples(path,begin,end):
    grouped=[]
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            row=json.loads(line)
            t=datetime.fromisoformat(row["time_utc"]).timestamp()
            if t<begin or t>end:continue
            q=row["hbm_mxu_duty_pct"]
            values=[q[str(r)] for r in range(4)]
            guard(all(len(v)==3 and all(0<=j<=100 for j in v) for v in values))
            grouped.append((t,values))
    if not grouped:return None
    grouped.sort()
    ticks=[begin]+[t for t,_ in grouped]+[end]
    stats=[]
    for r in range(4):
        hb,mx,dt=zip(*(v[r] for t,v in grouped))
        stats.append([median(hb),max(hb),median(mx),median(dt)])
    return dict(samples=len(grouped),max_gap=round(max(b-a for a,b in zip(ticks,ticks[1:])),2),
                median_hbm_max_hbm_median_mxu_median_duty_pct=stats)


def audit_now(args):
    stamp=time.time()-2
    root=args.root
    begin=int((root.parent/"initial.start").read_text())
    guard(root.resolve()==root.absolute() and begin<stamp)
    reg=metadata(root)
    panel=audit.inputs(args)
    guard(fp(panel.pins)==INPUT)
    reg2=audit.registration(panel,False,4,reg["versions"],SMOKE,reg["smoke_overlap"])
    guard(fp(reg2)==PIN)
    work=audit.plan(panel,False,4)
    records=committed(root,work,stamp)
    counts={tag:[0,0,0,0] for tag in TAGS}
    table={tag:{} for tag in TAGS}
    directions=0
    manifest=[]
    stops,ordinary=set(),set()
    for tag,r,n in records:
        tasks=work[r][n]
        p,key=audit.paths(root,reg,tag,r,n,tasks)
        rows=audit.load_batch(p,key,panel,tag,tasks,stops,ordinary,manifest)
        if n==0:audit.check_overlap(reg,tag,r,rows)
        counts[tag][r]+=1
        directions+=len(rows)
        table[tag].setdefault(n,[]).append(p.stat().st_mtime)
    timings={}
    for tag in TAGS:
        ready=[]
        for n,slots in sorted(table[tag].items()):
            if len(slots)==sum(n<len(s) for s in work):
                guard(n==len(ready))
                ready.append(max(slots))
        diffs=[b-a for a,b in zip(ready,ready[1:312])]
        guard(all(x>0 for x in diffs))
        if ready:
            timings[tag]={"complete_rounds":len(ready),"median_gap_s":round(median(diffs),3) if diffs else None,
                "last_20_median_gap_s":round(median(diffs[-20:]),3) if diffs else None,
                "last_completion_s":round(ready[-1]-begin,2)}
    for previous,new in zip(TAGS,TAGS[1:]):
        if sum(counts[new])>0:guard(counts[previous]==reg["batches"])
    guard(not any(root.glob("*/rank-*/conflict-*")))
    return dict(stage="performance_only",registration_sha256=PIN,receipt_set_sha256=fp(manifest),
                snapshot_utc=datetime.fromtimestamp(stamp,timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                elapsed_seconds=round(stamp-begin),rank_receipts=len(records),total_receipts=5072,
                by_rank=counts,requests=directions,outcomes=directions*13,planned_outcomes=527072,
                prefix_verified=True,training_updates=0,conflicts=0,rounds=timings,
                samples=clock_samples(root.parent/"telemetry.jsonl",begin,stamp))


if __name__=="__main__":
    os.umask(0o077)
    parser=ArgumentParser(allow_abbrev=False)
    audit.source_args(parser)
    parser.add_argument("--root",required=True,type=Path)
    args=parser.parse_args()
    result=audit_now(args)
    print(json.dumps(result,allow_nan=False,sort_keys=True))
