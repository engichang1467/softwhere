"""Numeric telemetry for one already-launched, serial historical replay.

No scoring or launch capability. Only committed filename counts and numeric
tpu-top readings are retained. Never interpret a receipt as an accuracy result.
"""
from __future__ import annotations
from tracking74 import BASE, PIN, TAGS, PROGRESS_ID, guard, metadata, session, start
from datetime import datetime,timezone
from pathlib import Path
from statistics import median
import json
import os
import re
import subprocess
import time

SIZES=(317,323,316,312)
TAIL=(3,2,3,4)
READING=re.compile(r"^.\s*TPU\s+(\d+)\s+[^%]*?(\d+(?:\.\d+)?)%[^%]*?(\d+(?:\.\d+)?)%[^%]*?(\d+(?:\.\d+)?)%")
CELL=re.compile(r"^batch-(\d{6})\.json$")


def sample():
    x=subprocess.run(["tmux","capture-pane","-pt","tpu-top:"],text=True,
                     capture_output=True,check=True,timeout=5)
    rows={}
    for line in x.stdout.splitlines():
        matched=READING.match(line)
        if matched:
            rows[int(matched[1])]=list(map(float,matched.groups()[1:]))
    guard(set(rows)=={0,1,2,3} and all(0<=x<=100 for row in rows.values() for x in row))
    return [rows[i] for i in range(4)]


def progress(root):
    counts={}
    guard(not any(root.glob("*/rank-*/conflict-*")),"Conflict marker")
    for tag in TAGS:
        pairs=0
        fragments=0
        for i,size in enumerate(SIZES):
            folder=root/tag/f"rank-{i}"
            if not folder.exists():
                continue
            guard(folder.is_dir() and not folder.is_symlink())
            hits=[]
            for f in folder.glob("batch-*.json"):
                m=CELL.fullmatch(f.name)
                guard(m and f.is_file() and not f.is_symlink() and f.stat().st_size>0)
                hits.append(int(m[1]))
            count=len(hits)
            guard(count<=size and sorted(hits)==list(range(count)),"Non-contiguous receipts")
            fragments+=count
            pairs+=4*count-(4-TAIL[i] if count==size else 0)
        counts[tag]=(fragments,pairs)
    return counts


def snapshot(root,stamp,begin,buffer):
    items=progress(root)
    n=sum(v[0] for v in items.values())
    pairs=sum(v[1] for v in items.values())
    m={"progress/rank_receipts":n,"progress/total_receipts":5072,"progress/elapsed_s":round(stamp-begin),
       "progress/committed_requests":pairs*2,"progress/committed_outcomes":pairs*26,
       "progress/percent":100*pairs/20272,"progress/optimizer_updates":0}
    for tag,(nr,_) in items.items():
        m["progress/"+tag[-1]+tag[:2]+"_receipts"]=nr
    if buffer:
        for i in range(4):
            h,mxu,duty=zip(*(s[i] for s in buffer))
            for k,v in (("hbm_max_pct",max(h)),("hbm_pct",median(h)),("mxu_pct",median(mxu)),
                        ("duty_pct",median(duty))):
                m["display/rank"+str(i)+"_"+k]=v
        m["display/samples"]=len(buffer)
    return m


def main():
    os.umask(0o077)
    root=BASE/"frozen"
    begin=float((BASE/"initial.start").read_text())
    limit=begin+110*3600
    end=BASE/"initial.status"
    while not (root/"registration.json").is_file() and time.time()<begin+600 and not end.exists():
        time.sleep(3)
    metadata(root)
    kwargs=dict(registration_sha256=PIN,scoring="aggregate counts only",panel_photos=1538,
                committed_pairs_per_fit=5068,conditions=13,budget=72,checkpoint_update=128,
                monitor="tpu-top percentages every 5 seconds when available")
    last_log=0
    window=[]
    with session(), start(PROGRESS_ID,"#74 · frozen donor replay progress","replay-progress",
                          resume="allow",config=kwargs) as run, \
            (BASE/"telemetry.jsonl").open("a",buffering=1) as stream:
        while time.time()<limit:
            done=end.is_file()
            stamp=time.time()
            try:
                levels=sample()
            except Exception:
                levels=None
            if levels is not None:
                window.append(levels)
                stream.write(json.dumps({"time_utc":datetime.now(timezone.utc).isoformat(),
                                         "hbm_mxu_duty_pct":dict(enumerate(levels))})+"\n")
            if stamp-last_log>=60 or done:
                record=snapshot(root,stamp,begin,window)
                run.log(record)
                print("COUNTS",record["progress/rank_receipts"],record["progress/committed_outcomes"],
                      record.get("display/samples",0),flush=True)
                window.clear()
                last_log=stamp
            if done:
                rc=int(end.read_text().split()[0])
                run.summary["launcher_exit"]=rc
                run.summary["is_accuracy_report"]=False
                guard(rc==0 and record["progress/rank_receipts"]==5072 and
                      record["progress/committed_outcomes"]==527072,"Incomplete launch")
                return
            time.sleep(5)
        raise RuntimeError("Telemetry deadline reached")


if __name__=="__main__":
    main()
