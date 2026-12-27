"""Verify #74 sampling, sealed historical inputs and receipts off the accelerator.

Use a private CPU process. Only study-level timings, counts and commitments
may be exported. Never release prompts, examples, row outcomes or batch files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import time

from textaware.refcoco import Frame
from tools import report_refcoco_donor_sites as audit
from tools import run_refcoco_donor_sites as runner
from tools.verify_refcoco_decoder import _check, _fp
from tools.time_refcoco_donor_probe import rounds, INPUT, SMOKE

PROBE_CODE = "adc68f2e9ee9bc4ad615e272506f0e9e7fd7a11ef01cc571364d5c39634adc55"
SOURCE = "23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd"
MIX = (0.04, 0.06, 0.09)


def counts(panel, tag, tasks):
    total = Counter(fresh=0, reused=0, likelihoods=0, directed=0, regenerated=0)
    for i, j in tasks:
        for s in (0,1):
            row, target, foil, extra = audit.target_info(panel, i, j, s)
            previous = panel.history[tag, i, j, s][1]
            _check((previous is not None) == tag.endswith("D"), "Wrong generation provenance")
            anchor = previous is not None and i//4 < 8 and j == 0
            frame = Frame(*row["size"])
            distinct = {frame.encode(r["box"]) for r in (target, foil, extra) if r is not None}
            saved = len(audit.REUSED) if previous is not None and not anchor else 0
            total.update(fresh=len(audit.CELLS)-saved, reused=saved,
                         likelihoods=len(distinct)*len(audit.CELLS), directed=1,
                         regenerated=len(audit.REUSED) if anchor else 0)
    return total


def mix_ratio(costs, chosen, weights, alpha):
    """Forecast synchronous work if a likelihood call costs alpha scalar generations."""
    def work(n):
        return max(s[n]["fresh"]+alpha*s[n]["likelihoods"] for s in costs if n < len(s))
    true = sum(map(work, range(max(map(len,costs)))))
    sampled = sum(work(n)*w for n,w in zip(chosen,weights,strict=True))
    return true/sampled


def plan(panel):
    work = audit.plan(panel,False,4)
    chosen, inside = rounds(work)
    n_full = max(map(len,work))
    _check(list(map(len,work)) == [317,323,316,312] and chosen == [0,51,98,155,205,227,274,312,322],
           "Shards or timing schedule changed")
    weights = [1,*inside,5,11]
    occupancy = Counter(sum(n < len(w) for w in work) for n in range(n_full))
    total = {"probe":Counter(), "full":Counter()}
    summary = {"fits":{}, "weights":weights,"sample":chosen,"rounds":n_full,
               "full_rounds_by_active_ranks":dict(sorted(occupancy.items())),
               "photos":len(panel.rows),"donor_blocks":len(set(panel.groups.tolist())),
               "pairs":sum(sum(map(len,s)) for s in work), "seeds":[42,43],"k":72,
               "width":4, "conditions":len(audit.CELLS)}
    for tag in audit.TAGS:
        costs = [[counts(panel,tag,tasks) for tasks in w] for w in work]
        full = sum((c for w in costs for c in w), Counter())
        probe = sum((w[n] for w in costs for n in chosen if n < len(w)),Counter())
        for c,what in ((full,"full"),(probe,"probe")):
            c["outcomes"] = c["fresh"]+c["reused"]
            c["batches"] = sum(len(w) if what == "full" else sum(n<len(w) for n in chosen) for w in work)
            _check(c["outcomes"] == c["directed"]*len(audit.CELLS), "Wrong outcome count")
            total[what].update(c)
        summary["fits"][tag] = dict(full=dict(full),probe=dict(probe),
            work_ratios={str(a):mix_ratio(costs,chosen,weights,a) for a in MIX})
    for label, expected in (("full",(40544,527072,466640,60432,1070004,5072,384)),
                            ("probe",(1008,13104,11676,1428,26624,128,84))):
        r = total[label]
        actual=tuple(r[k] for k in ("directed","outcomes","fresh","reused","likelihoods","batches","regenerated"))
        _check(actual==expected, "Unexpected structural call counts "+label+" "+str(actual))
        summary[label] = dict(r)
    return work,summary


def verify(args, panel, work, schedule, cpu_seconds):
    root = args.probe
    audit.private(root,True)
    reg = audit.read(root/"registration.json")
    chosen = schedule["sample"]
    from tools import time_refcoco_donor_probe
    code = Path(time_refcoco_donor_probe.__file__)
    _check(hashlib.sha256(code.read_bytes()).hexdigest()==reg["code_sha256"]==PROBE_CODE,
           "Timing code differs")
    authority = runner.registration(args, panel, reg["version"])
    exp = dict(schema="timing-probe-v1",study_fingerprint=_fp(authority),
                code_sha256=PROBE_CODE,sample=chosen,weights=schedule["weights"][1:7],
                seeds=[42,43],version=reg["version"],smoke=SMOKE,width=4,
                shards=[list(map(len,tasks)) for tasks in work])
    _check(_fp(exp)==_fp(reg) and authority["smoke_sha256"]==SMOKE, "Smoke or registration differs")
    _check(not (root/"complete.json").exists() and not any(root.glob("*/rank-*/conflict-*")),
           "Wrong output tree or unclean probe")
    rc,elapsed=map(int,root.with_suffix(".status").read_text().split())
    _check(rc==0 and elapsed>0, "Unfinished or failed probe")
    ranks=[audit.read(root/f"rank-{i}-times.json") for i in range(4)]
    _check(all(r["registration"]==_fp(reg) and r["rank"]==i and
               set(r["fits"])==set(audit.TAGS) for i,r in enumerate(ranks)), "Timing registration changed")
    files={}
    seen=0
    stops, ordinary = set(), set()
    for tag in audit.TAGS:
        for i,rank in enumerate(ranks):
            folder=root/tag/f"rank-{i}"
            audit.private(folder,True)
            timing = audit.read(folder/"timing.json")
            _check(_fp(timing)==_fp(rank["fits"][tag]) and
                   [t["n"] for t in timing["rounds"]]==chosen,"Timing mismatch")
            expected={"timing.json"}
            for t in timing["rounds"]:
                n=t["n"]
                tasks=work[i][n] if n<len(work[i]) else []
                _check(len(tasks)==t["pairs"], "Partial batch")
                if not tasks:
                    _check(t["disk"]==t["score"]==t["commit"]==0, "Phantom work")
                    continue
                path,key=audit.paths(root,reg,tag,i,n,tasks)
                expected.add(path.name)
                rows=audit.load_batch(path,key,panel,tag,tasks,stops,ordinary)
                _check(t["disk"]==path.stat().st_size,"Size drift")
                if n==0:
                    audit.check_overlap(authority,tag,i,rows)
                seen+=len(rows)
                files[f"{tag}-{i}-{n}"]=hashlib.sha256(path.read_bytes()).hexdigest()
            _check(set(p.name for p in folder.iterdir())==expected,"Missing or extra files")
    _check(seen==ranks[0]["checked"]==schedule["probe"]["directed"] and
           len(files)==schedule["probe"]["batches"] and _fp(files)==ranks[0]["replay_digest"],
           "Missing or invalid timing evidence")
    record=dict(protocol="frozen-timing-only-v1",commit=SOURCE,registration=_fp(reg),versions=reg["version"],
                receipts=_fp(files),source_sha256=PROBE_CODE,input_sha256=INPUT,smoke_sha256=SMOKE,
                setup_s=max(r["setup"] for r in ranks), elapsed_s=elapsed,
                shell_started_unix=int(root.with_suffix(".start").read_text()),
                longest_process_s=max(r["total"] for r in ranks),
                recheck_s=ranks[0]["recheck"], inspection_s=ranks[0]["inspect"],
                cpu_rebind_s=cpu_seconds, fits={}, training_updates=0, fresh_panel_scored=False,
                full_replay_launched=False, calibrated_on_historical_data_only=True)
    for tag in audit.TAGS:
        fits=[r["fits"][tag] for r in ranks]
        info=dict(restore_s=max(x["restore"] for x in fits),
                  release_s=max(x["release"] for x in fits), rounds=[])
        for n, column in zip(chosen,zip(*(f["rounds"] for f in fits),strict=True),strict=True):
            info["rounds"].append(dict(n=n, pairs=sum(t["pairs"] for t in column),
                  active=sum(t["pairs"]>0 for t in column),wall_s=max(t["wall"] for t in column),
                  max_score_s=max(t["score"] for t in column),
                  max_commit_s=max(t["commit"] for t in column),
                  disk_bytes=sum(t["disk"] for t in column)))
        record["fits"][tag]=info
    return record


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    audit.source_args(p)
    p.add_argument("--probe", type=Path)
    p.add_argument("--smoke-root", type=Path)
    p.add_argument("--schedule", required=True, type=Path)
    p.add_argument("--output", type=Path)
    args=p.parse_args()
    args.smoke=False
    args.full=True
    args.pairs_per_batch=4
    started=time.perf_counter()
    panel=audit.inputs(args)
    cpu_seconds=time.perf_counter()-started
    _check(_fp(panel.pins)==INPUT, "Changed historical inputs")
    work,schedule=plan(panel)
    text=json.dumps(schedule,sort_keys=True,allow_nan=False,indent=2)+"\n"
    if args.schedule.exists():
        _check(not args.schedule.is_symlink() and args.schedule.read_text()==text,"Schedule changed")
    else:
        with args.schedule.open("x") as f:
            f.write(text)
    print("Verified workload", schedule["full"], schedule["probe"],flush=True)
    if args.probe is None:
        _check(not args.output and not args.smoke_root,"Use census-only mode or provide the probe")
        return
    _check(args.output and args.smoke_root,"Need smoke root and unused output")
    result=verify(args,panel,work,schedule,cpu_seconds)
    with args.output.open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("Verified timing receipts",schedule["probe"]["batches"],result["registration"])


if __name__=="__main__":
    main()
