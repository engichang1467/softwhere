"""Time a strict subset of the historical #84 runner. No fits, fresh panels or full launch."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
import os
from contextlib import ExitStack
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from tools import run_refcoco_donor_sites as runner
from tools import report_refcoco_donor_sites as audit
from tools.verify_refcoco_decoder import _fp, _check

SEED = 42
SMOKE = "6c3eed4248060c10dd4859820eb8d4d7c6eaf8819003561fbc3642cd27122643"
INPUT = "6146865125ce91e3a308b6d386e5d6fd1065bc35654a7c4d19f5ea38b93eeaa5"


def rounds(work):
    """One randomly positioned, reproducible round per contiguous sixth. Keep both tails."""
    low, high = min(map(len,work)), max(map(len,work))
    _check(low >= 200 and high - low > 1, "Unexpected donor panel")
    widths, selected = [], [0]
    for j in range(6):
        start, stop = 1 + (low-1)*j//6, 1 + (low-1)*(j+1)//6
        h = hashlib.sha256(f"donor-74/timing/{SEED}/{j}".encode()).digest()
        selected.append(start + int.from_bytes(h, "big") % (stop-start))
        widths.append(stop-start)
    selected.extend([low, high-1])
    _check(selected == sorted(set(selected)) and len(selected)==9, "Invalid subsample")
    return selected, widths


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    audit.source_args(p)
    for k in ("pilot", "lookwhere-checkpoint", "smoke-root", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--timing-only", action="store_true", required=True)
    p.set_defaults(smoke=False, full=True, pairs_per_batch=4, preflight=False, resume=False)
    args=p.parse_args()
    _check(args.categories and args.categories_sha256, "Need category proof")
    return args


def main():
    start = perf_counter()
    args=parse()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled")
    import torch
    from textaware import distributed_refcoco as driver
    from textaware import refcoco_donor_sites as ds
    from textaware.refcoco_reuse import resident_reader

    ctx = driver.init_distributed("tpu")
    device, rank, out = ctx.device, ctx.rank, args.output
    _check(ctx.enabled and ctx.world_size==4 and ctx.rank==ctx.local_rank
           and device.type=="tpu" and ctx.backend=="tpu_dist","One four-chip VM required")
    try:
        with torch.inference_mode(), ExitStack() as stack:
            with driver._together(device,"audit timing inputs"):
                roots=runner.check_paths(args)
                if ctx.is_main: runner.lock_inputs(roots,stack)
                panel=audit.inputs(args)
                _check(_fp(panel.pins)==INPUT and tuple(ds.CELLS)==audit.CELLS,"Changed anchors")
                data,specs=runner.bind_models(args,driver,panel)
                versions={k:version(k) for k in ("torch","transformers","torch-tpu","libtpu")}
                authority=runner.registration(args,panel,versions)
                _check(authority["smoke_sha256"]==SMOKE,"Smoke changed")
                work=audit.plan(panel,False,4)
                chosen,widths=rounds(work)
                registration={"schema":"timing-probe-v1","study_fingerprint":_fp(authority),
                              "code_sha256":driver.digest(Path(__file__).resolve()),"sample":chosen,
                              "weights":widths,"seeds":[42,43],"version":versions,"smoke":SMOKE,
                              "width":4,"shards":[list(map(len,tasks)) for tasks in work]}
            driver._consensus([registration,str(out.resolve())],ctx)
            with driver._workspace(args,ctx,registration):
                t_setup=perf_counter()-start
                receipt={"setup":t_setup,"rank":rank,"registration":_fp(registration),"fits":{}}
                if ctx.is_main: print("TIMING",_fp(registration),chosen,widths,flush=True)
                for tag in audit.TAGS:
                    fit={"rounds":[]}
                    folder=out/tag/f"rank-{rank}"
                    before=perf_counter()
                    with driver._together(device,"timing restore"):
                        folder.mkdir(mode=0o700,parents=True)
                        driver.seed_all(int(tag[:2]),device)
                        model,proc=driver.restore(specs[tag],device,precision="auto")
                        _check(model.pilot==specs[tag][2] and not model.training and
                               model.config.connector_type=="gated" and
                               model.config.selection_mode==("image_only" if tag.endswith("B") else "question_aware")
                               and model.config.softwhere_topk_patches==model.num_media_tokens==72,"Wrong reader")
                        if ctx.is_main:
                            _check(driver.digest(specs[tag][1])==authority["sources"]["checkpoints"][tag]
                                   and driver.digest(args.lookwhere_checkpoint)==authority["sources"]["teacher"],
                                   "Changed checkpoint")
                        read=resident_reader(lru_cache(maxsize=8)(lambda i:driver.pixels(args.data_dir,panel.rows[i])),device)
                        driver.synchronize(device)
                    fit["restore"]=perf_counter()-before
                    for pos,n in enumerate(chosen):
                        tasks=work[rank][n] if n<len(work[rank]) else []
                        times={"n":n,"pairs":len(tasks),"score":0.0,"commit":0.0}
                        t=perf_counter()
                        with driver._together(device,"donor batch"):
                            if tasks:
                                path,key=audit.paths(out,registration,tag,rank,n,tasks)
                                def compute():
                                    a=perf_counter()
                                    rows=runner.score_tasks(driver,ds,model,proc,read,panel,data,tag,tasks,n==0)
                                    times["score"]=perf_counter()-a
                                    if n==0: audit.check_overlap(authority,tag,rank,rows)
                                    return rows
                                a=perf_counter()
                                runner.commit_batch(driver,path,key,panel,tag,tasks,compute,resume=False)
                                times["commit"]=perf_counter()-a
                        times["wall"]=perf_counter()-t
                        times["disk"]=path.stat().st_size if tasks else 0
                        fit["rounds"].append(times)
                        print("ROUND",tag,rank,pos,len(tasks),round(times["wall"],3),flush=True)
                    before=perf_counter()
                    with driver._together(device,"timing release"):
                        del model,proc,read
                        gc.collect()
                        driver.synchronize(device)
                    fit["release"]=perf_counter()-before
                    receipt["fits"][tag]=fit
                    driver._write(folder/"timing.json",fit)
                with driver._together(device,"timing verification"):
                    if ctx.is_main:
                        t=perf_counter()
                        panel2=audit.inputs(args)
                        runner.bind_models(args,driver,panel2)
                        _check(_fp(runner.registration(args,panel2,versions))==_fp(authority),"Inputs changed")
                        receipt["recheck"]=perf_counter()-t
                        t=perf_counter()
                        sizes=[]
                        digests={}
                        for tag in audit.TAGS:
                            for i in range(4):
                                s=0
                                for n in chosen:
                                    if n>=len(work[i]): continue
                                    tasks=work[i][n]
                                    path,key=audit.paths(out,registration,tag,i,n,tasks)
                                    records=audit.load_batch(path,key,panel2,tag,tasks,set(),set())
                                    if n==0: audit.check_overlap(authority,tag,i,records)
                                    digests[f"{tag}-{i}-{n}"]=driver.digest(path)
                                    s+=len(records)
                                sizes.append(s)
                        receipt.update(inspect=perf_counter()-t, checked=sum(sizes),replay_digest=_fp(digests))
                receipt["total"]=perf_counter()-start
                driver._write(out/f"rank-{rank}-times.json",receipt)
                print("COMPLETE_TIMING",rank,round(receipt["total"],3),flush=True)
    finally:
        driver.cleanup_distributed()


if __name__=="__main__":
    main()
