"""Separate historical #74 crossed-donor K72 scalar generation profile only.

Use the same source args and --full --smoke-root pins as the reviewed runner.
No full study is launched from this tool. Traces and launcher logs stay private.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
from importlib.metadata import version
import gc
import os
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from tools import run_refcoco_donor_sites as runner, report_refcoco_donor_sites as audit
from tools.verify_refcoco_decoder import _check, _fp
from textaware import distributed_refcoco as d, refcoco_donor_sites as ds
from textaware.refcoco_reuse import resident_reader

SOURCE="6146865125ce91e3a308b6d386e5d6fd1065bc35654a7c4d19f5ea38b93eeaa5"
SEAL="6c3eed4248060c10dd4859820eb8d4d7c6eaf8819003561fbc3642cd27122643"
CONDITION="wrong_swapped"


def one_profile(args,ctx,tag,panel,data,spec,auth,smoke,reader):
    root=args.output/tag
    rank=ctx.rank
    with d._together(ctx.device,"restore and bind frozen crossed donor"):
        d.seed_all(int(tag[:2]),ctx.device)
        model,proc=d.restore(spec,ctx.device,precision="auto")
        _check(not model.training and not model.language_model.training and model.pilot==spec[2]
               and model.config.selection_mode==("question_aware" if tag.endswith("D") else "image_only")
               and model.config.connector_type=="gated" and model.config.softwhere_topk_patches==72
               and model.num_media_tokens==72 and ds.LIMIT==24, "Wrong frozen reader")
        if ctx.is_main:
            _check(d.digest(spec[1])==auth["sources"]["checkpoints"][tag]
                and d.digest(args.lookwhere_checkpoint)==auth["sources"]["teacher"],"Model drift")
        tasks=audit.plan(panel,True,smoke["pairs_per_batch"])[rank][0]
        _check(tasks==[(rank,0)],"Different smoke assignment")
        path,key=audit.paths(args.smoke_root,smoke,tag,rank,0,tasks)
        baseline=audit.load_batch(path,key,panel,tag,tasks,set(),set())
        audit.check_overlap(auth,tag,rank,baseline)
        expected=baseline[0]["cells"][CONDITION]["prediction"]
        cases=d._cases(data,tasks,reader,ctx.device,parity=True,budget=72)
        with d.amp_autocast(ctx.device):
            e=ds.prepare_donor_batch(model,proc,cases)[0]
        _check(e["sites"]==panel.history[tag,rank,0,0][0] and
               e["paired_sites"]==panel.history[tag,rank,0,1][0],"Changed sites")
        stops,blocked=ds._generation(model,model.get_input_embeddings().weight.size(0))
        visual=e["media"][ds.SOURCES[CONDITION]]
        _check(torch.isfinite(visual).all().item(),"Nonfinite media")
        reg=dict(schema="donor74-scalar-profile-v1",tag=tag,condition=CONDITION,
                 source=SOURCE,smoke=SEAL,study=_fp(auth),profile_code=d.digest(Path(__file__)),
                 checkpoint=auth["sources"]["checkpoints"][tag],host_tracer_level=0,
                 annotations_only=True,world_size=4,phase="decode",decoder="scalar",
                 max_new_tokens=24,budget=72,warmup=3,active=5,recipients_per_step=1)
        d.synchronize(ctx.device)
    d._consensus([reg,str(root.resolve())],ctx)
    label="textaware_"+tag[-1]
    fp=d.fingerprint(reg)
    with d._workspace(NS(output=root,resume=False),ctx,reg) as turns:
        for i in range(4):
            with d.owner_turn(turns,i,rank,fp,timeout=3600) as owner:
                if owner:
                    name=label+f"_r{rank}"
                    folder=root/f"rank-{rank}"
                    samples=[]
                    def measure():
                        with d.amp_autocast(ctx.device):
                            samples.append(ds._decode(model,proc.tokenizer,e,visual,stops,blocked))
                    for _ in range(3):
                        measure()
                        d.synchronize(ctx.device)
                    with d.XProfCapture(ctx.device,name,8,enabled=True,start_step=3,active_steps=5,
                          profile_dir=folder,tpu_host_tracer_level=0,tpu_annotations_only=True) as cap:
                        for step in range(3,8):
                            with cap.step_context(step,label=name):
                                measure()
                    d.synchronize(ctx.device)
                    _check(len(samples)==8 and all(_fp(s)==_fp(expected) for s in samples),
                           "Profile replay disagrees with smoke")
                    d._write(folder/"agreement.json",dict(rank=rank,registration=fp,exact=8))
                    print("XPROF_PASS",tag,rank,8,flush=True)
        with d._together(ctx.device,"validate all profiles"):
            if ctx.is_main:
                _check(d._read(root/"registration.json")==reg,"Profile registration changed")
                for i in range(4):
                    _check(d._read(root/f"rank-{i}"/"agreement.json")==dict(rank=i,registration=fp,exact=8),
                           "Missing profile parity")
                result=d._seal(root,dict(reg,registration_sha256=fp,exact_checks=32),label)
                _check(result["active_markers"]==20,"Wrong marker count")
                print("XPROF_CHECKED",tag,d.digest(root/"capture.json"),flush=True)


def main():
    args=runner.parse()
    _check(args.full and not args.resume and args.pairs_per_batch==4,"Use pinned full inputs only")
    os.umask(0o077)
    ctx=d.init_distributed("tpu")
    try:
        _check(ctx.enabled and ctx.world_size==4 and ctx.rank==ctx.local_rank and
               ctx.device.type=="tpu" and ctx.backend=="tpu_dist","Require four chips")
        with ExitStack() as stack,torch.inference_mode():
            with d._together(ctx.device,"verify historical sources"):
                roots=runner.check_paths(args)
                if ctx.is_main:
                    runner.lock_inputs(roots,stack)
                panel=audit.inputs(args)
                data,specs=runner.bind_models(args,d,panel)
                versions={k:version(k) for k in ("torch","transformers","torch-tpu","libtpu")}
                auth=runner.registration(args,panel,versions)
                smoke=audit.read(args.smoke_root/"registration.json")
                _check(_fp(panel.pins)==SOURCE and auth["smoke_sha256"]==SEAL,
                       "Not the registered historical sample")
            d._consensus([auth,str(args.output.resolve())],ctx)
            with d._together(ctx.device,"create isolated output"):
                if ctx.is_main:
                    args.output.mkdir(mode=0o700)
            for tag in audit.TAGS:
                reader=resident_reader(lru_cache(maxsize=8)(lambda i:d.pixels(args.data_dir,panel.rows[i])),ctx.device)
                one_profile(args,ctx,tag,panel,data,specs[tag],auth,smoke,reader)
                with d._together(ctx.device,"release reader"):
                    del reader
                    gc.collect()
                    d.synchronize(ctx.device)
            if ctx.is_main:
                print("PROFILE_SET_OK",_fp(auth),flush=True)
    finally:
        d.cleanup_distributed()


if __name__=="__main__":
    main()
