"""Disposable full-shape capacity check only. No licensed images, questions or saved weights."""
import os,sys,hashlib,json,math,time,argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from sizes import build,measure
from textaware.pilot import check_answer_path
from device_utils import synchronize,init_distributed,seed_all,cleanup_distributed,amp_autocast,all_reduce_sum
from wandb_xprof import XProfCapture
ap=argparse.ArgumentParser()
ap.add_argument('--arm',choices=list("ABCD"),required=True)
ap.add_argument('--local',type=int,choices=[1,2],required=True)
ap.add_argument('--text',type=int,choices=[128,2048],default=2048)
ap.add_argument('--output',required=True)
ap.add_argument('--accum',type=int,choices=[1,2,32],default=1)
args=ap.parse_args()
def emit(p,v):
    payload=json.dumps(v,allow_nan=False,sort_keys=True,indent=2)
    with p.open("x") as f:f.write(payload+"\n")

from textaware.evaluate import evaluate_pair
from textaware.paired_stats import BUDGETS
def main(ctx):
    assert ctx.enabled and ctx.world_size==4 and ctx.device.type=='tpu'
    root=Path(args.output); root.mkdir(parents=True,exist_ok=True)
    rank=ctx.rank
    ks=[16,72,128,136]
    assert list(BUDGETS)==ks
    k=ks[rank]
    seed_all(42,ctx.device)
    model,ps,proc=build(args.arm)
    assert measure(model,ps)==json.loads(Path('personal/state-estimates.json').read_bytes())[args.arm]
    model.to(ctx.device).eval()
    model.language_model.to(dtype=torch.bfloat16)
    x=torch.randn(1,3,518,518,generator=torch.Generator().manual_seed(1729)).to(ctx.device)
    qp=[{'question':'What object is beside the tree?','answer':'bicycle','target':[0,1,37]},
        {'question':'Which animal is near the bench?','answer':'dog','target':[1250,1287,1324]}]
    assert args.local==1 and args.accum==1
    print("loaded",args.arm,rank,k,flush=True)
    torch.distributed.barrier()
    synchronize(ctx.device)
    t=time.monotonic()
    with amp_autocast(ctx.device):
        results=evaluate_pair(model,proc,x,qp,[k])
    synchronize(ctx.device)
    obs=time.monotonic()-t
    expected={'image_only','question_only'} if args.arm in 'AB' else {'matched','swapped','question_only'}
    data={(v['question'],v['condition']):v for v in results}
    assert len(data)==len(results)==2*len(expected)
    for i in (0,1):
        for cond in expected:
            v=data[i,cond]
            count=0 if cond=="question_only" else k
            assert v["budget"]==count and len(v["sites"])==len(set(v["sites"]))==count
            assert all(0<=sid<1369 for sid in v['sites'])
            assert math.isfinite(v['reference_logp']) and v['reference_tokens']>0
        if args.arm in "AB":
            assert data[i,'image_only']['sites']==data[1-i,'image_only']['sites']
        else:
            assert data[i,'matched']['sites']==data[1-i,'swapped']['sites']
    # Only attest to shape, routing and finite log probabilities. No scores on synthetic targets.
    emit(root/f'rank{rank}.json',dict(arm=args.arm,rank=rank,budget=k,counts=len(results),conditions=sorted(expected),
           forward_valid=True,seconds=obs,weight_fixture="seed42_untrained",synthetic=True))
    torch.distributed.barrier()
    if rank==0:
        rows=[json.loads((root/f'rank{r}.json').read_text()) for r in range(4)]
        assert [r['budget'] for r in rows]==ks
        emit(root/'metrics.json',dict(config=dict(world_size=4,arm=args.arm,local=1,budgets=ks,synthetic=True),ranks=rows))
        print("passed four ranks",flush=True)
    torch.distributed.barrier()
if __name__=="__main__":
    ctx=init_distributed("tpu")
    try:main(ctx)
    finally:cleanup_distributed()

