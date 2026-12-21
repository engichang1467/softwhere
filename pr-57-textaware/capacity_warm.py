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
def check_tensor_list(tensors):
    return bool(torch.stack([torch.isfinite(t).all() for t in tensors]).all().item())
def hashes(model):
    # Host-side copies between measured calls, no checkpoint persists.
    h={}
    for k,p in model.named_parameters():
        if p.requires_grad:
            b=p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            assert np.isfinite(p.detach().cpu().float().numpy()).all()
            key=str(p.dtype)
            h.setdefault(key,hashlib.sha256()).update(b)
    return {k:v.hexdigest() for k,v in h.items()}
def synth(n,m,token,rank,step):
    gen=torch.Generator().manual_seed(8121+rank+step*11)
    ids=torch.randint(200,25000,(n,m),generator=gen)
    ids[:,2]=token
    mask=torch.zeros_like(ids,dtype=torch.bool)
    mask[:,3:m//3]=True
    labels=ids.clone()
    labels[:,:m//3]=-100
    assert not (mask & (labels!=-100)).any()
    return dict(input_ids=ids,pixel_values=torch.randn(n,3,518,518,generator=gen),labels=labels,
                question_mask=mask,attention_mask=torch.ones_like(ids))

def main(ctx):
    assert ctx.enabled and ctx.world_size==4 and ctx.device.type=='tpu'
    target=Path(args.output); target.mkdir(parents=True,exist_ok=True)
    rank=ctx.rank; n=args.local
    profile=Path(os.environ["SOFTWHERE_XPROF_DIR"])/f"rank-{rank}"
    seed_all(42,ctx.device)
    raw,ps,processor=build(args.arm)
    snap=measure(raw,ps)
    assert snap==json.loads(Path("personal/state-estimates.json").read_bytes())[args.arm]
    marker=raw.image_token_id
    raw.to(ctx.device)
    raw.language_model.to(dtype=torch.bfloat16)
    raw.train()
    live=[p for p in raw.parameters() if p.requires_grad]
    assert {id(p) for p in live}=={id(p) for p in ps}, "Stale optimizer parameters after placement"
    assert len(live)==len(ps)
    if rank==0:print("loaded",args.arm,n,args.text,ctx.world_size,snap['trainable'],flush=True)
    model=DDP(raw)
    optimizer=torch.optim.AdamW(ps,lr=1e-4,weight_decay=0.)
    optimizer.zero_grad(set_to_none=True)
    synchronize(ctx.device)
    before=hashes(raw)
    if rank==0:print("DDP ready",flush=True)
    steps=[]; probes={}
    # Capture only the second update after materializing optimizer state and checking the answer path.
    with XProfCapture(ctx.device,run_name="textaware-capacity",total_steps=2,enabled=True,start_step=1,active_steps=1,profile_dir=profile) as trace:
        for i in range(2):
            trace.begin_step(i)
            with trace.record_scope(f"capacity_{args.arm}_r{rank}#{i}"):
                for micro in range(args.accum):
                    batch={k:t.to(ctx.device) for k,t in synth(n,args.text,marker,rank,i*args.accum+micro).items()}
                    with amp_autocast(ctx.device):
                        outputs=model(**batch,use_cache=False)
                        ce=outputs.loss.float()
                    kl=outputs.spatial_kl.float()
                    length=outputs.logits.shape[1]
                    assert length==args.text+(71 if args.arm in "AC" else 0)
                    assert outputs.logits.shape[0]==n and outputs.logits.shape[-1]==151936
                    picked=outputs.patch_indices.detach()
                    loss=(ce+kl)/args.accum
                    loss.backward()
                    lossnumbers=[float(v.detach().item()) for v in (ce,kl)]
                    assert all(math.isfinite(z) for z in lossnumbers)
                    assert picked.shape==(n,72)
                    for row in picked.cpu().tolist():
                        assert len(set(row))==72 and min(row)>=0 and max(row)<1369
                    del outputs,ce,kl,loss,picked
                norm=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
                assert all(p.grad is not None for p in ps)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                synchronize(ctx.device)
                if rank==0:print('updated',i+1,'length',length,'grad_norm',float(norm.item()),flush=True)
                if i==0:
                    probes=check_answer_path(raw,batch,ctx)
                    assert all(math.isfinite(v) and v>0 for v in probes.values())
                    if rank==0:print('answer path verified',probes,flush=True)
                steps.append(dict(update=i+1,decoder=length,grad_norm=float(norm.item()),ce=lossnumbers[0],kl=lossnumbers[1]))
                del batch
            trace.end_step(i)
    synchronize(ctx.device)
    assert all(math.isfinite(t['grad_norm']) and t['grad_norm']>0 for t in steps)
    moments=[v for p in ps for k,v in optimizer.state[p].items() if k.startswith("exp_avg")]
    assert len(moments)==2*len(ps) and check_tensor_list(moments)
    after=hashes(raw)
    assert all(after[k]!=before[k] for k in before)
    assert len(list(profile.rglob('*.xplane.pb')))==1
    assert all_reduce_sum(torch.ones((),device=ctx.device)).item()==4
    result=dict(rank=rank,arm=args.arm,local=n,text=args.text,accum=args.accum,updates=steps,answer=probes,
                hashes=after,initial=before,moment_bytes=sum(t.numel()*t.element_size() for t in moments))
    emit(target/f'rank{rank}.json',result)
    torch.distributed.barrier()
    if rank==0:
        rows=[json.loads((target/f'rank{r}.json').read_text()) for r in range(4)]
        assert all(r['hashes']==after and r['initial']==before for r in rows)
        emit(target/'metrics.json',dict(config=dict(world_size=4,arm=args.arm,local=n,text=args.text,accum=args.accum,budget=72,synthetic=True),ranks=rows))
        print("passed four ranks",flush=True)
    torch.distributed.barrier()
if __name__=="__main__":
    ctx=init_distributed("tpu")
    try:main(ctx)
    finally:cleanup_distributed()
