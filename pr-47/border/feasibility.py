"""Post hoc feasibility audit. These retrospective labels never enter selection.
For a component hit by native but missed by unrestricted gap-8, ask whether
it has any individually selectable cell before the FIRST fill. The mask
only gets smaller afterwards. This does not assert simultaneous feasibility.
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import binary_dilation
from independent import ARGS, P, components, pilot_splits, load_splits, load_overlap, loadrows
from spatial import depth


def opportunity(raw, anchors, ordered, ids, options, left):
    """Trace the observed sequence only. A tie means a missed target shared the maximum."""
    all_cells=np.arange(1369)
    ring0=depth(all_cells)==0
    occupied=list(anchors)
    alive=0
    tied=False
    for step,pick in enumerate(ordered):
        y,x=np.divmod(np.asarray(occupied),37)
        dr=(all_cells[:,None]//37-y)**2
        dc=(all_cells[:,None]%37-x)**2
        nearest=(dr+dc).min(1)
        nearest[raw]=-1
        nearest[nearest<4]=-1
        if left==0:
            nearest[ring0]=-1
        assert nearest[pick]>=4 and int(nearest.argmax())==pick
        if step==0:
            assert set(options)==set(ids[nearest[ids]>=4])
        if nearest[ids].max()>=4:
            alive+=1
        if pick in ids:
            return "restored",alive,False
        if nearest[ids].max()==nearest[pick]:
            tied=True
        occupied.append(pick)
        left-=int(ring0[pick])
        assert left>=0
    return ("unavailable" if not alive else "open_last" if alive==8 else "closed_early"),alive,tied


def audit(layout, objects, offset, slots, known):
    base, free, cap = layout[:,offset:offset+3,:].transpose(1,0,2).astype(np.int64)
    anchor = np.delete(base, slots, axis=1)
    assert anchor.shape == (2019,64)
    assert np.array_equal(anchor, np.delete(free,slots,axis=1))
    assert np.array_equal(anchor, np.delete(cap,slots,axis=1))
    out={}
    for key in ("eligible","crowded"):
        out[key]=dict(no_alternate=0,blocked_d2=0,blocked_cap=0,available=0,restored=0,
                      binding_losses=0,all_losses=0,available_on_binding=0,
                      feasible_histogram=[0]*26,three_way=[0]*8,
                      steps=dict(unavailable=0,closed_early=0,open_last=0,restored=0,
                                 ties_among_misses=0,open_last_binding=0,alive=[0]*9))
    for i,comps in enumerate(objects):
        if len(comps)<3:
            continue
        taken = np.zeros((3,1369),bool)
        for row,arr in zip(taken,(base[i],free[i],cap[i]),strict=True):
            row[arr]=True
        anchors = np.zeros(1369,bool)
        anchors[anchor[i]]=True
        legal = ~binary_dilation(anchors.reshape(37,37),structure=np.ones((3,3),bool)).ravel()
        left = np.sum(depth(base[i,slots])==0)
        bind = np.sum(depth(free[i,slots])==0) > left
        assert bool(bind) == (not np.array_equal(taken[1],taken[2]))
        allowed = ~taken[0] & legal & ((depth(np.arange(1369))>0) | (left>0))
        assert allowed[cap[i,slots]].all()
        assert np.all(legal[free[i,slots]])
        for ids in comps:
            status = taken[:,ids].any(1)
            code = sum(int(flag)<<j for j,flag in enumerate(status))
            targets = [out["eligible"]]+([out["crowded"]] if len(comps)>=6 else [])
            for v in targets:
                v["three_way"][code]+=1
            if not (status[0] and not status[1]):
                continue
            assert not anchors[ids].any()
            other = np.setdiff1d(ids,base[i])
            # Independently reconstruct Chebyshev filtering with explicit coordinates.
            candidates=[]
            for p in other:
                row,col=divmod(p,37)
                if np.all(np.maximum(abs(row-anchor[i]//37),abs(col-anchor[i]%37))>=2):
                    candidates.append(p)
            options=[p for p in candidates if left>0 or (0<p//37<36 and 0<p%37<36)]
            assert set(options)==set(ids[allowed[ids]])
            assert not status[2] or options
            category=("no_alternate" if not len(other) else "blocked_d2" if not candidates else
                      "blocked_cap" if not options else "available")
            phase,alive,tied=opportunity(base[i],anchor[i],cap[i,slots],ids,options,int(left))
            assert (phase=="restored")==bool(status[2])
            for v in targets:
                v["steps"][phase]+=1
                v["steps"]["alive"][alive]+=1
                v["steps"]["ties_among_misses"]+=int(tied)
                v["steps"]["open_last_binding"]+=int(bind and phase=="open_last")
                v[category]+=1
                v["all_losses"]+=1
                v["binding_losses"]+=int(bind)
                v["available_on_binding"]+=int(bind and len(options)>0)
                v["restored"]+=int(status[2])
                v["feasible_histogram"][len(options)]+=1
    for key,v in out.items():
        w=known[key]["all"]
        triple=v["three_way"]
        assert sum(triple)==w["n"]
        assert v["restored"]==triple[5]==w["restored"]
        assert v["all_losses"]==triple[1]+triple[5]==w["lost_from_native"]
        assert v["all_losses"]==sum(v["feasible_histogram"])
        assert v["available"]==sum(v["feasible_histogram"][1:])
        d=v["steps"]
        assert d["closed_early"]+d["open_last"]+d["restored"]==v["available"]
        assert d["unavailable"]+v["available"]==v["all_losses"]
        assert d["ties_among_misses"]<=v["available"]-v["restored"]
        assert sum(d["alive"])==v["all_losses"]
        assert v["restored"]<=v["available_on_binding"]<=v["binding_losses"]
        assert v["all_losses"]==sum(v[k] for k in ("no_alternate","blocked_d2","blocked_cap","available"))
    return out


if __name__=="__main__":
    folder=P/"border47"
    groups=json.loads((folder/"groups.json").read_bytes())
    over=load_overlap(ARGS.groups,audit=ARGS.audit)
    train,_,_=load_splits(ARGS.root,ARGS.audit,smoke=False,train_only=True)
    out={}
    for s in ("42","43"):
        _,records,_=pilot_splits(train,over,int(s))
        root=P/("pr47-k72-"+groups["score"+s])/("border-"+s)
        layout,_=loadrows(root,[r.id for r in records],"shared")
        objects=[components(r) for r in records]
        known=json.loads((folder/f"spatial-{s}.json").read_bytes())
        for name,offset,slots in (("soft",0,[16,17,34,35,52,53,70,71]),("matched",3,list(range(64,72)))):
            out.setdefault(s,{})[name]=audit(layout,objects,offset,slots,known[name]["components"])
        print(s,out[s]["soft"]["crowded"],flush=True)
    with (folder/"feasibility-steps.json").open("x") as f:
        json.dump(out,f,sort_keys=True)
