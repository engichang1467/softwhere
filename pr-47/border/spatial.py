"""Post-registration diagnostics on existing B8 geometry. Store only aggregate counts.
Run beside independent.py using groups.json and the private ADE training inputs.
"""
import json, sys
from pathlib import Path
import numpy as np
from independent import ARGS, P, components, pilot_splits, load_splits, load_overlap, loadrows


def depth(indices):
    y, x = divmod(indices, 37)
    return np.minimum.reduce((y, x, 36-y, 36-x))


def selector(layout, objects, offset, slots, expected):
    native, free, cap = layout[:, offset:offset+3].transpose(1,0,2)
    anchors = np.delete(native, slots, axis=1)
    assert np.array_equal(anchors,np.delete(free,slots,axis=1))
    assert np.array_equal(anchors,np.delete(cap,slots,axis=1))
    heat = {}
    for label,ids in (("anchors",anchors),("removed",native[:,slots]),("gap8",free[:,slots]),("cap8",cap[:,slots])):
        heat[label]=np.bincount(ids.ravel(),minlength=1369).reshape(37,37).tolist()
        assert sum(map(sum,heat[label]))==ids.size
    # The first bit records an anchor hit. The others represent a hit by
    # at least one of the eight native, unrestricted or capped vacancies.
    counts=np.zeros((2,4,16),int)
    for i,comps in enumerate(objects):
        if len(comps)<3: continue
        bits=np.zeros((4,1369),np.int16)
        for j,values in enumerate([anchors[i],native[i,slots],free[i,slots],cap[i,slots]]):
            bits[j,values]=1<<j
        for cells in comps:
            band=min(int(depth(cells).min()),3)
            label=int(bits[:,cells].max(1).sum())
            counts[0,band,label]+=1
            if len(comps)>=6: counts[1,band,label]+=1
    code=np.arange(16)
    anchor=(code&1)>0
    original=(code&3)>0
    unrestricted=(code&5)>0
    capped=(code&9)>0
    terms=dict(anchors=anchor, native=original, gap8=unrestricted, cap8=capped,
               native_added=original&~anchor, gap8_added=unrestricted&~anchor, cap8_added=capped&~anchor,
               lost_from_native=original&~unrestricted, restored=original&~unrestricted&capped,
               still_missing=original&~unrestricted&~capped, new_gain=~original&~unrestricted&capped,
               free_gain=~original&unrestricted, cap_gain=~original&capped,
               cap_lost=unrestricted&~capped, cap_gained=~unrestricted&capped)
    out={}
    for i,scope in enumerate(("eligible","crowded")):
        values={}
        for band,row in zip(("0","1","2","3+","all"),[*counts[i],counts[i].sum(0)],strict=True):
            agg=dict(n=int(row.sum()),**{k:int(row[v].sum()) for k,v in terms.items()})
            assert agg["cap_gained"]==agg["restored"]+agg["new_gain"]
            assert agg["cap8"]-agg["gap8"]==agg["cap_gained"]-agg["cap_lost"]
            assert agg["native"]-agg["gap8"]==agg["lost_from_native"]-agg["free_gain"]
            values[band]=agg
        full=values["all"]
        reference=expected[scope]
        assert full["n"]==reference["components"]
        name="soft" if offset==0 else "matched"
        actual=reference["any_hit"]
        for arm in ("native","gap8","cap8"):
            assert abs(100*full[arm]/full["n"]-actual["percent"][name+"_"+arm][0])<1.e-9
        assert actual["turnover"][name]==dict(lost=full["cap_lost"],gained=full["cap_gained"])
        out[scope]=values
    return dict(heat=heat,components=out)


if __name__=="__main__":
    folder=Path("personal/border47")
    groups=json.loads((folder/"groups.json").read_bytes())
    over=load_overlap(ARGS.groups,audit=ARGS.audit)
    train,_,_=load_splits(ARGS.root,ARGS.audit,smoke=False,train_only=True)
    for s in sys.argv[1:]:
        assert s in ("42","43")
        _,records,_=pilot_splits(train,over,int(s))
        root=P/("pr47-k72-"+groups["score"+s])/("border-"+s)
        layout,_=loadrows(root,[r.id for r in records],"shared")
        objects=[components(r) for r in records]
        data=json.loads((folder/f"interim-{s}.json").read_bytes())["components"]
        checked={name:selector(layout,objects,offset,slots,data) for name,offset,slots in (
            ("soft",0,[16,17,34,35,52,53,70,71]),("matched",3,list(range(64,72))))}
        with (folder/f"spatial-{s}.json").open("x") as out:
            json.dump(checked,out,sort_keys=True)
        print("Reconciled",s,checked["soft"]["components"]["crowded"]["all"],flush=True)
