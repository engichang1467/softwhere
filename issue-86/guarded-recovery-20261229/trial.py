"""Registered paired comparisons. Positive errors are misses plus probe approvals."""
from collections import Counter,defaultdict
from random import Random
from math import prod
from rules import check
from reference import guarded_reference
import numpy as np
STRATA=('ordinary','ambiguous','absent')
METHODS=('luna','guard','replace','uncertainty','random','uncertainty_guard','random_guard')
def array_digest(bins):
    # Identical stream to Random(42).choices in reference, integer weights in vectorized blocks.
    rng=Random(42)
    for _ in range(50):
        u=np.fromiter((rng.random() for _ in range(400*512)),dtype='float64',count=400*512).reshape(400,512)
        w=(u[:,0:256]*256).astype('int32')
        x=256+(u[:,256:384]*128).astype('int32')
        y=384+(u[:,384:]*128).astype('int32')
        yield np.hstack([w,x,y])
def ci(d):
    return dict(ci95=np.percentile(d,[2.5,97.5],method='linear').tolist(),
                ci975=np.percentile(d,[1.25,98.75],method='linear').tolist())
def compare(photo,flagged):
    ids=[sorted(k for k,v in photo.items() if v['stratum']==s) for s in STRATA]
    check([len(g) for g in ids]==[256,128,128])
    order=sum(ids,[])
    a=np.asarray([[photo[k][p] for p in METHODS] for k in order],dtype='int32')
    comp=[(m,'luna') for m in METHODS[1:]]+[('guard',m) for m in METHODS[2:]]
    val=np.stack([a[:,METHODS.index(m)]-a[:,METHODS.index(b)] for m,b in comp],axis=1)
    d=np.concatenate([val[j].sum(axis=1) for j in array_digest(ids)])*(100/2048)
    stats={}
    for q,(m,b) in enumerate(comp):
        v=val[:,q];x=int(v.sum())
        stats[m+'-'+b]=dict(errors=x,delta=x*100/2048,improved=int((v<0).sum()),worse=int((v>0).sum()),tied=int((v==0).sum()),
                    leave_one=[float((x-v.max())*100/2044),float((x-v.min())*100/2044)],**ci(d[:,q]))
    harmed=sum(int(v['harms']>0) for v in photo.values())
    vs=stats['guard-luna'];delta=val[:,0].tolist()
    ref=guarded_reference([delta[:256],delta[256:384],delta[384:]],harmed)
    e=prod(1-u/2 for u in delta)
    check(vs['errors']==ref['delta_errors'] and np.allclose(vs['ci95'],ref['ci95_pp'],rtol=0,atol=1e-12) and np.allclose(vs['ci975'],ref['ci975_pp'],rtol=0,atol=1e-12) and ref['e_value']==e,'primary disagreement')
    import hashlib
    h=hashlib.sha256(','.join(str(round(v*2048/100)) for v in d[:,0]).encode()).hexdigest()
    check(ref['draw_hash']==h,'draw disagreement')
    for k in ['repairs','harms']:check(sum(v[k] for v in photo.values())==ref[k])
    opportunities=sum(int(v['eligible']>0) for v in photo.values())
    changes=sum(int(v['repairs']+v['harms']>0) for v in photo.values())
    def risk(n):return (1-.025**(1/n))*100 if (n and not harmed) else None
    gate=dict(improved_11_or_more=vs['improved']>=11,ci_negative=vs['ci975'][1]<0,e_at_least_40=e>=40,zero_probe_additions=not harmed,
              zero_lost_supported=sum(v['lost'] for v in photo.values())==0,capacity=flagged<=112)
    out=dict(intervals=stats,photo_count=len(photo),primary=dict(e=e,e_upper_pp=ref['e_upper975_pp'],harm_photos=harmed,opportunities=opportunities,
        changed_photos=changes,global_upper=risk(512),eligible_upper=risk(opportunities) if flagged<=112 else None,
        change_upper=risk(changes),gate=gate,passes=all(gate.values()),overflow=flagged>112,draws=20000,
        independent_agreement=True,draw_hash=h))
    return out
def tally(block):
    miss=probe=tp=foils=amb=absent=n=0
    for kind,truth,pred in block:
        n+=1
        for j,val in enumerate(pred):
            if truth[j]:
                tp+=int(val);miss+=int(not val)
            elif val:
                probe+=1
                foils+=int(kind=='positive');amb+=int(kind=='ambiguous');absent+=int(kind=='absent')
    return dict(prompts=n,offers=2*n,supported=tp+miss,retained=tp,withheld=miss,false_accepts=probe,wrong_box=foils,
                ambiguous=amb,absent=absent,errors=miss+probe,error_pct=100*(miss+probe)/(2*n) if n else None)
def compare_changes(pairs):
    ct=Counter(dict(recovered=0,lost=0,added_probe=0,removed_probe=0))
    for truth,before,after in pairs:
        for t,a,b in zip(truth,before,after):
            if a==b:continue
            ct[('recovered' if b else 'lost') if t else ('added_probe' if b else 'removed_probe')]+=1
    return dict(ct)
