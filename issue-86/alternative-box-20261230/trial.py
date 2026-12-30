"""Paired error rates. All population units are photos with their 2 expressions and 4 offers."""
from collections import Counter
from random import Random
from math import prod
from settings import *
from reference import reference,upper_bad
import numpy as np
import hashlib
METHODS=('luna','corroborated','points','same','replace','broad_same','broad_replace','uncertainty','random')
ADDITIONAL=[('corroborated',b) for b in ('points','same','replace','broad_same','broad_replace','uncertainty','random')]+[('replace','random'),('replace','uncertainty'),('uncertainty','random')]
COMPS=[(m,'luna') for m in METHODS[1:]]+ADDITIONAL
LABELS=('stratum',*METHODS,'repairs','harms','trigger','broad')
def byrow(p):return tuple(p[k] for k in LABELS)
def chunks():
    rng=Random(SEED)
    for j in range(0,B,100):
        z=np.fromiter((rng.random() for i in range(N*100)),dtype=np.float64,count=N*100).reshape((100,N))
        cursor=0
        for size in SIZES:
            z[:,cursor:cursor+size]*=size
            z[:,cursor:cursor+size]+=cursor
            cursor+=size
        yield z.astype('int32')
def compare(photos):
    # Canonical anonymous order makes the draws reproducible from the photo histogram.
    ordered=sorted(photos,key=lambda p:(STRATA.index(p['stratum']),byrow(p)))
    assert [sum(p['stratum']==s for p in ordered) for s in STRATA]==list(SIZES)
    val=np.array([[p[x]-p[y] for x,y in COMPS] for p in ordered],dtype='int32')
    idx=np.concatenate([val[c].sum(axis=1) for c in chunks()])
    stats={}
    for i,(a,b) in enumerate(COMPS):
        v=val[:,i];total=int(v.sum());pct=np.percentile(idx[:,i],[1.25,2.5,97.5,98.75],method='linear')*100/OFFERS
        stats[a+'-'+b]=dict(error_change=total,delta_pp=100*total/OFFERS,ci95=pct[1:3].tolist(),ci975=pct[[0,3]].tolist(),
                improved=int(sum(v<0)),worse=int(sum(v>0)),tied=int(sum(v==0)),leave_one=[100*(total-int(v.max()))/(OFFERS-4),100*(total-int(v.min()))/(OFFERS-4)])
    d=val[:,0].tolist()
    r=reference([d[:N//2],d[N//2:3*N//4],d[3*N//4:]])
    assert r['draw_sha']==hashlib.sha256(','.join(map(str,idx[:,0].tolist())).encode()).hexdigest()
    primary=stats['corroborated-luna']
    assert all(np.allclose(primary[k],r[k],rtol=0,atol=1e-12) for k in ('ci95','ci975','error_change','improved','worse'))
    x=prod((1-v/2)/(1+MARGIN/50) for v in d)
    assert abs(x-r['e_margin'])<=1e-11*max(x,1.)
    harmed=sum(p['harms']>0 for p in photos)
    losses=sum(p['lost'] for p in photos)
    repairs=sum(p['repairs'] for p in photos)
    changes=sum(p['repairs']+p['harms']>0 for p in photos)
    eligible=sum(p['trigger']>0 for p in photos)
    tests=dict(practical_photo_min=primary['improved']>=MIN_PHOTOS,delta_upper_negative=primary['ci975'][1]<0,
               margin_e40=r['e_margin']>=40,zero_added_probes=not harmed,zero_lost_supported=losses==0)
    risk={k:dict(events=harmed,denom=n,upper975=upper_bad(harmed,n)) for k,n in [('all',N),('trigger',eligible),('changed',changes)]}
    hist=[[*row,int(num)] for row,num in sorted(Counter(map(byrow,photos)).items())]
    assert len(COMPS)==len(stats) and sum(h[-1] for h in hist)==N
    return dict(primary=r,tests=tests,risk=risk,changed=changes,repaired_offers=repairs,intervals=stats,
                hist_fields=[*LABELS,'photos'],hist=hist,draws=Counter(map(int,idx[:,0])),passes_stat=all(tests.values()))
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

