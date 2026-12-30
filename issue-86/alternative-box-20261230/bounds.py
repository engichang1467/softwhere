"""Full-roster and complete-case descriptive sensitivity. No assumed independence of transport loss."""
from collections import Counter,defaultdict
from itertools import product
import math,random,hashlib
from settings import N,B,STRATA,OFFERS
from reference import quantile
from rules import rank
def paired(rows,groups):
    den=2*sum(n for _,n in rows.values())
    by=[sorted(rows[s] for s in g if s in rows) for g in groups]
    n=sum(map(len,by));assert den>0 and n>0
    rng=random.Random(42)
    # Each photo contributes a pair of sums (error change, prompts observed).
    # Fixed missing-photo denominators are appropriate only for whole-photo deletion.
    v=[]
    for r in range(B):
        num=used=0
        for blk in by:
            sample=rng.choices(blk,k=len(blk))
            num+=sum(j for j,_ in sample);used+=sum(c for _,c in sample)
        v.append(100*num/(2*used))
    change=sum(a for a,k in rows.values())
    v.sort()
    return dict(photos=n,offers=den,error_change=change,delta_pp=100*change/den,
       ci975=[quantile(v,q) for q in (.0125,.9875)],ci95=[quantile(v,q) for q in (.025,.975)],
       improved=sum(x<0 for x,q in rows.values()),worse=sum(x>0 for x,q in rows.values()))
def ranks(route,d,order):
    # Enumerate a superset of feasible rankings. Point proximity may add 1 for both siblings.
    by=defaultdict(list)
    for i,x in d.items():by[x['scene']].append(i)
    m=len(route['missing']);m2=len(order['missing']);k=len(route['schedules']['switch'])
    out={}
    for method in ('random','uncertainty'):
        old=set(route['schedules'][method])
        if m2>4 and method=='uncertainty':
            out[method]=dict(conservative=True,max_added=min(len(d),m+2*m2),max_displaced=min(k,2*m2))
            continue
        frequencies=Counter()
        for z in (product(range(3),repeat=m2) if method=='uncertainty' else [()]):
            flags=order['scores'].copy()
            for i,v in zip(order['missing'],z):
                if v:flags[i]+=1
                if v==2:
                    j=next(a for a in by[d[i]['scene']] if a!=i)
                    if j not in order['missing']:flags[j]+=1
            arr=order['random'] if method=='random' else sorted(flags,key=lambda i:(-flags[i],rank('ties',i)))
            for r in range(k,k+m+1):
                sel=set(arr[:r]);frequencies[(len(sel-old),len(old-sel))]+=1
        out[method]=dict(conservative=True,max_added=max(x for x,y in frequencies),max_displaced=max(y for x,y in frequencies),patterns=sum(frequencies.values()))
    return out
def sensitivity(keys,data,route,order,pred,truth,missing):
    groups=[sorted(set(v['scene'] for v in keys.values() if v['stratum']==h)) for h in STRATA]
    by=defaultdict(list)
    for i in keys:by[keys[i]['scene']].append(i)
    assert len(by)==N and all(len(t)==2 for t in by.values())
    affected={keys[i]['scene'] for i in missing}
    def errors(i,mode):
        return sum(a!=b for a,b in zip(pred[i][mode],truth[i]))
    def observed(ids):
        return {m:sum(errors(i,m) for i in ids) for m in ('luna','corroborated')}
    ee={i:errors(i,'corroborated')-errors(i,'luna') for i in keys}
    assert all(ee[i]==0 for i in missing)
    a=[i for i in keys if i not in missing];b=[i for i in keys if keys[i]['scene'] not in affected]
    m=len(missing);clean=observed(a)
    rows={p:(sum(ee[t] for t in ids if t not in missing),sum(t not in missing for t in ids)) for p,ids in by.items() if not all(t in missing for t in ids)}
    checks={'complete_expressions':dict(**paired(rows,groups),**clean),
            'complete_photos':dict(**paired({p:t for p,t in rows.items() if p not in affected},groups),**observed(b))}
    # Signed treatment contribution of any unobserved expression can be bounded by [-1,1].
    # With fully observed Astra coverage elsewhere, no quota displacement affects the primary policy.
    for tag,d in [('lower',-1),('upper',1)]:
        checks[tag]=paired({p:(sum(d if i in missing else ee[i] for i in ids),2) for p,ids in by.items()},groups)
    return dict(missing_expressions=m,missing_photos=len(affected),unknown_offers=2*m,analysis=checks,
         policy_ranges={k:[val,val+2*m] for k,val in clean.items()},
         potential_eligibility=[len(route['schedules']['switch']),len(route['schedules']['switch'])+len(route['missing'])],
         alternate_controls=ranks(route,data,order),all_missing_filled_union_limit=len(route['allocated'])+5*len(route['missing']))

