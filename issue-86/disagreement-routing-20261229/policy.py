"""Portable reference for Issue #86. No truth labels are used to route or decide."""
from collections import Counter
from math import comb
import numpy as np

Q = 32
N = 128
POLICIES = ("conflict","uncertainty","fixed","hybrid")

def demand(cond, why):
    if not cond:
        raise ValueError(why)

def side(approvals, point, boxes):
    """Compute strict decisions and pre-containment conflicts for the two offers."""
    demand(len(approvals)==len(boxes)==2 and all(type(k) is bool for k in approvals),"two binary approvals")
    for box in boxes:
        demand(len(box)==4 and all(type(v) is int for v in box),"integer box")
        x,y,u,v=box
        demand(0<=x<u and 0<=y<v,"positive-area box")
    a,b=boxes
    demand(a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1],"disjoint boxes")
    if point is None:
        return (False,False),(False,False)
    demand(len(point)==2 and all(type(n) is int and n>=0 for n in point),"native integer point")
    x,y=point
    hits=[l<=x<r and t<=y<d for l,t,r,d in boxes]
    retained=tuple(a and h for a,h in zip(approvals,hits))
    conflicts=tuple(a and not h for a,h in zip(approvals,hits))
    return retained,conflicts

def rescue(luna, conflicts, astra):
    """Guarded rescue accepts only a matching off-box approval, never a different offer."""
    for values in (luna,conflicts,astra):
        demand(len(values)==2 and all(type(v) is bool for v in values),"binary pair")
    demand(sum(luna)<=1 and sum(astra)<=1 and not any(l and c for l,c in zip(luna,conflicts)),"invalid pair")
    if any(luna):
        return tuple(luna)
    return tuple(c and a for c,a in zip(conflicts,astra))

def orders(flags, random_rank, uncertainty_rank):
    demand(len(flags)==N and all(type(x) is bool for x in flags),"invalid flags")
    for ranks in (random_rank,uncertainty_rank):
        demand(all(type(x) is int for x in ranks) and sorted(ranks)==list(range(N)),"need full permutation")
    def order(prefer, ranks):
        return sorted(range(N), key=lambda j:(prefer and not flags[j],ranks[j]))
    return dict(conflict=order(True,random_rank),uncertainty=order(False,uncertainty_rank),
                fixed=order(False,random_rank),hybrid=order(True,uncertainty_rank))

def hist(shifts, base, k):
    """Exact error distribution across all k-prompt subsets. Both offers move together."""
    demand(type(base) is int and 0<=base<=256 and type(k) is int and 0<=k<=len(shifts)<=N,"invalid panel")
    coeff=[Counter() for i in range(k+1)]
    coeff[0][base]=1
    for i,change in enumerate(shifts):
        demand(type(change) is int and abs(change)<=2,"invalid pair delta")
        for count in range(min(k,i+1),0,-1):
            for errors,freq in coeff[count-1].items():
                coeff[count][errors+change]+=freq
    total=comb(len(shifts),k)
    demand(sum(coeff[k].values())==total,"schedule count")
    demand(sum(n*v for n,v in coeff[k].items())==base*total+(sum(shifts)*comb(len(shifts)-1,k-1) if k else 0),"first moment")
    return dict(sorted(coeff[k].items()))

def photo_weights():
    """Paired draws, in the frozen 32/16/16 photo order. Each photo contributes two prompts."""
    rng=np.random.default_rng(42)
    blocks=[]
    for n in (32,16,16):
        a=rng.integers(n,size=(20000,n))
        slots=a+n*np.arange(20000)[:,None]
        blocks.append(np.bincount(slots.ravel(),minlength=n*20000).reshape(20000,n))
    return np.hstack(blocks)

def route_weights(photo_counts,priorities):
    """Re-rank repeated prompt slots. The expression weight never exceeds its multiplicity."""
    w=np.repeat(photo_counts,2,axis=1)
    demand(w.shape[1]==128 and np.issubdtype(w.dtype,np.integer) and w.min()>=0,"invalid photo multiplicities")
    out={}
    for name,ix in priorities.items():
        demand(sorted(ix)==list(range(128)),"bad priority permutation")
        acc=np.minimum(Q,np.cumsum(w[:,ix],axis=1))
        y=np.zeros_like(w)
        y[:,ix]=np.diff(acc,axis=1,prepend=0)
        demand((y.sum(axis=1)==Q).all() and (y<=w).all() and (y>=0).all(),"budget violation")
        out[name]=y
    out["uniform"]=w*(Q/w.sum(axis=1,keepdims=True))
    return w,out

def change(draws, base, shift):
    """Error totals for a batch of worlds sharing a fixed ranking."""
    w,takes=draws
    luna=w@np.asarray(base)
    return {name:luna+x@np.asarray(shift) for name,x in takes.items()}

def interval(v):
    a=np.asarray(v)
    demand(a.shape==(20000,) and np.isfinite(a).all(),"invalid resamples")
    p=np.percentile(a,[2.5,97.5,1.25,98.75],method='linear').tolist()
    return dict(ci95=p[:2],ci975=p[2:],constant=bool(a.min()==a.max()))
