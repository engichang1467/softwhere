"""Issue #86. Three nested rules. This module uses no labels or model clients."""
from collections import Counter,defaultdict
from math import comb
import numpy as np

def decide(approve,unique,x,y,box,width,height):
    """Return raw, unique and in-box acceptance in original pixel coordinates."""
    if type(approve) is not bool or type(unique) is not bool:
        raise ValueError("required explicit decision flags")
    if type(box) not in (list,tuple) or len(box)!=4:
        raise ValueError("required four coordinates")
    x0,y0,x1,y1=box
    if any(type(v) is not int for v in (width,height,*box)):
        raise ValueError("required exact integers")
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):
        raise ValueError("invalid rectangle")
    if unique:
        if type(x) is not int or type(y) is not int or not (0<=x<width and 0<=y<height):
            raise ValueError("invalid point")
    elif x is not None or y is not None:
        raise ValueError("unexpected point for abstention")
    gate=approve and unique
    return approve, gate, gate and x0<=x<x1 and y0<=y<y1

def exact_errors(deltas,base,k=32):
    """Count all size-k substitutions. Both offers move together."""
    if len(deltas)!=128 or type(k) is not int or not 0<=k<=128:
        raise ValueError("invalid budget")
    if type(base) is not int or not 0<=base<=256:
        raise ValueError("invalid error count")
    counts=[Counter() for _ in range(k+1)]
    counts[0][base]=1
    for i,change in enumerate(deltas):
        if type(change) is not int or abs(change)>2:
            raise ValueError("invalid offer pair")
        for used in range(min(k,i+1),0,-1):
            for value,count in counts[used-1].items():
                counts[used][value+change]+=count
    total=comb(128,k)
    if sum(counts[k].values())!=total or sum(n*f for n,f in counts[k].items())*128!=total*(128*base+k*sum(deltas)):
        raise ArithmeticError("subset check failed")
    return dict(sorted(counts[k].items()))

def weights(seed=42,draws=20000):
    """Each row gives nonnegative photo multiplicities, with fixed stratum sizes."""
    rng=np.random.default_rng(seed)
    parts=[]
    for n in (32,16,16):
        ids=rng.integers(0,n,size=(draws,n))
        slots=ids+np.arange(draws)[:,None]*n
        part=np.bincount(slots.ravel(),minlength=n*draws).reshape(draws,n)
        if not (part.sum(axis=1)==n).all():raise ArithmeticError("sampling unit")
        parts.append(part)
    return np.concatenate(parts,axis=1)

def paired(values,denominator,weight):
    """Signed photo-level changes. Denominators are constant within each stratum."""
    v=np.asarray(values,dtype=np.int64)
    if v.shape!=(64,) or weight.shape[1]!=64 or denominator<1:raise ValueError("shape")
    dist=(100.0/denominator)*(weight@v)
    bounds=np.percentile(dist,[2.5,97.5,1.25,98.75],method="linear")
    return dict(estimate=100.0*int(v.sum())/denominator,ci95=bounds[:2].tolist(),
                ci975=bounds[2:].tolist(),constant=bool(dist.max()==dist.min()))
