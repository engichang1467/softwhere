"""Frozen vetoes, geometry, and inference on anonymous grouped photo counts."""
import math,itertools
from decimal import Decimal
from collections import defaultdict
import numpy as np
ORDER=('KEEP','ALL65','JOINT','RIVAL','DUAL65','DUAL','WEAK','UNION')
TYPES=('multiple','unidentifiable','invalid')
VOTES=('accept','multiple','unidentifiable','mismatch','invalid','unresolved')
def policy(first,selected,rival,prob):
    """Only evaluate a strict approval. No reference fields are inputs."""
    assert first in ('unique',*TYPES) and selected=='accept' and rival in VOTES
    assert math.isfinite(prob) and 0<=prob<=1
    eligible=first in TYPES
    dual=rival=='accept'
    weak=eligible and prob<=.50
    flags=(False,eligible,eligible and not(first=='unidentifiable' and rival=='mismatch'),
           eligible and rival!='mismatch',eligible and dual,dual,weak,dual or weak)
    return [k for k,x in zip(ORDER,flags) if x]
def independent(first,labels,probs,j):
    assert labels[j]=='accept'
    z=set()
    if labels.count('accept')==2:z.update(['DUAL','UNION'])
    if first!='unique':
        z.add('ALL65')
        if labels[1-j]!='mismatch':z.add('RIVAL')
        if 'RIVAL' in z or first!='unidentifiable':z.add('JOINT')
        if 'DUAL' in z:z.add('DUAL65')
        if Decimal(str(probs[j]))<=Decimal('.50'):z.update(['WEAK','UNION'])
    return [x for x in ORDER if x in z]
def pointbox(p,boxes):
    if p is None:return -2
    x,y=p
    assert type(x)==type(y)==int
    hits=[k for k,(l,t,r,b) in enumerate(boxes) if l<=x<r and t<=y<b]
    assert len(hits)<=1
    return hits[0] if hits else -1
def displacement(point,object_box,axis,sign,frame):
    """Signed distance from the landmark center and whether the click clears its facing edge."""
    if point is None:return None,None
    left,right=object_box[axis],object_box[axis+2];x=point[axis]
    return sign*(2*x-left-right)/(2*frame[axis]), (x>=right if sign==1 else x<left)
def tests():
    for f,r,v in itertools.product(['unique',*TYPES],VOTES,[.3,.499999,.5,.500001,.8,1.]):
        val=policy(f,'accept',r,v)
        assert val==independent(f,['accept',r],[v,.5],0)==independent(f,[r,'accept'],[.5,v],1)
        assert ('UNION' in val)==bool(set(val)&{'DUAL','WEAK'})
        assert 'KEEP' not in val and ('DUAL65' in val)==('ALL65' in val and 'DUAL' in val)
    assert 'WEAK' in policy('multiple','accept','mismatch',.5)
    assert 'WEAK' not in policy('unique','accept','accept',.5)
    assert 'DUAL' not in policy('invalid','accept','unresolved',1)
    a=((0,0,10,10),(10,0,20,10))
    assert pointbox((10,3),a)==1 and pointbox((20,2),a)==-1 and pointbox(None,a)==-2
    assert displacement((10,2),a[0],0,1,[20,10])==(.25,True)
    assert displacement((10,3),a[1],0,-1,[20,10])==(.25,False)
    assert displacement((5,3),a[0],0,1,[20,10])==(0.,False)
def exact_upper(k,n):
    if n==0:return None
    if k==n:return 100.
    if not k:return 100*(1-.025**(1/n))
    c=np.array([math.lgamma(n+1)-math.lgamma(n-i+1)-math.lgamma(i+1) for i in range(k+1)])
    i=np.arange(k+1);lo=0.;hi=1.
    for _ in range(56):
        p=(lo+hi)/2
        if np.exp(c+i*np.log(p)+(n-i)*np.log1p(-p)).sum()>.025:lo=p
        else:hi=p
    return hi*100
def sign(b,w):
    n=b+w
    if not n:return None
    return min(1.,(2*sum(math.comb(n,k) for k in range(min(b,w)+1)))/(2**n))
def division(x,y):
    return x/y if y else None
def resample(hist):
    # Joint vectors contain the numbers of wrong and correct withdrawals for each policy.
    strata=defaultdict(list)
    ncol=2*len(ORDER)
    for r in hist:
        assert len(r)==ncol+3 and r[-1]>0
        assert all(type(x)==int and x>=0 for x in r[2:])
        assert all(f+l<=3 for f,l in zip(r[2:-1:2],r[3:-1:2]))
        strata[tuple(r[:2])].append(r[2:])
    rng=np.random.Generator(np.random.PCG64(42));draws=np.zeros((20000,ncol),dtype=np.int64)
    n=sum(t[-1] for t in hist)
    for k in sorted(strata):
        a=np.array(sorted(strata[k]),dtype=np.int64);count=a[:,-1];size=int(count.sum())
        draws+=rng.multinomial(size,count/size,size=20000)@a[:,:-1]
    out={};unit=100/(6*n)
    for a,k in enumerate(ORDER):
        f=2+2*a;l=f+1
        events=lambda test:sum(h[-1] for h in hist if test(h))
        F=sum(h[f]*h[-1] for h in hist);L=sum(h[l]*h[-1] for h in hist)
        gross=events(lambda r:r[l]>0)
        z=dict(F=F,L=L,withheld=F+L,veto_precision=division(100*F,F+L),loss_photos=gross,
               repaired_photos=events(lambda r:r[f]>0),both=events(lambda r:r[f]>0 and r[l]>0),upper=exact_upper(gross,n))
        for label,b in [('keep',0),('all',1)]:
            bf=2+2*b;bl=bf+1
            effect=lambda r:(r[l]-r[f])-(r[bl]-r[bf])
            delta=sum(effect(r)*r[-1] for r in hist)
            better=events(lambda r:effect(r)<0);worse=events(lambda r:effect(r)>0)
            d=(draws[:,l-2]-draws[:,f-2])-(draws[:,bl-2]-draws[:,bf-2])
            low,high=np.quantile(d*unit,[.025,.975],method='linear')
            more={label+'_w'+str(w):sum((r[l]-r[bl]-w*(r[f]-r[bf]))*r[-1] for r in hist) for w in (1,2,5,10)}
            z.update(more)
            for field,v in dict(delta=delta,pp=delta*unit,low=float(low),high=float(high),better=better,worse=worse,tie=n-better-worse,sign=sign(better,worse)).items():
                z[label+'_'+field]=v
        z['signal']=z['keep_high']<0 and z['all_high']<0 and L==0 and z['upper']<.5
        out[k]=z
    return out
if __name__=='__main__':tests();print('Policy and geometry invariants passed')

