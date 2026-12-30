"""Predeclared factorial effects and encounter-level risks on anonymous photo records."""
import math,random,json
from collections import Counter,defaultdict
import numpy as np
CODES=['HM','OM','HP','OP']
FACTOR=['route','point','interaction']
SLOTS=330
ALPHA=.025/6
SEEDS=20000
DRAWS=20000
SEED=42
def quota(n):
    return min(330,max(int(n>0),5*n//12))
def cdf(k,n,p):
    if k<0:return 0.
    if p<=0:return 1.
    if p>=1:return float(k>=n)
    z=[math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p) for i in range(k+1)]
    return min(1.,math.fsum(math.exp(t) for t in z))
def upper(k,n,alpha=ALPHA):
    assert type(k)==int and type(n)==int and 0<=k<=n
    if n==0:return None
    if k==n:return 100.
    if k==0:return 100*(1-alpha**(1/n))
    lo=0;hi=1
    for j in range(54):
        mid=(lo+hi)*.5
        if cdf(k,n,mid)>alpha:lo=mid
        else:hi=mid
    return hi*100
# Photo vector. b = errors after keeping all B decisions.
FIELDS=['b','d','o','dm','om','dp','op','hm42','om42','hp42','op42']
def score(v,n,census=True):
    a=np.atleast_2d(v).astype(float)
    b,d,o,dm,om,dp,op,hm42,om42,hp42,op42=a.T
    size=d+o;k=np.minimum(SLOTS,np.maximum((size>0).astype(float),np.floor(5*size/12)))
    frac=lambda v,t:np.divide(v,t,out=np.zeros_like(t),where=t>0)
    uniform=frac(k,size);po=frac(np.minimum(o,k),o);pd=frac(np.maximum(k-o,0),d)
    raw={'HM':b-uniform*(dm+om),'OM':b-pd*dm-po*om,
         'HP':b-uniform*(dp+op),'OP':b-pd*dp-po*op}
    if not census:raw=dict(zip(CODES,[b-hm42,b-om42,b-hp42,b-op42]))
    result={key:100*value/(6*n) for key,value in raw.items()}
    hm,om,hp,op=[result[key] for key in CODES]
    result['route']=((om-hm)+(op-hp))/2
    result['point']=((hp-hm)+(op-om))/2
    result['interaction']=(op-om)-(hp-hm)
    result['route_marked']=om-hm;result['route_point']=op-hp
    result['point_uniform']=hp-hm;result['point_outside']=op-om
    result['B']=100*b/(n*6)
    for key in CODES:result[key+'-B']=result[key]-result['B']
    return result
def infer(hist,census=True):
    # Compressed exchangeable photo vectors retain all three prompts and both boxes.
    group=defaultdict(list)
    for r in hist:
        assert len(r)==len(FIELDS)+3 and r[-1]>0
        group[tuple(r[:2])].append(r[2:])
    rng=np.random.Generator(np.random.PCG64(SEED));draws=np.zeros((DRAWS,len(FIELDS)),dtype=np.int64);n=0
    total=np.zeros(len(FIELDS),dtype=np.int64)
    for g in sorted(group):
        z=np.array(sorted(group[g]),dtype=np.int64);cases=z[:,:-1];counts=z[:,-1];l=int(counts.sum())
        n+=l;total+=counts@cases
        draws+=rng.multinomial(l,counts/l,size=DRAWS)@cases
    truth=score(total,n,census);reps=score(draws,n,census);out={}
    for tag,q in reps.items():
        lo,hi,adjust=np.quantile(q,[.025,.975,1-ALPHA],method='linear')
        out[tag]=dict(estimate=float(truth[tag][0]),low=float(lo),high=float(hi),adjusted_upper=float(adjust),
                 priority=bool(adjust<-.20) if tag in ['route','point'] else None)
    return out
def safety(cases,n=2046):
    out={}
    for k in CODES:
        v=cases[k];assert 0<=v<=n
        out[k]=dict(photos=v,rate=100*v/n,upper=upper(v,n),nominal=upper(v,n,.025),pass_limit=upper(v,n)<.5)
    return out
def test():
    assert quota(0)==0 and quota(1)==1 and quota(180)==75 and quota(792)==quota(850)==330
    assert upper(0,2046)<.50 and upper(4,2046)>.5
    for k in range(14):
        p=upper(k,2046)/100
        assert abs(cdf(k,2046,p)-ALPHA)<1.e-9
    for d,o in [(0,0),(0,8),(8,0),(6,9),(7,11),(400,540),(4,1)]:
        vec=[30,d,o,d,-o,0,o,0,2,-1,3];n=6;z=score(vec,n)
        k=quota(d+o)
        assert np.isclose(z['OM'][0],100*(30+min(o,k)-max(0,k-o))/36)
        assert np.isclose(z['OP'][0],100*(30-min(k,o))/36)
        assert np.isclose(z['route'],(z['route_marked']+z['route_point'])/2)
        f=score(vec,n,False);assert np.isclose(f['OP'][0],75)
    hist=[['test','edge',1,1,0,1,0,1,0,0,0,0,0,120],['train','interior',2,0,1,0,1,0,1,0,0,0,0,1926]]
    y=infer(hist);assert y['HM']['low']==y['HM']['high'] and y['interaction']['estimate']==0
    print('Tested assignment scaling, exact bound inversion, interaction sign, empty strata and 20,000 paired photo resamples')
if __name__=='__main__':test()

