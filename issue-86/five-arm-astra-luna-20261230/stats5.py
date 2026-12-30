"""Predeclared inference, recomputable from anonymous photo counts with Python 3.11+."""
from collections import Counter,defaultdict
import itertools,math,random,hashlib
ARMS="ABCDE";B=20000;SEED=42
COMPS=['D-B','C-B','D-C','B-A','C-A','D-A','E-A','E-B','E-C','E-D']
def prob(w,l):
    return sum(math.comb(w+l,j) for j in range(w,w+l+1))/2**(w+l)
def up(x,n):
    if n==0:return None
    if x==0:return 100*(1-.025**(1/n))
    if x==n:return 100.
    lo,hi=0.,1.
    for _ in range(68):
        p=(lo+hi)*.5
        z=math.fsum(math.exp(math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p)) for i in range(x+1))
        if z>.025:lo=p
        else:hi=p
    return hi*100
def chance(n,p,least=6):
    if not n:return 0.
    return max(0.,1-math.fsum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(min(least,n+1))))
def quant(arr,p):
    t=(len(arr)-1)*p;j=math.floor(t);return arr[j]+(arr[math.ceil(t)]-arr[j])*(t-j)
def estimate(hist,draws=B):
    # Each row = source, cohort, five offer error totals, number of photos.
    sizes=defaultdict(list)
    for i,r in enumerate(hist):sizes[(r[0],r[1])].extend([i]*r[-1])
    n=sum(map(len,sizes.values()));N=n*6
    def d(i,cmp):return hist[i][2+ARMS.index(cmp[0])]-hist[i][2+ARMS.index(cmp[2])]
    ds={c:[(i,d(i,c)) for i in range(len(hist)) if d(i,c)] for c in COMPS}
    values={c:[] for c in COMPS};rng=random.Random(SEED)
    for _ in range(draws):
        weights=Counter(j for tag in sorted(sizes) for j in rng.choices(sizes[tag],k=len(sizes[tag])))
        for c in COMPS:values[c].append(sum(weights[i]*v for i,v in ds[c]))
    out={}
    for c in COMPS:
        delta=sum(hist[i][-1]*d(i,c) for i in range(len(hist)))
        freq=Counter(values[c]);order=hashlib.sha256(','.join(map(str,values[c])).encode()).hexdigest()
        a=sorted(values[c]);z=lambda x:100*x/N
        better=sum(hist[i][-1] for i,v in ds[c] if v<0);worse=sum(hist[i][-1] for i,v in ds[c] if v>0)
        points=[d(i,c) for i in range(len(hist))]
        out[c]=dict(change=delta,delta=z(delta),ci95=[z(quant(a,p)) for p in (.025,.975)],ci975=[z(quant(a,p)) for p in (.0125,.9875)],
          better=better,worse=worse,tied=n-better-worse,delete_one=[100*(delta-x)/(N-6) for x in [max(points),min(points)]],
          sha256=order,distribution={str(k):v for k,v in sorted(freq.items())})
    return out
def primary(cells,complete,delta):
    # One randomly prioritized trigger per photo, chosen before Astra and the reference key.
    n=sum(cells.values());w=cells.get('probe_veto',0);l=cells.get('target_veto',0)
    k=l+cells.get('target_keep',0)
    e=prob(w,l);u=up(l,k)
    req=dict(delivery=complete,superiority=e<=.025,retention=u is not None and u<5,losses_zero=l==0,panel_direction=delta<0)
    return dict(n=n,wins=w,losses=l,supported=k,discordant=w+l,prob=e,upper=u,
        cells=dict(cells),checks=req,passes=all(req.values()),power_ceiling=chance(n,2/22),
        veto_price_breakeven=l/w if w else None)
def test():
    assert prob(0,0)==1 and prob(5,0)>.025 and prob(6,0)<=.025 and math.isclose(prob(7,1),9/256)
    assert up(0,71)>5>up(0,72) and up(1,1)==100 and up(0,0)==None
    check=primary(dict(target_keep=72,probe_veto=6),True,-6);assert check['passes']
    assert not primary(check['cells'],False,-6)['passes']
    rows=[['test','a',1,2,1,1,0,2],['train','b',0,1,1,2,1,1],['test','a',1,1,1,1,1,2]]
    p=estimate(rows);assert p['D-B']['change']==-1
    rng=random.Random(SEED)
    raw=[sum(rng.choices([-1,-1,0,0],k=4))+sum(rng.choices([1],k=1)) for j in range(B)]
    assert p['D-B']['sha256']==hashlib.sha256(','.join(map(str,raw)).encode()).hexdigest()
    print('Exact paired test, zero-loss margin, sample planning, missing data and 20,000 draws verified')
if __name__=='__main__':test()
