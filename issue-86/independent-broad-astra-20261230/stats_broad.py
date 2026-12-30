"""Predeclared inference, recomputable from anonymous photo counts with Python 3.11+."""
from collections import Counter,defaultdict
import itertools,math,random,hashlib
ARMS="ABCDNERPFU";B=20000;SEED=42
COMPS=['E-B','E-A','E-D','E-N','E-R','E-P','N-B','E-U','U-F','E-F','D-C','C-B','D-B','B-A','R-A','P-A','N-A','U-A','F-A','E-C','N-D']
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
    # Each row = source, cohort, ten offer error totals, number of photos.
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
def gate(hist,contrasts,harms,delivery):
    n=sum(x[-1] for x in hist)
    a=contrasts['E-B'];w=a['better'];l=a['worse']
    low=a['ci95'][0];high=a['ci95'][1]
    f=harms['added_photos'];m=harms['lost_photos']
    assert 0<=m<=n and 0<=f<=n
    upper_f=up(f,n);upper_m=up(m,n)
    conditions={'practical':high<-.20,'new_probe':upper_f<.5,'supported':upper_m<.5,'complete':bool(delivery)}
    return dict(photos=n,lower=low,upper=high,benefit_pp=-a['delta'],win=w,loss=l,tie=n-w-l,directional_p=prob(w,l),added=f,lost=m,false_upper=upper_f,loss_upper=upper_m,checks=conditions,passed=all(conditions.values()))
def sensitivity(primary,n_unknown):
    # A missing expression can change its E-minus-B error difference from -2 to +2 (or vice versa).
    jitter=400*n_unknown/(6*primary['photos'])
    return [-primary['benefit_pp']-jitter,-primary['benefit_pp']+jitter]
def test():
    assert prob(0,0)==1 and prob(6,0)<=.025 and math.isclose(prob(7,1),9/256)
    assert up(0,735)>.5>up(0,736) and up(1,1)==100 and up(0,0)==None
    rows=[]
    for split,x,n in [('test',1,2),('train',-1,1),('test',0,2)]:
        row=[1]*len(ARMS);row[ARMS.index('E')]+=x
        rows.append([split,'edge',*row,n])
    p=estimate(rows);assert p['E-B']['change']==1
    rng=random.Random(SEED)
    sim=[sum(rng.choices([1,1,0,0],k=4))+sum(rng.choices([-1],k=1)) for j in range(B)]
    assert p['E-B']['sha256']==hashlib.sha256(','.join(map(str,sim)).encode()).hexdigest()
    t=[['train','edge',*[0]*10,1050]]
    facts={'E-B':dict(better=30,worse=2,ci95=[-.56,-.21],delta=-.41)}
    g=dict(added_photos=0,lost_photos=0)
    assert gate(t,facts,g,True)['passed']
    assert not gate(t,facts,g,False)['passed']
    assert not gate(t,facts,dict(g,lost_photos=3),True)['passed']
    facts['E-B']['ci95'][1]=-.2
    assert not gate(t,facts,g,True)['passed']
    print('Checked paired signs, exact harm bounds, strict inequalities and 20000 paired draws.')
if __name__=='__main__':test()

