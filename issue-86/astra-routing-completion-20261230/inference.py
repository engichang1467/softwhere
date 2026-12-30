"""Finite population and photo-level calculations. Python 3.11+, standard library only."""
from collections import Counter,defaultdict
from math import comb,fsum,sqrt,floor,ceil
import random,hashlib,itertools
SEEDS=20000
SLOTS=[0,14,30,45,61,75,90,119,150,180,194]
LABELS={'A':'Strict Luna','B':'Keep corrections','E':'Broad conflict','R':'Uniform all','P':'Narrow + random','H':'Keep + random','J':'Conflict first','O':'Outside first','U':'Keep + point'}
CODES='RPHJOU'
def order(ids,seed):
    def number(i):
        return hashlib.sha256(f'sw86-completion-v1/{seed}/{i}'.encode('utf-8')).digest(),i
    return sorted(ids,key=number)
def policies(permutation,parts):
    narrow=[i for i in permutation if parts[i]=='T']
    other=[i for i in permutation if parts[i]!='T']
    wide=[i for i in other if parts[i]=='D']
    rest=[i for i in other if parts[i]=='O']
    return dict(R=permutation,P=narrow+other,H=other,J=wide+rest,O=rest+wide,U=other)
def strata(code):
    return {'E':('TD',),'R':('TDO',),'P':('T','DO'),'H':('DO',),'U':('DO',),'J':('D','O'),'O':('O','D')}[code]
def base(code):return 190 if code in 'HJOU' else 204
def pmf(signs,k):
    """Count every draw without replacement via the multivariate hypergeometric law."""
    c=Counter(signs);n=sum(c.values())
    assert 0<=k<=n and set(c)<={-1,0,1}
    ways=Counter()
    for w in range(max(0,k-c[0]-c[-1]),min(c[1],k)+1):
        for loss in range(max(0,k-w-c[0]),min(c[-1],k-w)+1):
            ways[w-loss]+=comb(c[1],w)*comb(c[-1],loss)*comb(c[0],k-w-loss)
    assert sum(ways.values())==comb(n,k)
    return ways
def quantile(a,q):
    j=(len(a)-1)*q
    return a[floor(j)]+(j-floor(j))*(a[ceil(j)]-a[floor(j)])
def iq(d,pr):
    z=sum(d.values());acc=0
    for v,c in sorted(d.items()):
        acc+=c
        if acc>=z*pr:return v
    raise ValueError('mass')
def exact(cells,code,k):
    """Each anonymous cell stores partition, strict gain, point-only gain and frequency."""
    if code=='E' and k!=75 or k>sum(row[3] for row in cells if row[0] in ''.join(strata(code))):return None
    counts=Counter({base(code):1});remain=k;expected=base(code);add=rec=0.;col=2 if code=='U' else 1
    for part in strata(code):
        signs=[row[col] for row in cells if row[0] in part for _ in range(row[3])]
        amount=min(remain,len(signs));remain-=amount
        if amount:
            raw=pmf(signs,amount)
            expected-=amount*sum(signs)/len(signs)
            add+=amount*signs.count(-1)/len(signs);rec+=amount*signs.count(1)/len(signs)
            updated=Counter()
            for total,c in counts.items():
                for step,f in raw.items():updated[total-step]+=c*f
            counts=updated
    assert remain==0
    z=sum(counts.values());mean=sum(v*f for v,f in counts.items())/z
    assert abs(mean-expected)<1e-9
    sd=sqrt(fsum((v-mean)**2*(f/z) for v,f in counts.items()))
    chance=lambda m:sum(f for v,f in counts.items() if v<=m)/z
    return dict(mean=mean,sd=sd,minimum=min(counts),maximum=max(counts),lo=iq(counts,.025),median=iq(counts,.50),hi=iq(counts,.975),
                lt_E=chance(168),le_E=chance(169),le_previous_R=chance(152),le_previous_P=chance(150),added=add,restored=rec,
                probability={str(e):f/z for e,f in sorted(counts.items())})
def describe(values):
    u=sorted(values)
    return dict(mean=fsum(u)/len(u),lo=quantile(u,.025),median=quantile(u,.50),hi=quantile(u,.975),minimum=u[0],maximum=u[-1])
def photo_test(hist):
    """Rows store split, edge status, numerator of expected error delta with denominator 180, frequency."""
    g=defaultdict(list)
    for split,group,delta,n in sorted(hist):g[(split,group)].extend([delta]*n)
    N=sum(len(v) for v in g.values());assert N==465
    scale=lambda k:100*k/(6*180*N)
    rng=random.Random(42)
    v=[sum(sum(rng.choices(a,k=len(a))) for a in g.values()) for j in range(SEEDS)]
    delta=scale(sum(sum(a) for a in g.values()))
    ci=describe([scale(t) for t in v])
    ci.update(estimate=delta,count=N,dist={str(x):k for x,k in sorted(Counter(v).items())},effect=ci['hi']<-.20)
    return ci
def exact_grid(cells):
    return {code:{str(k):f for k in SLOTS if (f:=exact(cells,code,k))} for code in 'ERPHJOU'}
def test():
    n=0
    for a,b,c in itertools.product(range(5),repeat=3):
        s=[1]*a+[0]*b+[-1]*c
        for k in range(len(s)+1):
            assert pmf(s,k)==Counter(sum(w) for w in itertools.combinations(s,k));n+=1
    assert exact([['T',1,1,14],['D',0,0,61],['O',1,-1,119]],'H',180)['mean']==71
    for j in range(200):
        clusters={str(i):'T' if i<14 else 'D' if i<75 else 'O' for i in range(194)}
        route=policies(order(clusters,j),clusters)
        assert route==policies(order(list(reversed(clusters)),j),clusters)
        assert all(len(set(ids))==len(ids) for ids in route.values())
        assert all(len(ids)==(194 if code in 'RP' else 180) for code,ids in route.items())
        assert all(clusters[i]!='T' for code in 'HJOU' for i in route[code])
        assert set(route['J'][:61])==set(i for i,t in clusters.items() if t=='D')
        assert all(clusters[i]=='O' for i in route['O'][:119])
    print(n,'exact-distribution checks and 200 assignment checks passed')
if __name__=='__main__':test()

