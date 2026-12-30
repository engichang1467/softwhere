"""Independent reference for bounded whole-photo effects and planning power, Python standard library."""
import math,random,hashlib
from settings import STRATA,SIZES,B,OFFERS,SEED,MARGIN,N,MIN_PHOTOS

def quantile(x,p):
    v=(len(x)-1)*p
    a=math.floor(v);b=math.ceil(v)
    return x[a]+(v-a)*(x[b]-x[a])

def power(g,h,n=N):
    assert g>=0 and h>=0 and g+h<1
    # Mutually exclusive improved / harmed / unchanged planning outcomes.
    miss=math.fsum(math.comb(n,k)*g**k*(1-g-h)**(n-k) for k in range(MIN_PHOTOS))
    return max(0.0,(1-h)**n - miss)

def upper_bad(x,n,alpha=.025):
    if n==0:return None
    if x==n:return 100.
    if x==0:return 100*(1-alpha**(1/n))
    # Solve Binom(n,p) CDF(x)=alpha.
    lo,hi=0.,1.
    for _ in range(72):
        p=(lo+hi)/2
        mass=math.fsum(math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n+1-k)+k*math.log(p)+(n-k)*math.log1p(-p)) for k in range(x+1))
        if mass>alpha:lo=p
        else:hi=p
    return 100*hi

def reference(groups):
    assert tuple(map(len,groups))==SIZES
    for h,s in enumerate(groups):
        assert all(type(d) is int and -(2 if h==0 else 1)<=d<=2 for d in s)
    rng=random.Random(SEED)
    x=[sum(sum(rng.choices(a,k=len(a))) for a in groups) for _ in range(B)]
    hashed=hashlib.sha256((','.join(map(str,x))).encode()).hexdigest()
    x.sort()
    D=sum(groups,[])
    e=math.prod(1-.5*d for d in D)
    return dict(draw_sha=hashed,improved=sum(i<0 for i in D),worse=sum(i>0 for i in D),error_change=sum(D),ci975=[100*quantile(x,p)/OFFERS for p in (.0125,.9875)],ci95=[100*quantile(x,p)/OFFERS for p in (.025,.975)],e_margin=e/(1+MARGIN/50)**N,e_upper_pp=50*(1-(e*.025)**(1/N)))
