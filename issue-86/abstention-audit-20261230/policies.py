"""Offline abstention rules. The mask function receives no references or prompt strings."""
import math
from decimal import Decimal
from collections import Counter, defaultdict
import numpy as np
RULES={
'A1':'First Luna point in box','A2':'Rival marked mismatch','A3':'Luna acceptance at least 80%','A4':'All three strict checks',
'B3':'Within 3% of image diagonal','B25':'Within 25% of box diagonal','B10':'Inside 10% inset','BV':'Rival below 80% acceptance','B0':'Withhold all overrides',
'R1':'Second Luna point agrees','R2':'No first-point contradiction','R3':'Both Luna points agree','R4':'Rival marked mismatch','J':'B3 plus R3'}
BASES=['A','B','M','P','HM','OM','HP','OP']
def variants(base):
    return ['Keep']+[k for k in RULES if k[0]=='A' or (base!='A' and (k[0]=='B' or (base!='B' and (k!='R4' or base.endswith('M')))))]
def hit(boxes,p):
    if p is None:return -1
    assert len(p)==2 and all(type(i)==int for i in p)
    x,y=p
    got=[j for j,(l,t,r,b) in enumerate(boxes) if l<=x<r and t<=y<b]
    assert len(got)<=1
    return got[0] if got else -1
def near(u,v,w,h,pct):
    if u is None or v is None:return False
    return 10000*sum((i-j)**2 for i,j in zip(u,v))<=pct**2*(w*w+h*h)
def inset(p,b):
    if p is None:return False
    l,t,r,d=b;x,y=p
    return 10*min(x-l,r-x)>=r-l and 10*min(y-t,d-y)>=d-t
def masks(stage,j,boxes,w,h,u,v,lv,probs,rv=None):
    """Return vetoes only. For pure point runs there is no rival Astra input."""
    assert stage in ['A','B','R'] and j in (0,1)
    first=hit(boxes,u);second=hit(boxes,v)
    if stage=='A':
        good={'A1':first==j,'A2':lv[1-j]=='mismatch','A3':probs[j] is not None and Decimal(str(probs[j]))>=Decimal('.8')}
        good['A4']=all(good.values())
    if stage=='B':
        l,t,r,b=boxes[j]
        good={'B3':near(u,v,w,h,3),'B25':near(u,v,r-l,b-t,25),'B10':inset(u,boxes[j]) and inset(v,boxes[j]),
              'BV':probs[1-j] is not None and Decimal(str(probs[1-j]))<Decimal('.8'),'B0':False}
        good['J']=good['B3']
    if stage=='R':
        good={'R1':second==j,'R2':first!=1-j,'R3':first==j==second}
        if rv is not None:good['R4']=rv=='mismatch'
        good['J']=good['R3']
    return frozenset(k for k,v0 in good.items() if not v0)
def checkrules():
    a=[[0,0,30,40],[30,0,60,40]]
    assert hit(a,(29,39))==0 and hit(a,(30,0))==1 and hit(a,(60,0))==hit(a,None)==-1
    assert near((4,4),(7,4),60,80,3) and not near((4,4),(7,5),60,80,3)
    assert inset((3,4),a[0]) and not inset((2,4),a[0])
    assert not near(None,None,1,1,3) and not inset(None,a[0])
    for level in ['A','B','R']:
        for u in [None,(12,8),(41,9),(60,40)]:
            for v in [None,(4,3),(18,19),(30,0),(50,40)]:
                for j in (0,1):
                    for r in [None,'accept','mismatch','unresolved','multiple']:
                        vl=('accept','mismatch');pr=(.8,.79)
                        g=masks(level,j,a,60,80,u,v,vl,pr,r)
                        assert g==masks(level,1-j,a[::-1],60,80,u,v,vl[::-1],pr[::-1],r)
                        if level!='R':assert g==masks(level,j,a,60,80,u,v,vl,pr)
                        else:assert g-{'R4'}==masks(level,j,a,60,80,u,v,vl,pr)
    assert {'A1','A2','A3','A4'}==masks('A',0,a,60,80,None,(1,2),('accept','unresolved'),(None,None))
    assert 'A3' not in masks('A',0,a,60,80,None,(1,2),('accept','unresolved'),(.8,None))
    assert 'BV' in masks('B',0,a,60,80,(1,1),(1,2),('mismatch','accept'),(.3,.80))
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
def infer(hist):
    """Columns after stratum are wrong approvals prevented, correct ones lost, then frequency."""
    strata=defaultdict(list)
    for a,b,f,l,c in hist:
        assert all(type(n)==int and n>=0 for n in (f,l,c)) and f+l<=3 and c>0
        strata[(a,b)].append((f,l,c))
    rng=np.random.Generator(np.random.PCG64(42))
    d=np.zeros((20000,2),dtype=np.int64)
    for k in sorted(strata):
        z=np.array(sorted(strata[k]),dtype=np.int64);counts=z[:,-1];n=int(counts.sum())
        d+=rng.multinomial(n,counts/n,size=20000)@z[:,:-1]
    n=sum(r[-1] for r in hist)
    f,l=[sum(r[i]*r[-1] for r in hist) for i in [2,3]]
    better=sum(r[-1] for r in hist if r[2]>r[3]);worse=sum(r[-1] for r in hist if r[2]<r[3])
    harmed=sum(r[-1] for r in hist if r[3]);saved=sum(r[-1] for r in hist if r[2])
    both=sum(r[-1] for r in hist if r[2] and r[3])
    pct=100/(6*n);x,y=np.quantile((d[:,1]-d[:,0])*pct,[.025,.975],method='linear')
    return dict(n=n,F=f,L=l,pp=(l-f)*pct,low=float(x),high=float(y),harmed=harmed,repaired=saved,both=both,
        upper=exact_upper(harmed,n),better=better,worse=worse,tied=n-better-worse,sign=sign(better,worse))
def calc(good,false,f,l,n=2046):
    ratio=lambda x,y: x/y if y else None
    assert 0<=f<=false and 0<=l<=good<=2*n
    return dict(approved=good+false-f-l,coverage=100*(good+false-f-l)/(3*n),false=false-f,correct=good-l,
        miss=2*n-good+l,errors=2*n-good+l+false-f,precision=ratio(100*f,f+l),retained=ratio(100*(good-l),good),
        removed=ratio(100*f,false),break_even=ratio(l,f),**{'w'+str(w):l-w*f for w in (1,2,5,10)})
if __name__=='__main__':checkrules();print('Policy invariants passed')

