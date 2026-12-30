"""Nine preregistered rules and paired resampling of anonymous photo summaries."""
import math,itertools
import numpy as np
from collections import defaultdict
from decimal import Decimal
CODES=('KEEP','ALL','MULT','UNID','INV','SEM','RIVAL','JOINT','SCORE')
TYPES=('multiple','unidentifiable','invalid')
VOTES=('accept','mismatch','multiple','unidentifiable','invalid','unresolved')
def veto(first,chosen,rival,pick=None,other=None):
    """Precondition is an eligible strict approval. Return only codes that would withdraw it."""
    if first not in TYPES or chosen!='accept' or rival not in VOTES:raise ValueError('out of scope')
    sem=first!='unidentifiable'
    contrast=rival!='mismatch'
    margin=pick is not None and other is not None and Decimal(str(pick))-Decimal(str(other))>=Decimal('.25')
    flags=(False,True,first=='multiple',first=='unidentifiable',first=='invalid',sem,
           contrast,sem or contrast,sem or contrast or not margin)
    return [c for c,test in zip(CODES,flags) if test]
def other_rule(first,verdict,prob,j):
    """Independent keep-list construction given a candidate index."""
    assert first in TYPES and j in (0,1) and verdict[j]=='accept'
    k=1-j
    allowed={'KEEP'}
    if first=='multiple':allowed.update(['INV','UNID'])
    elif first=='invalid':allowed.update(['MULT','UNID'])
    else:allowed.update(['MULT','INV','SEM'])
    if verdict[k]=='mismatch':
        allowed.add('RIVAL')
        if 'SEM' in allowed:
            allowed.add('JOINT')
            if all(u is not None for u in prob) and Decimal(str(prob[j]))>=Decimal(str(prob[k]))+Decimal('0.25'):
                allowed.add('SCORE')
    return [c for c in CODES if c not in allowed]
def tests():
    for reason,rival,p,q in itertools.product(TYPES,VOTES,[.9,.5,.75,None],[.5,.499,.501,None]):
        actual=veto(reason,'accept',rival,p,q)
        assert actual==other_rule(reason,('accept',rival),(p,q),0)
        assert actual==other_rule(reason,(rival,'accept'),(q,p),1)
        assert ('JOINT' in actual)==('SEM' in actual or 'RIVAL' in actual)
        assert 'KEEP' not in actual and 'ALL' in actual
        assert [x for x in actual if x!='SCORE']==[x for x in veto(reason,'accept',rival) if x!='SCORE']
    for args in [(None,'accept','mismatch'),('unique','accept','mismatch'),('invalid','mismatch','accept'),('multiple','accept',None)]:
        try:veto(*args)
        except ValueError:continue
        raise AssertionError('ineligible action')
    assert 'SCORE' not in veto('unidentifiable','accept','mismatch',.75,.50)
    assert 'SCORE' in veto('unidentifiable','accept','mismatch',.75,.501)
    assert 'JOINT' in veto('unidentifiable','accept','unresolved')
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
def compare(hist):
    """Each tuple contains source, edge status, F, L, wrong retained, correct retained, frequency."""
    strata=defaultdict(list)
    for part,edge,f,l,b,g,n in hist:
        assert all(type(e)==int and e>=0 for e in (f,l,b,g,n)) and f+l+b+g<=3 and n>0
        strata[(part,edge)].append((f,l,b,g,n))
    rng=np.random.Generator(np.random.PCG64(42))
    res=np.zeros((20000,4),dtype=np.int64);t=np.zeros(4,dtype=np.int64)
    N=sum(h[-1] for h in hist)
    for key in sorted(strata):
        a=np.array(sorted(strata[key]),dtype=np.int64)
        cases=a[:,:4];counts=a[:,4];size=int(counts.sum())
        t+=counts@cases
        res+=rng.multinomial(size,counts/size,size=20000)@cases
    f,l,b,g=map(int,t)
    affected=sum(n for _,__,F,L,B,G,n in hist if F+L+B+G)
    exposed=sum(n for _,__,F,L,B,G,n in hist if L+G)
    damage=sum(n for _,__,F,L,B,G,n in hist if L)
    saves=sum(n for _,__,F,L,B,G,n in hist if F)
    obs=dict(photos=N,cases=affected,valid_photos=exposed,F=f,L=l,bad_kept=b,good_kept=g,harm=damage,repairs=saves,
             upper=exact_upper(damage,N),valid_upper=exact_upper(damage,exposed),veto_precision=division(100*f,f+l),
             retained_precision=division(100*g,g+b),retention=division(100*g,g+l),false_removed=division(100*f,f+b))
    for name,i,j in [('keep',1,0),('all',2,3)]:
        dx=int(t[i]-t[j]);p=100/(6*N)
        low,high=np.quantile((res[:,i]-res[:,j])*p,[.025,.975],method='linear')
        better=sum(h[-1] for h in hist if h[i+2]<h[j+2]);worse=sum(h[-1] for h in hist if h[i+2]>h[j+2])
        for field,val in dict(delta=dx,pp=p*dx,low=float(low),high=float(high),better=better,worse=worse,tie=N-better-worse,sign=sign(better,worse)).items():
            obs[name+'_'+field]=val
    for w in (1,2,5,10):
        obs['keep_w'+str(w)]=l-w*f;obs['all_w'+str(w)]=w*b-g
    return obs
if __name__=='__main__':tests();print('Rule invariants passed')

