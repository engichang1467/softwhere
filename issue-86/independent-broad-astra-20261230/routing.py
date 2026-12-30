"""Prospective broad routing. No access to annotation truth or any prior study outcome."""
from rules import rank,side,check
from five import choose,independent_choose
from independent import strict
from itertools import product
ARMS="ABCDNERPFU"
LABELS=dict(A='Strict Luna',B='Two-point Luna',C='Astra point veto',D='Astra point + Verify',N='Narrow replacement',E='Broad replacement',R='Uniform random',P='Narrow + random',F='Luna point only',U='Astra point only')
CAP=330
def priority(ids,tag):
    return sorted(ids,key=lambda x:(rank(tag,x),x))
def lists(full,narrow,pool,quota=CAP):
    w,t,s=map(set,[full,narrow,pool])
    assert t<=w<=s
    k=len(w)
    rand=priority(s,'broad-uniform-v1')[:k]
    padded=t|set([i for i in rand if i not in t][:k-len(t)])
    assert len(padded)==len(rand)==k and padded<=set(rand)|w
    # Dispatch broad first, then only the incremental random controls.
    union=priority(w,'broad-core-v1')+[i for i in rand if i not in w]
    assert len(union)==len(set(union))==len(set(rand)|w)
    return dict(broad=sorted(w),narrow=sorted(t),pool=sorted(s),random=sorted(rand),padded=sorted(padded),
                dispatch=union[:quota],overflow=len(union)>quota,uncovered=sorted(set(union[quota:])))
def cohort(r,z,ok):
    args=[r['boxes'],r['width'],r['height'],*z[:3]]
    w,t,y=choose(*args,luna_ok=ok)
    assert (w,t,y)==independent_choose(*args,luna_ok=ok)
    m=ok and z[1] is not None and not any(y['A'])
    assert (not w or m) and (not t or w)
    return bool(w),bool(t),bool(m)
def classify(r,z,ok,seen,arms):
    # flags denote membership in the uniform and padded controls. Off-route policies retain A.
    args=[r['boxes'],r['width'],r['height'],*z]
    w,t,v=choose(*args,luna_ok=ok,astra_ok=seen)
    assert (w,t,v)==independent_choose(*args,luna_ok=ok,astra_ok=seen)
    rand,pad=arms
    check(not (rand or pad) or ok and z[1] is not None and not any(v['A']))
    a=v['A']
    def geom(pt,votes=(True,True)):
        pred=side(*args[:3],votes,pt)[0]
        assert pred==strict(*args[:3],votes,pt)
        return pred
    q=geom(z[3],tuple(x=='accept' for x in z[4])) if seen else a
    v.update(N=q if t else a,R=q if rand else a,P=q if pad else a,
             F=geom(z[1]) if w else a,U=geom(z[3]) if w and seen else a)
    check(set(v)==set(ARMS) and all(sum(x)<=1 for x in v.values()))
    assert all(all(not a[j] or result[j] for j in (0,1)) for result in v.values())
    assert v['E']==(q if w else a)
    return v

def test():
    n=0
    for j in range(1,13):
        ids=[str(i) for i in range(j)]
        for k in range(j+1):
            for h in range(k+1):
                a=lists(ids[:k],ids[:h],ids)
                assert a==lists(ids[k-1::-1] if k else [],ids[:h][::-1],ids[::-1])
                assert len(a['random'])==len(a['padded'])==k
                assert set(a['narrow'])<=set(a['padded'])
                assert set(a['dispatch'])==set(ids[:k])|set(a['random'])
                for gap in range(j+1):
                    q=lists(ids[:k],ids[:h],ids,gap)
                    assert q['dispatch']==a['dispatch'][:gap] and q['overflow']==(len(a['dispatch'])>gap)
                    n+=1
    s=[None,(0,0),(3,3),(5,5),(4,2),(8,5)]
    v=['accept','unresolved',None,'mismatch','multiple']
    r=dict(boxes=[[0,0,4,4],[4,0,8,4]],width=10,height=6)
    j=0
    for x,y,p,m,z in product(s,s,s,product(v,repeat=2),product(['accept','mismatch',None],repeat=2)):
        sig=[x,y,m,p,z];ok=None not in m;seen=None not in z
        w,t,eligible=cohort(r,sig,ok)
        a=classify(r,sig,ok,seen,(eligible,t))
        b=classify(dict(r,boxes=r['boxes'][::-1]),[x,y,m[::-1],p,z[::-1]],ok,seen,(eligible,t))
        assert all(a[k]==b[k][::-1] for k in ARMS)
        if not ok or not seen:assert a['E']==a['A']
        if not w:assert a['E']==a['B']==a['A']
        j+=1
    print('Routing and exchange checks',n,j)
if __name__=='__main__':test()

