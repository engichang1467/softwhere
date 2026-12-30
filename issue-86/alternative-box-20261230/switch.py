"""Alternative box policy. Only model decisions, blinded screen and geometry enter routing."""
from rules import side,guard,rank,check
EMPTY=(False,False)
def target(boxes,w,h,prior,point,lv):
    check(len(lv)==2)
    check(all(v in ('accept','multiple','unidentifiable','mismatch','invalid','unresolved') for v in lv))
    v=tuple(t=='accept' for t in lv)
    strict,conflict=side(boxes,w,h,v,point)
    broad=any(conflict) and not any(strict)
    one=side(boxes,w,h,(True,True),prior)[0]
    two=side(boxes,w,h,(True,True),point)[0]
    pick=tuple(broad and one[j] and two[j] and lv[j]=='mismatch' and v[1-j] for j in range(2))
    return strict,conflict,broad,pick
def decide(state,astra,where=None):
    strict,conflict,broad,pick=state
    trigger=any(pick)
    check(len(astra)==2 and all(type(v) is bool for v in astra) and sum(astra)<=1)
    same=guard(strict,conflict,astra)
    switched=tuple(t and a for t,a in zip(pick,astra)) if trigger else strict
    if trigger:
        check(broad and not any(strict))
        check(tuple(x or y for x,y in zip(switched,same))==astra and not any(x and y for x,y in zip(switched,same)))
    return dict(luna=strict,corroborated=switched,points=pick if trigger else strict,
        same=same if trigger else strict,replace=astra if trigger else strict,
        broad_same=same if broad else strict,broad_replace=astra if broad else strict)
def routes(eligible,trigger,scores):
    check(eligible.keys()==scores.keys()==trigger.keys())
    check(all(type(eligible[i]) is bool and type(trigger[i]) is bool and (not trigger[i] or eligible[i]) for i in eligible))
    check(all(type(x) is int and 0<=x<=4 for x in scores.values()))
    r=sorted(eligible,key=lambda i:rank('random',i))
    g=[i for i in r if eligible[i]];s=[i for i in g if trigger[i]];k=len(s)
    u=sorted(eligible,key=lambda i:(-scores[i],rank('ties',i)))[:k]
    return dict(guard=g,switch=s,uncertainty=u,random=r[:k])
