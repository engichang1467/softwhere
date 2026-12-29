from rules import *
from independent import audit,synthetic_crosscheck,schedules
from reference import planning_power
from itertools import product
import json
def mustfail(f,*args):
    try:f(*args)
    except (ValueError,TypeError):return
    raise AssertionError('accepted malformed input')
def main():
    res=synthetic_crosscheck()
    states=list(product(product((False,True),repeat=2),[None,(0,0),(4,4),(5,0),(9,4),(0,5),(10,0),(11,7)]))
    boxes=((0,0,5,5),(5,0,10,5))
    for (a,x),(b,y) in product(states,states):
        k,c=side(boxes,12,8,a,x)
        q,_=side(boxes,12,8,b,y)
        alt=guard(k,c,q)
        z=audit(boxes,12,8,a,x,b,y)
        assert (k,q,alt,any(c) and not any(k))==(z['luna'],z['full'],z['guard'],z['eligible'])
        k2,c2=side(boxes[::-1],12,8,a[::-1],x)
        assert guard(k2,c2,q[::-1])==alt[::-1]
    for p in ((True,0),(-1,0),(0.0,0),(12,0),(0,8),(None,1)):
        mustfail(side,boxes,12,8,[True,True],p)
    for n in [0,1,111,112,113,1024]:
        ids=[str(i) for i in range(1024)]
        e={k:i<n for i,k in enumerate(ids)}
        s={k:int(k)%5 for k in ids}
        x=select(e,s)
        ref=schedules([e[i] for i in ids],sorted(range(1024),key=lambda j:rank('random',ids[j])),sorted(range(1024),key=lambda j:(-s[ids[j]],rank('ties',ids[j]))))
        assert all(x[k]==[ids[j] for j in ref['uniform' if k=='random' else k]] for k in x)
    report=dict(checks=res,geometry=1024,inverse=1024,quotas=6,invalid=6,planning=[(g,h,planning_power(g,h)) for g,h in [(1/16,0),(1/32,0),(1/32,.00025),(1/32,.001),(.02,0)]])
    print(json.dumps(report,sort_keys=True))
if __name__=='__main__':main()
