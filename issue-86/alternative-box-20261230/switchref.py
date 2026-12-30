"""Independent exhaustive in-pixel reference. This module never accesses answers or files."""
from independent import strict, eligibility
def checkcase(boxes, width, height, prior, click, votes, confirm, astra_yes):
    positive=tuple(x=='accept' for x in votes)
    keep=strict(boxes,width,height,positive,click)
    single=eligibility(boxes,width,height,positive,click)
    agree=strict(boxes,width,height,astra_yes,confirm)
    chosen=None
    if not any(keep) and sorted(votes)==['accept','mismatch'] and prior and click:
        j=votes.index('mismatch')
        left,top,right,bottom=boxes[j]
        if all(x in range(left,right) and y in range(top,bottom) for x,y in (prior,click)):
            chosen=j
    def one(j):return (j==0,j==1)
    result={p:keep for p in ('luna','same','points','corroborated','replace','broad_same','broad_replace')}
    if single:
        result['broad_same']=tuple(y and z for y,z in zip(positive,agree))
        result['broad_replace']=agree
    if chosen is not None:
        assert single
        result['same']=result['broad_same']
        result['points']=one(chosen)
        result['corroborated']=one(chosen if agree[chosen] else None)
        result['replace']=agree
    return (single,one(chosen),result)
def schedule_ref(el,tri,random_ranked,uncertainty_ranked):
    assert set(el)==set(tri)==set(random_ranked)==set(uncertainty_ranked)
    k=sum(tri.values())
    assert all(el[i] for i in tri if tri[i])
    a=[i for i in random_ranked if el[i]]
    b=[i for i in random_ranked if tri[i]]
    u=uncertainty_ranked[:k]
    r=random_ranked[:k]
    return dict(guard=a,switch=b,random=r,uncertainty=u), sorted(set(a+b+u+r))

