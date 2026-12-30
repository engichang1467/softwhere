"""Both labeled and rejected edge cases with a permuted position control."""
from itertools import product
from switch import target,decide,routes
from rules import side,rank
from switchref import checkcase, schedule_ref
def prove():
    positions=[None,(0,0),(2,3),(3,0),(6,3),(1,2),(7,0),(4,4),(2,4)]
    pairs=[[0,0,3,4],[3,0,7,4]]
    vals=['accept','mismatch','unidentifiable','invalid','multiple','unresolved']
    cases=0;flags=0
    for box in [pairs,pairs[::-1]]:
        for p,q,L in product(positions,positions,product(vals,repeat=2)):
            state=target(box,8,5,p,q,L)
            alt=target(box[::-1],8,5,p,q,L[::-1])
            assert tuple(state[i][::-1] for i in [0,1,3])==tuple(alt[i] for i in [0,1,3]) and state[2]==alt[2]
            for ap,aa in product(positions,product((True,False),repeat=2)):
                g=side(box,8,5,aa,ap)[0]
                obtained=decide(state,g)
                x,y,z=checkcase(box,8,5,p,q,L,ap,aa)
                assert x==state[2] and y==state[3] and z==obtained
                assert sum(z['corroborated'])<=1
                assert all(not i or j for i,j in zip(z['luna'],z['corroborated']))
                if any(y):
                    flags+=1
                    assert sorted(L)==['accept','mismatch'] and not any(z['luna'])
                    assert sum(z['replace'])==sum(z['same'])+sum(z['corroborated'])
                cases+=1
    assert flags>0
    def decision(p,q,L,z):return decide(target(pairs,8,5,p,q,L),z)
    for vote in vals:
        o=decision((1,2),(2,1),(vote,'accept'),(True,False))
        if vote=='mismatch':
            assert all(o[v]==(True,False) for v in ('points','corroborated','replace')) and o['same']==(False,False)
        elif vote!='accept':assert not any(o['corroborated'])
    for p in [None,(3,0),(7,0)]:
        assert not any(decision(p,(1,2),('mismatch','accept'),(True,False))['corroborated'])
    for n,k in [(0,0),(1,0),(1,1),(64,2),(112,52),(312,312),(313,0),(4096,400)]:
        ids=list(map(str,range(4096)))
        el={i:int(i)<n for i in ids};tri={i:int(i)<k for i in ids};f={i:int(i)%5 for i in ids}
        ref,u=schedule_ref(el,tri,sorted(ids,key=lambda i:rank('random',i)),sorted(ids,key=lambda i:(-f[i],rank('ties',i))))
        new=routes(el,tri,f)
        assert new==ref and sorted(set().union(*new.values()))==u
    print('paired geometric cases',cases,'explicit switches exercised',flags,'route cases 8')
if __name__=='__main__':prove()
