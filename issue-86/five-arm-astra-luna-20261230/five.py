"""Five-arm policies. The inputs are model verdicts and native pixel coordinates, never target labels."""
from rules import side,check
from independent import strict
from itertools import product
ARMS='ABCDE'
VERDICTS=('accept','multiple','invalid','mismatch','unidentifiable','unresolved',None)
EMPTY=(False,False)
def choose(rect,w,h,screen,point,votes,apoint=None,avotes=(None,None),*,luna_ok=True,astra_ok=True):
    check(len(votes)==len(avotes)==2 and all(x in VERDICTS for x in (*votes,*avotes)))
    def hit(p):return side(rect,w,h,(True,True),p)[0]
    first,second,ast=map(hit,(screen,point,apoint))
    a,miss=side(rect,w,h,tuple(x=='accept' for x in votes),point)
    e=side(rect,w,h,tuple(x=='accept' for x in avotes),apoint)[0]
    broad=luna_ok and None not in votes and any(miss) and not any(a)
    trig=tuple(broad and first[j] and second[j] and votes[j]=='mismatch' and votes[1-j]=='accept' for j in (0,1))
    b=trig if any(trig) else a
    c=tuple(p and t for p,t in zip(trig,ast)) if any(trig) and astra_ok else a
    d=tuple(p and t=='accept' for p,t in zip(c,avotes)) if any(trig) and astra_ok else a
    e=e if broad and astra_ok else a
    results=dict(zip(ARMS,[a,b,c,d,e]))
    for j in range(2):
        check(a[j]<=d[j]<=c[j]<=b[j] and d[j]<=e[j])
    check(all(sum(x)<=1 for x in results.values()))
    return broad,any(trig),results
def independent_choose(rect,w,h,screen,point,votes,apoint=None,avotes=(None,None),*,luna_ok=True,astra_ok=True):
    v=tuple(x=='accept' for x in votes)
    kept=strict(rect,w,h,v,point)
    allowed=luna_ok and all(vote is not None for vote in votes) and point is not None and not any(kept) and any(v)
    res={a:kept for a in ARMS}
    other=None
    if allowed:
        if astra_ok:res['E']=strict(rect,w,h,tuple(x=='accept' for x in avotes),apoint)
        if 'accept' in votes and 'mismatch' in votes and screen:
            k=votes.index('mismatch')
            left,top,right,bottom=rect[k]
            if all(a in range(left,right) and b in range(top,bottom) for a,b in (screen,point)):
                other=k
                res['B']=(k==0,k==1)
                if astra_ok and apoint and apoint[0] in range(left,right) and apoint[1] in range(top,bottom):
                    res['C']=res['B']
                    if avotes[k]=='accept':res['D']=res['B']
    return allowed,other is not None,res
def test():
    spots=(None,(0,0),(2,2),(5,2),(4,0),(8,4),(9,4))
    rectangles=[[0,0,4,4],[4,0,9,4]]
    n=b=t=discordant=0
    for x,y,v,p,z in product(spots,spots,product(VERDICTS,repeat=2),spots,product(['accept','mismatch','multiple',None],repeat=2)):
        flag=(None not in v,None not in z)
        opts=dict(luna_ok=flag[0],astra_ok=flag[1])
        aa=choose(rectangles,10,5,x,y,v,p,z,**opts)
        assert aa==independent_choose(rectangles,10,5,x,y,v,p,z,**opts)
        q,r,d=aa
        q1,r1,d1=choose(rectangles[::-1],10,5,x,y,v[::-1],p,z[::-1],**opts)
        assert (q,r)==(q1,r1) and all(d[h]==d1[h][::-1] for h in ARMS)
        n+=1;b+=q;t+=r;discordant+=int(d['C']!=d['D'])
    for args in [([[0,0,2,3],[1,1,3,4]],10,8,None,None,('accept','accept')), (rectangles,10,5,(0,5),None,('mismatch','accept'))]:
        try:choose(*args)
        except ValueError:continue
        raise AssertionError('invalid geometry')
    assert discordant and t and b
    print(n,'cases plus exchange symmetry',b,'broad',t,'triggers',discordant,'C/D differences')
if __name__=='__main__':test()
