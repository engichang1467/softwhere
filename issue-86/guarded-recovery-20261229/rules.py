"""Issue #86. Guarded recovery. Routing is blind to reference annotations and Astra."""
import hashlib, math
from collections import defaultdict
from decimal import Decimal
LIMIT=112
def check(ok,why='failed'):
    if not ok:raise ValueError(why)
def rank(tag,k):
    return hashlib.sha256(('softwhere-guard-v1/'+tag+'/42/'+k).encode('ascii')).hexdigest()
def side(boxes,w,h,accepted,p):
    check(all(type(x) is int and x>0 for x in [w,h]))
    check(len(boxes)==len(accepted)==2 and all(type(k) is bool for k in accepted))
    for b in boxes:
        check(len(b)==4 and all(type(n) is int for n in b))
        l,t,r,d=b
        check(0<=l<r<=w and 0<=t<d<=h)
    a,b=boxes
    check(a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1])
    if p is None:return (False,False),(False,False)
    check(len(p)==2 and all(type(n) is int for n in p))
    x,y=p
    check(0<=x<w and 0<=y<h)
    inside=[l<=x<r and t<=y<d for l,t,r,d in boxes]
    return tuple(a and i for a,i in zip(accepted,inside)),tuple(a and not i for a,i in zip(accepted,inside))
def guard(keep,miss,alt):
    for b in (keep,miss,alt):check(len(b)==2 and all(type(x) is bool for x in b))
    check(sum(keep)<=1 and sum(alt)<=1 and not any(x and y for x,y in zip(keep,miss)))
    if any(keep):return tuple(keep)
    return tuple(u and v for u,v in zip(miss,alt))
def uncertainty(screen):
    """Original four Luna screening flags. Exact wording ties add the low-margin flag."""
    stack=defaultdict(list);d={}
    for r in screen:
        check(set(r)=={'id','scene','width','height','word','loc'})
        i=r['id'];check(i not in d)
        stack[r['scene']].append(r)
        w=r['word'];p=r['loc']
        a=int(p['choice']!='unique')
        if w['choice']=='unresolved':a+=1
        else:
            probs=sorted([Decimal(str(x)) for x in w['probabilities'].values()],reverse=True)
            a+=int(Decimal(str(w['confidence']))<Decimal('0.80'))+int(probs[0]-probs[1]<Decimal('0.25'))
        d[i]=a
    for rows in stack.values():
        r,s=rows
        a,b=r['loc'],s['loc']
        check(r['width']==s['width'] and r['height']==s['height'])
        if a['choice']==b['choice']=='unique':
            if 10000*((a['x']-b['x'])**2+(a['y']-b['y'])**2)<=9*(r['width']**2+r['height']**2):
                d[r['id']]+=1;d[s['id']]+=1
    return d
def select(eligible,score):
    check(set(eligible)==set(score) and all(type(b) is bool for b in eligible.values()))
    check(all(type(n) is int and 0<=n<=4 for n in score.values()))
    k=min(sum(eligible.values()),LIMIT)
    g=sorted((i for i in eligible if eligible[i]),key=lambda i:rank('random',i))[:k]
    u=sorted(eligible,key=lambda i:(-score[i],rank('ties',i)))[:k]
    r=sorted(eligible,key=lambda i:rank('random',i))[:k]
    return dict(guard=g,uncertainty=u,random=r)
