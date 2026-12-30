"""Offline prior-visibility evaluator. No credentials, URLs or provider client.

The public demo generates private-free rectangles and simulated choices.
Real panel assembly and its source-specific wire audit are separate.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import comb
from random import Random
import hashlib,json,sys
import numpy as np

SEED=86
DRAWS=20000
NAMES=('oracle','invert','noun','shown_error','hidden_error','first_box','period2','carry','single','both','none',
       'prior_subject','prior_rival','prior_multiple','prior_unidentifiable','prior_invalid')
REASONS=('multiple','unidentifiable','invalid')
RELATIONS=(('to the left of','to the right of'),('above','below'))
def raw(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def digest(x):return hashlib.sha256(raw(x)).hexdigest()
def need(x):
    if not x:raise ValueError('Audit invariant failed')
def rng(*parts):return Random(digest([SEED,*parts]))
def inside(p,box):
    l,t,r,b=box
    return l<=p[0]<r and t<=p[1]<b
def midpoint(b):return [(b[0]+b[2])//2,(b[1]+b[3])//2]
def geom(rect,w,h):
    need(len(rect)==2 and all(type(n) is int and n>0 for n in (w,h)))
    for x in rect:
        l,t,r,b=x
        need(all(type(n) is int for n in x) and 0<=l<r<=w and 0<=t<b<=h and 200*(r-l)*(b-t)>=w*h)
    a,b=rect;out=[]
    for i,span in enumerate((w,h)):
        j=1-i;gap=max(a[i]-b[i+2],b[i]-a[i+2])
        overlap=min(a[j+2],b[j+2])-max(a[j],b[j])
        if 20*gap>=span and 4*overlap>=min(v[j+2]-v[j] for v in (a,b)):
            out.append((i,int(a[i]>b[i])))
    need(len(out)==1)
    return out[0]
def truth(names,boxes,w,h,expr):
    """Independent phrase parser, using integer center ordering."""
    ans=[]
    for j,n in enumerate(names):
        if expr=='the '+n:ans.append(('object',j,j,'none'))
        for d,words in enumerate(RELATIONS):
            for k,phrase in enumerate(words):
                if expr=='the '+n+' '+phrase+' the '+names[1-j]:
                    delta=sum(boxes[j][d::2])-sum(boxes[1-j][d::2])
                    need(delta!=0)
                    supported=(delta>0)==bool(k)
                    ans.append(('true' if supported else 'reversed',j,j if supported else -1,('left','right','above','below')[d*2+k]))
    need(len(ans)==1)
    return ans[0]
def sample16():
    out=[]
    for i in range(16):
        a=i//8;u=12+i%4*3
        boxes=[[u,22,u+40,67],[92,27,142,74]]
        if a:boxes=[[b[1],b[0],b[3],b[2]] for b in boxes]
        if i%2:boxes=boxes[::-1]
        out.append(dict(id=f'example{i:02d}',w=160,h=160,boxes=boxes,names=['cube','sphere'],image=digest(['synthetic',i])))
    return out
def schedule(rows):
    """Return separate client, randomized schedule and answer key. Never send the latter two."""
    rows=sorted(rows,key=lambda r:r['id'])
    n=len(rows);need(n>=8 and n%8==0)
    need(len({r['id'] for r in rows})==len(set(r['image'] for r in rows))==n)
    ss={};quiz={};key={};design={}
    for r in rows:
        ax,lo=geom(r['boxes'],r['w'],r['h']);ss[r['id']]=ax
        need(len(set(r['names']))==2 and all(isinstance(t,str) and t.strip()==t and t for t in r['names']))
    for ax in [0,1]:
        block=[r for r in rows if ss[r['id']]==ax]
        need(len(block)==n//2)
        # Balanced nuisance strata fixed independently before the randomized sequence.
        rng('identity',ax).shuffle(block)
        for j,r in enumerate(block):
            i=r['id'];order=(j%2)^geom(r['boxes'],r['w'],r['h'])[1]
            if order:r={**r,'names':r['names'][::-1],'boxes':r['boxes'][::-1]}
            design[i]=dict(axis=ax,ordered=r,orientation=j%2)
        # Sample one of C(n/2,n/4) allocations on each axis independently.
        perm=sorted(r['id'] for r in block);rng('sequence',ax).shuffle(perm)
        for k,i in enumerate(perm):design[i]['visible_first']=int(k<len(perm)//2)
        candidates=sorted(r['id'] for r in block);rng('candidate',ax).shuffle(candidates)
        for k,i in enumerate(candidates):design[i]['candidate0']=int(k<len(candidates)//2)
    for i in sorted(design):
        info=design[i];r=info['ordered'];b=r['boxes'];nms=r['names'];w,h=r['w'],r['h']
        ax,orient=geom(b,w,h);need(orient==info['orientation'])
        mirror=[list(z) for z in b]
        for z in mirror:z[ax],z[ax+2]=(w,h)[ax]-z[ax+2],(w,h)[ax]-z[ax]
        need(geom(mirror,w,h)==(ax,1-orient) and geom(b[::-1],w,h)==(ax,1-orient))
        exp=[];first=info['candidate0']
        for j in [0,1]:
            head='the '+nms[j];tail=' the '+nms[1-j]
            for mode in ['object','true','reversed']:
                reverse=int(mode=='reversed')
                expr=head if mode=='object' else head+' '+RELATIONS[ax][orient^j^reverse]+tail
                typ,sub,right,direction=truth(nms,b,w,h,expr)
                need((typ,sub,right)==(mode,j,-1 if reverse else j))
                swapped=truth(nms[::-1],b[::-1],w,h,expr)
                need(swapped==(mode,1-j,-1 if reverse else 1-j,direction))
                inv=truth(nms,mirror,w,h,expr)
                need(inv[0]==dict(object='object',true='reversed',reversed='true')[mode])
                exp.append((expr,typ,j,right,direction))
        need(len(set(x[0] for x in exp))==6)
        rng('expression',i).shuffle(exp)
        # One physical candidate ordering for the matched pair and the swapped roles.
        for rank,(expr,typ,j,right,direction) in enumerate(exp):
            uid=digest(['prompt',i,rank])
            quiz[uid]=dict(text=expr,w=w,h=h,image=r['image'],boxes=b)
            key[uid]=dict(photo=i,kind=typ,subject=j,target=right,direction=direction)
        info['candidate0']=first
    plan={}
    for uid,ref in key.items():
        i=ref['photo'];v=design[i]
        for period in (0,1):
            for slot in (0,1):
                j=v['candidate0']^slot;shown=period^v['visible_first']
                task=digest(['slot',uid,period,slot])
                plan[task]=dict(prompt=uid,period=period,slot=slot,candidate=j,visible=shown)
    need(len(plan)==24*n and len(key)==6*n)
    for kind in ('true','reversed'):
        need(Counter(v['direction'] for v in key.values() if v['kind']==kind)=={d:n//2 for d in ('left','right','above','below')})
    return quiz,plan,key,design


def prior(uid,q,mode,j):
    # Synthetic priors only. In the public harness the fixture supplies its own type.
    need(mode in ('subject','rival',*REASONS) and type(j)==int and j in (0,1))
    c=mode if mode in REASONS else 'unique'
    pt=midpoint(q['boxes'][j ^ int(mode=='rival')]) if c=='unique' else [None,None]
    return dict(link=digest([uid,q['image'],q['text']]),choice=c,x=pt[0],y=pt[1])
def validate_prior(uid,q,r):
    need(type(r)==dict and set(r)=={'link','choice','x','y'})
    need(r['link']==digest([uid,q['image'],q['text']]))
    a,b=r['x'],r['y']
    if r['choice']=='unique':need(type(a)==type(b)==int and 0<=a<q['w'] and 0<=b<q['h'])
    else:need(r['choice'] in REASONS and a is None and b is None)
    return dict(choice=r['choice'],x=a,y=b)
def observable(uid,q,j,visible,r):
    c=validate_prior(uid,q,r)
    need(type(visible)==int and visible in (0,1) and type(j)==int and j in (0,1))
    need(set(q)=={'w','h','text','image','boxes'})
    return [q['text'],q['image'],q['boxes'][j]]+([c] if visible else [])
def scenario_mode(name):
    return name[6:] if name.startswith('prior_') else 'subject'
def binding(task,h,q,mode,r,wire=None):
    uid=h['prompt'];v=h['visible'];k=h['candidate']
    pack=observable(uid,q,k,v,r)
    client=digest(pack) if wire is None else wire[uid,k,mode,v]
    return dict(task=task,schedule=digest(h),request=client,origin=digest(r),arm=v,
                period=h['period'],slot=h['slot'],synthetic=True)
def bindall(bundle,mode,wire=None):
    quiz,plan,key,design=bundle
    priors={uid:prior(uid,q,mode,key[uid]['subject']) for uid,q in quiz.items()}
    return {task:binding(task,h,quiz[h['prompt']],mode,priors[h['prompt']],wire) for task,h in plan.items()}
def simulate(name,bundle,manifest):
    """Programmed answers. The simulator can read the key. The payload builder cannot."""
    need(name in NAMES)
    quiz,plan,keys,design=bundle
    special=min(design)
    receipts=[]
    for task,h in plan.items():
        ref=keys[h['prompt']];kind=ref['kind'];j=ref['subject'];v=h['visible']
        x=kind=='reversed';hit=ref['target']
        if name=='invert' and kind!='object':hit=j if x else -1
        if name=='noun':hit=j
        if name=='shown_error' and x and v:hit=j
        if name=='hidden_error' and x and not v:hit=j
        if name=='single' and x and v and ref['photo']==special:hit=j
        if name=='first_box':hit=design[ref['photo']]['candidate0']
        if name=='period2':hit=j if h['period']==1 else -1
        if name=='carry':hit=j if h['period']==1 and not v else -1
        if name.startswith('prior_') and v:
            mode=scenario_mode(name)
            hit=-1 if mode in REASONS else j ^ int(mode=='rival')
        if name=='none':hit=-1
        accept=name=='both' or h['candidate']==hit
        receipt=dict(manifest[task],fixture=name,verdict='accept' if accept else 'mismatch')
        receipts.append(dict(data=receipt,seal=digest(receipt)))
    return receipts
def decode(expected,name,receipts):
    """Accept any arrival order. Reject invalid, missing or duplicate slot bindings."""
    seen={}
    for row in receipts:
        need(type(row)==dict and set(row)=={'seal','data'} and row['seal']==digest(row['data']))
        val=row['data'];task=val['task']
        need(task in expected and task not in seen and val['fixture']==name)
        need(val['verdict'] in ('accept','mismatch','multiple','unidentifiable','invalid','tie'))
        need(raw({k:v for k,v in val.items() if k not in ('fixture','verdict')})==raw(expected[task]))
        seen[task]=val['verdict']
    need(seen.keys()==expected.keys())
    return seen
def score(bundle,expected,name,receipts):
    quiz,plan,keys,design=bundle
    seen=decode(expected,name,receipts)
    results=defaultdict(dict)
    for task,h in plan.items():
        pair=results[h['prompt'],h['visible']]
        need(h['candidate'] not in pair)
        pair[h['candidate']]=seen[task]=='accept'
    need(len(results)==len(quiz)*2)
    out={i:Counter() for i in design}
    for uid,k in keys.items():
        i=k['photo'];z=out[i];j=k['subject'];typ=k['kind']
        change=[]
        for vis in (0,1):
            by=results[uid,vis];need(set(by)=={0,1})
            prefix='v' if vis else 'h'
            pos=int(any(by.values()) if typ=='reversed' else by[j])
            z[prefix+'_'+typ]+=pos
            z[prefix+'_rival']+=int(by[1-j])
            z[prefix+'_both']+=int(all(by.values()))
            z[prefix+'_none']+=int(not any(by.values()))
            z[prefix+'_first']+=int(by[design[i]['candidate0']])
            z[prefix+'_second']+=int(by[design[i]['candidate0']^1])
            z[prefix+'_errors']+=int(by[1-j])+int(by[j]!=(typ!='reversed'))
            change.append(pos)
        z[typ+'_up']+=int(change==[0,1])
        z[typ+'_down']+=int(change==[1,0])
    return [(design[i]['axis'],design[i]['visible_first'],dict(out[i])) for i in sorted(design)]
def randomization(records):
    """Exact two-sided sharp-null test preserving the balanced sequence count per axis."""
    distribution=Counter({0:1});observed=0
    for axis in (0,1):
        vals=[]
        for a,seq,v in records:
            if a!=axis:continue
            delta=v['v_reversed']-v['h_reversed'];observed+=delta
            vals.append(delta if seq else -delta)
        # Enumerate possible sums of the period-1 minus period-2 difference
        # assigned to visible-first units by dynamic programming.
        n=len(vals);dp=Counter({(0,0):1})
        for item in vals:
            temp=dp.copy()
            for (k,t),c in dp.items():temp[k+1,t+item]+=c
            dp=temp
        diffs={2*t-sum(vals):c for (k,t),c in dp.items() if k==n//2}
        need(sum(diffs.values())==comb(n,n//2))
        nxt=Counter()
        for t,m in distribution.items():
            for s,l in diffs.items():nxt[t+s]+=m*l
        distribution=nxt
    ext=sum(c for d,c in distribution.items() if abs(d)>=abs(observed))
    return ext,sum(distribution.values())
def analyze(records):
    n=len(records)
    need(n>0 and n%4==0 and Counter((a,b) for a,b,_ in records)=={k:n//4 for k in product([0,1],repeat=2)})
    result={'photos':n}
    for field in records[0][2]:
        total=sum(v[field] for _,_,v in records);result[field]=total
    d=np.array([[s['v_'+k]-s['h_'+k] for k in ('reversed','true','object')] for _,_,s in records],dtype=int)
    obs=d.sum(axis=0)
    result.update(false_pp=obs[0]*50./n,true_pp=obs[1]*50./n,object_pp=obs[2]*50./n,
                  interaction_pp=(obs[1]-obs[0])*50./n)
    for seq in [0,1]:
        result[['hidden_first','visible_first'][seq]]=100.*sum(t[0] for t,(_,b,_) in zip(d,records) if b==seq)/n
    result['sequence_flag']=result['hidden_first']!=result['visible_first']
    loo=(obs[0]-d[:,0])*50./(n-1)
    result['loo_low']=float(loo.min());result['loo_high']=float(loo.max())
    rg=np.random.Generator(np.random.PCG64(42));b=np.zeros((DRAWS,3),dtype=int)
    for k in product([0,1],repeat=2):
        mat=d[[i for i,v in enumerate(records) if v[:2]==k]]
        mat=mat[np.lexsort(mat.T[::-1])]
        b+=mat[rg.integers(0,len(mat),size=(DRAWS,len(mat)))].sum(axis=1)
    for tag,z in [('false',b[:,0]),('true',b[:,1]),('object',b[:,2]),('interaction',b[:,1]-b[:,0])]:
        lo,hi=np.quantile(z*50./n,[.025,.975],method='linear')
        result[tag+'_low']=float(lo);result[tag+'_high']=float(hi)
    ext,den=randomization(records);result.update(extreme=ext,permutations=den,p=ext/den)
    return result


def check_rates(name,v,records):
    n=v['photos'];m=n*2
    # Reference table is independent of the synthetic response loop.
    # Each arm contains two reversed, two true and two object prompts per photo.
    perfect=(0,m,m)
    high=(m,m,m);empty=(0,0,0)
    right_first=(m,n,n)
    table={'oracle':(perfect,perfect),'invert':((m,0,m),(m,0,m)),'noun':(high,high),
           'shown_error':(perfect,high),'hidden_error':(high,perfect),'first_box':(right_first,right_first),
           'period2':((n,n,n),(n,n,n)),'carry':((n,n,n),empty),'both':(high,high),'none':(empty,empty),
           'single':(perfect,(2,m,m)),'prior_subject':(perfect,high),'prior_rival':(perfect,(m,0,0)),
           **{'prior_'+a:(perfect,empty) for a in REASONS}}
    for z,t in zip(['h','v'],table[name]):
        need(tuple(v[z+'_'+f] for f in ['reversed','true','object'])==t)
        need(v[z+'_both']==(6*n if name=='both' else 0))
        need(v[z+'_rival']==(6*n if name=='both' or name=='prior_rival' and z=='v' else 3*n if name=='first_box' else 0))
    need(v['permutations']==comb(n//2,n//4)**2)
    need(v['interaction_pp']==v['true_pp']-v['false_pp'])
    need(v['false_pp']==(v['reversed_up']-v['reversed_down'])*50/n)
    if name=='period2':need(v['hidden_first']==100 and v['visible_first']==-100 and v['p']==1.)
    if name=='carry':need(v['hidden_first']==0 and v['visible_first']==-100 and v['sequence_flag'])
    if name=='single':
        need(v['false_pp']==100/n and v['loo_low']==0 and v['loo_high']==100/(n-1) and v['p']==1.)
    if name in ('shown_error','hidden_error','prior_subject','prior_rival'):
        need(v['extreme']==2 and v['false_low']==v['false_high']==v['false_pp'])
    if name in ('oracle','invert','noun','none','both','first_box','prior_multiple','prior_invalid','prior_unidentifiable'):
        need(v['p']==1 and v['false_high']==v['false_low']==0)
    if name=='first_box':need(all(v[z+'_first']==6*n and v[z+'_second']==0 for z in ['v','h']))
    if name=='none':need(v['h_none']==v['v_none']==6*n)
    if name=='oracle':need(v['h_errors']==v['v_errors']==0)
def mustfail(thunk):
    try:thunk()
    except (ValueError,KeyError,TypeError,IndexError):return
    raise AssertionError('Invalid control passed')
def faults(bundle,manifest,rows):
    quiz,plan,keys,design=bundle
    fn=lambda r:decode(manifest,'oracle',r)
    bad={'missing':rows[:-1],'duplicate':rows+[rows[0]],'empty':[],'substitution':[rows[1]]+rows[1:],
         'bad_seal':[dict(rows[0],seal='bad')]+rows[1:]}
    a=rows[0]['data']
    for k,val in dict(task='alien',schedule='stale',request='foreign',origin='prior',arm=1-a['arm'],
                      period=1-a['period'],slot=1-a['slot'],synthetic=False,fixture='invert',verdict='garbage',
                      metadata='canary').items():
        t=dict(a,**{k:val});bad['wrong_'+k]=[dict(data=t,seal=digest(t))]+rows[1:]
    for v in bad.values():mustfail(lambda:fn(v))
    uid=next(iter(quiz));q=quiz[uid];r=prior(uid,q,'subject',0)
    invalid=[dict(r,link='foreign'),dict(r,choice='invalid'),dict(r,x=q['w']),dict(r,y=-1),
             dict(r,x=True),dict(r,source='leak'),dict(r,choice='unknown'),None]
    for v in invalid:mustfail(lambda:validate_prior(uid,q,v))
    for field in ['image','text']:
        mustfail(lambda:validate_prior(uid,dict(q,**{field:'tampered'}),r))
    mustfail(lambda:observable(uid,dict(q,answers='canary'),0,0,r))
    for val in ('tie','multiple','invalid','unidentifiable','mismatch'):
        t=dict(a,verdict=val)
        need(fn([dict(data=t,seal=digest(t))]+rows[1:])[a['task']]==val)
    need(fn(rows[::-1])==fn(rows))
    need(inside([2,1],[2,1,4,5]) and not inside([4,1],[2,1,4,5]))
    mustfail(lambda:geom([[0,0,70,70],[60,60,100,100]],100,100))
    return [*bad,*['invalid_prior_'+str(k) for k in range(len(invalid))],
            'image_binding','text_binding','metadata_extra','overlap']
def run(rows,wire=None):
    bundle=schedule(rows);need(bundle==schedule(rows[::-1]))
    quiz,plan,keys,design=bundle
    manifest={mode:bindall(bundle,mode,wire) for mode in ['subject','rival',*REASONS]}
    tests={};rawcounts={};invalid=None
    for name in NAMES:
        bound=manifest[scenario_mode(name)]
        answers=simulate(name,bundle,bound)
        if name=='oracle':invalid=faults(bundle,bound,answers)
        stats=score(bundle,bound,name,answers)
        need(stats==score(bundle,bound,name,answers[::-1]))
        v=analyze(stats)
        check_rates(name,v,stats)
        tests[name]=v
        rawcounts[name]=stats
    return dict(results=tests,counts=rawcounts,rejected=invalid,slots=len(plan),prompts=len(quiz),photos=len(design))
if __name__=='__main__':
    result=run(sample16())
    print('Synthetic controls passed:',len(result['results']),len(result['rejected']))

