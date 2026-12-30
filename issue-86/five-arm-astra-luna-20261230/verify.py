"""Recheck the anonymous study aggregates in the unpacked directory. Python standard library only."""
import json,csv,hashlib,random,math,sys
from collections import defaultdict,Counter
from pathlib import Path
from stats5 import primary,up,estimate,COMPS
def require(x):
    if not x:raise ValueError('public evidence validation failed')
def run():
    z=Path(__file__).resolve().parent
    saved={}
    for line in (z/'SHA256SUMS.txt').read_text().splitlines():
        h,f=line.split('  ',1)
        require(Path(f).name==f and f not in saved and not (z/f).is_symlink())
        require(hashlib.sha256((z/f).read_bytes()).hexdigest()==h);saved[f]=h
    a=json.loads((z/'aggregate.json').read_text())
    n=a['flow']['n'];t=a['all_cost'];r=a['luna']
    import missingness
    require(missingness.uncertainty(a)==json.loads((z/'missingness.json').read_text()))
    require(a['primary']['passes']==False and t['permanent']>=26112000)
    require(n==1536 and not a['defaults_changed'] and not a['release'] and not a['training'])
    require(r['broad']==t['broad'] and r['triggers']==t['triggers'] and r['confirm']==t['confirm'])
    route=(z/'routing.md').read_text()
    require(f"| Distinct Astra bundles scheduled / ceiling | {r['scheduled']} / 312 |" in route and f"| Planned Astra requests | {3*r['scheduled']} |" in route)
    # The published stop notice reports the components of the total.
    import re
    hold=(z/'service-interruption.md').read_text()
    fields=re.search(r'Of the ([\d,]+) planned Luna marked decisions, ([\d,]+) replies arrived, including ([\d,]+) exact ties. Three further attempts have unknown outcomes and ([\d,]+) were still unissued',hold)
    require(fields is not None)
    planned,arrived,ties,remaining=[int(x.replace(',','')) for x in fields.groups()]
    require(ties<=arrived and ties==40 and arrived+3+remaining==planned==a['stages']['verify']['attempts'])
    require(a['stages']['screen']['attempts']+a['stages']['point']['attempts']+arrived+3==13900)
    require(13900+remaining==r['new_tasks'] and a['failures']=={'point':1,'verify':3})
    require('13,900 dispatches' in (z/'README.md').read_text())
    require(t['exposure']==t['spend']+t['permanent']<=t['peak']<=8_000_000_000 and not t['held'])
    s=a['stages'];pre=0
    for stage,v in s.items():
        base,hit,write,rate=[8000,400,10000,40000] if stage.startswith('a_') else [100,10,125,500]
        uncached=v['inputs']-v['cached']-v['cache_writes']
        require(uncached>=0 and not v['uncertain'])
        out=0 if stage=='verify' else v['outputs']
        require(uncached*base+hit*v['cached']+write*v['cache_writes']+rate*out==v['nano'])
        require(v['attempts']>=v['settled']>=v['ties'])
        if not stage.startswith('a_'):pre+=v['nano']+v.get('unknown',0)
    require(pre==r['exposure'] and sum(j['nano'] for j in s.values())==t['spend'])
    require(sum(j.get('unknown',0) for j in s.values())==t['permanent'])
    require(sum(v['attempts'] for v in s.values())==t['new_tasks']==sum(t['status'].values()))
    require(r['new_tasks']==n*12-2*r['missing_screen'] and t['new_tasks']==r['new_tasks']+3*r['scheduled'])
    require(t['scheduled']==min(t['broad'],312) and t['confirm']<=t['triggers']<=t['broad'])
    costs=[a['exposure'][k] for k in 'ABCDE'];require(sorted(costs)==costs and costs[0]==costs[1]==pre and costs[4]==t['exposure'])
    m=a['subsets']['all']['counts'];hist=a['hist']
    require(sum(q[-1] for q in hist)==n)
    for j,k in enumerate('ABCDE'):
        v=m[k]
        require(v['errors']==sum(q[j+2]*q[-1] for q in hist))
        require(v['offers']==6*n and v['miss']+v['kept']==2*n)
        require(v['false']==sum(v[tag] for tag in ('wrong','absent','ambiguous','contradiction')))
        require(v['miss']+v['false']==v['errors']==m['A']['errors']-v['recovered']+v['added'])
        require(v['lost']==v['removed']==0)
        for g in ['cohort','part','type','kind','mode','occlusion','target']:
            rows=[q['counts'][k] for label,q in a['subsets'].items() if label.startswith(g+'=')]
            for param in ('offers','errors','wrong','false','kept','miss','added','recovered'):
                require(sum(h[param] for h in rows)==v[param])
    for x in ['recovered','added']:
        require(m['D'][x]<=m['C'][x]<=m['B'][x] and m['D'][x]<=m['E'][x])
    # Directly reconstruct unweighted and weighted outcomes.
    for row in a['weights']:
        require(all(row[k]==m[k]['miss']+row['w']*m[k]['false'] for k in 'ABCDE'))
    for label in ['confirm','all']:
        xy=a['subsets'][label];cells=xy['decisions']
        for k in 'CD':
            require(sum(v for h,v in cells.items() if h.startswith(k+'_'))==xy['triggers'])
    require(m['B']['recovered']+m['B']['added']==t['triggers'])
    probs=a['primary'];w=probs['wins'];l=probs['losses'];tr=probs['n']
    require(w+l==probs['discordant'] and tr==t['confirm'])
    require(math.isclose(probs['prob'],sum(math.comb(w+l,k) for k in range(l+1))/2**(w+l)))
    upper=probs['upper'];supported=probs['supported']
    if supported and l<supported:
        p=upper/100;require(math.isclose(sum(math.comb(supported,k)*p**k*(1-p)**(supported-k) for k in range(l+1)),.025,abs_tol=1e-10))
    require(primary(probs['cells'],not a['missing_photos'] and not t['overflow'],m['D']['errors']-m['B']['errors'])==probs)
    expected=estimate(hist);require(len(expected)==10 and {k:{z:y for z,y in v.items() if z!='sha256'} for k,v in expected.items()}==a['contrasts'])
    # Separate standard-library replay of the primary bootstrap from repeated photo-level differences.
    strata=defaultdict(list)
    for row in hist:strata[tuple(row[:2])].extend([row[5]-row[3]]*row[-1])
    g=random.Random(42);sample=[sum(sum(g.choices(v,k=len(v))) for v in (strata[j] for j in sorted(strata))) for _ in range(20_000)]
    require(hashlib.sha256(','.join(map(str,sample)).encode()).hexdigest()==expected['D-B']['sha256'])
    arms=list(csv.DictReader((z/'arms.csv').open()))
    require(len(arms)==5 and all(int(e['errors'])==m[e['arm']]['errors'] for e in arms))
    print('Verified',len(saved),'files,',n,'photos,',t['new_tasks'],'attempts, all 10 contrasts and 20,000 primary resamples. Advancement decision',probs['passes'])
if __name__=='__main__':run()
