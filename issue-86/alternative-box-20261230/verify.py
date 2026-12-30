"""Check the published aggregate package using the Python standard library only.
Run inside the extracted folder. No network and no access to any photograph.
This cannot authenticate original inputs, provider calls or the suitability of a description.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from math import isclose, fsum,prod, floor,ceil
from random import Random
import csv,json,sys
def demand(pass_test):
    if not pass_test:raise ValueError('Aggregate evidence check failed')
def main():
    root=Path(__file__).resolve().parent
    listing={}
    for row in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,name=row.split('  ',1)
        demand(Path(name).name==name and name not in listing and len(h)==64)
        demand(not (root/name).is_symlink() and h==sha256((root/name).read_bytes()).hexdigest())
        listing[name]=h
    d=json.loads((root/'aggregate.json').read_bytes())
    n=d['cohort'];t=d['stats'];s=d['stages'];m=d['methods'];cost=d['nano'];u=d['usage']
    demand(d['offers']==n*4 and n==d['source']['distinct_authors'])
    demand(d['training']==0 and not d['released'] and not d['defaults_changed'])
    demand(d['receipt_sha']==u['tip'] and d['route_sha']==d['before']['schedule_sha']==u['schedule_sha'])
    demand(d['before']['held']==u['held']==d['holds']==0 and cost==u['spend'] and cost+u['permanent']==d['max_cost']<=u['peak']<=8*10**9)
    demand(u['new_tasks']==sum(a['n']+a.get('unknown',0) for a in s.values())==sum(u['status'].values()))
    demand(u['new_tasks']==u['additional']+d['interruption']['attempted'] and u['permanent']==sum(a.get('permanent',0) for a in s.values()))
    demand(d['before']['permanent']>=1536000 and d['unknown_max']==u['permanent'] and d['max_cost']<=8*10**9)
    demand(sum(a['nano'] for a in s.values())==cost and d['luna_nano']==d['before']['spend']==sum(a['nano'] for k,a in s.items() if not k.startswith('a_')))
    for key,stage in s.items():
        fresh,hit,write,out=(8000,400,10000,40000) if key.startswith('a_') else (100,10,125,500)
        cache=stage['cached'];writes=stage['cache_writes'];normal=stage['inputs']-cache-writes
        demand(min(cache,writes,normal)>=0 and stage['uncertain']==0)
        tokens=0 if key in ('verify','describe') else stage['outputs']
        demand(normal*fresh+cache*hit+writes*write+tokens*out==stage['nano'])
    def tasks(a):return a['n']+a.get('unknown',0)
    demand(s['describe']['n']==d['source']['unique_descriptions'] and tasks(s['screen'])==tasks(s['point'])==2*n and tasks(s['verify'])==4*n-2*u['missing_screen'])
    demand(u['missing_screen']==s['screen']['unknown'])
    demand(3*u['union']==sum(tasks(a) for k,a in s.items() if k.startswith('a_')))
    demand(d['unique_bundles']==u['union']<=d['quota'] and d['slots']==u['quota']<=u['eligible']==d['slots_broad'])
    demand(d['funnel']['trigger']==d['slots'] and d['slots']==sum(d['disposition'].values()))
    for key,a in m.items():
        q=a['changes']
        demand(a['offers']==4*n and a['supported']==a['retained']+a['withheld']==3*n//2)
        demand(a['errors']==a['withheld']+a['false_accepts']==m['luna']['errors']+q['added_probe']+q['lost']-q['recovered']-q['removed_probe'])
        demand(a['false_accepts']==a['ambiguous']+a['absent']+a['wrong_box'])
        demand(isclose(a['error_pct'],100*a['errors']/(4*n)))
    for measure in ['recovered','added_probe']:
        demand(m['replace']['changes'][measure]==m['corroborated']['changes'][measure]+m['same']['changes'][measure])
    for var in ['stratum','part','kind','occluded','subtype','screen_flags']:
        rows=[a['methods'] for tag,a in d['subsets'].items() if tag.startswith(var+'=')]
        for policy in m:
            for metric in ['offers','retained','withheld','false_accepts','errors']:
                demand(sum(q[policy][metric] for q in rows)==m[policy][metric])
    photos=[dict(zip(t['hist_fields'],a)) for a in t['hist'] for j in range(a[-1])]
    demand(len(photos)==n)
    for method,v in m.items():
        if method!='raw':demand(sum(q[method] for q in photos)==v['errors'])
    for contrast,v in t['intervals'].items():
        one,two=contrast.split('-');changes=[x[one]-x[two] for x in photos]
        demand(v['error_change']==sum(changes)==m[one]['errors']-m[two]['errors'])
        demand(v['improved']==sum(j<0 for j in changes) and v['worse']==sum(j>0 for j in changes) and v['tied']==changes.count(0))
        demand(isclose(100*sum(changes)/(4*n),v['delta_pp']))
    q=m['corroborated']['changes'];demand(q['lost']==q['removed_probe']==0 and q['recovered']==sum(v['repairs'] for v in photos) and q['added_probe']==sum(v['harms'] for v in photos))
    demand(all(x['corroborated']-x['luna']==x['harms']-x['repairs'] and x['repairs']+x['harms']<=x['trigger']<=x['broad']<=2 for x in photos))
    demand(t['risk']['all']['events']==sum(x['harms']>0 for x in photos) and sum(x['trigger'] for x in photos)==d['slots'])
    groups=[[p['corroborated']-p['luna'] for p in photos if p['stratum']==name] for name in ('ordinary','ambiguous','absent')]
    demand([len(g) for g in groups]==[n//2,n//4,n//4])
    stream=Random(42)
    draws=[sum(sum(stream.choices(g,k=len(g))) for g in groups) for _ in range(20000)]
    demand(Counter(draws)=={int(k):v for k,v in t['draws'].items()})
    pk=t['primary'];demand(pk['draw_sha']==sha256(','.join(map(str,draws)).encode()).hexdigest())
    draws.sort()
    def qc(p):
        z=19999*p;j=floor(z);return 100*(draws[j]+(draws[ceil(z)]-draws[j])*(z-j))/(n*4)
    for a,b in [('ci95',.025),('ci975',.0125)]:
        for i,k in enumerate([b,1-b]):
            demand(isclose(qc(k),pk[a][i],abs_tol=1e-10) and isclose(qc(k),t['intervals']['corroborated-luna'][a][i],abs_tol=1e-10))
    # Rebuild the secondary intervals with the same row order, using aggregated multiplicities.
    # No NumPy or private IDs needed.
    rows=[dict(zip(t['hist_fields'],r)) for r in t['hist']]
    ids=[[i for i,x in enumerate(rows) if x['stratum']==g for _ in range(x['photos'])] for g in ('ordinary','ambiguous','absent')]
    pairs={name:tuple(name.split('-')) for name in t['intervals']}
    scored={name:[(i,q[a]-q[b]) for i,q in enumerate(rows) if q[a]!=q[b]] for name,(a,b) in pairs.items()}
    all_draws={s:[] for s in pairs}
    random2=Random(42)
    for _ in range(20000):
        obs=Counter(j for g in ids for j in random2.choices(g,k=len(g)))
        for name,delta in scored.items():all_draws[name].append(sum(obs[i]*v for i,v in delta))
    def endpoint(v,j):
        pos=19999*j
        return 100*(v[floor(pos)]+(v[ceil(pos)]-v[floor(pos)])*(pos-floor(pos)))/(n*4)
    for name,v in all_draws.items():
        v.sort()
        for level,tail in [('ci95',.025),('ci975',.0125)]:
            for k,p in enumerate((tail,1-tail)):
                demand(isclose(endpoint(v,p),t['intervals'][name][level][k],abs_tol=1e-10))
    import math
    for name,z in t['risk'].items():
        size,harm=z['denom'],z['events']
        if size and harm<size:
            v=z['upper975']/100
            tail=sum(math.comb(size,k)*v**k*(1-v)**(size-k) for k in range(harm+1))
            demand(isclose(tail,.025,abs_tol=1e-9))
        elif size:demand(z['upper975']==100)
        else:demand(z['upper975'] is None)
    e=prod(1-y/2 for g in groups for y in g)/(1+d['margin']/50)**n
    demand(isclose(e,pk['e_margin'],rel_tol=1e-10))
    flags=[sum(y<0 for g in groups for y in g)>=d['min_photo'],qc(.9875)<0,e>=40,q['added_probe']==0,q['lost']==0]
    demand(flags==[t['tests'][name] for name in ['practical_photo_min','delta_upper_negative','margin_e40','zero_added_probes','zero_lost_supported']])
    demand(t['passes_stat']==all(flags) and all(d['checks'].values()))
    demand(d['original_incomplete'] and d['descriptive_only'] and d['passes'] is False)
    missing=d['missingness'];r=missing['analysis'];m0=missing['missing_expressions']
    demand(m0>=1 and r['complete_expressions']['offers']==4*n-2*m0 and r['complete_photos']['offers']==4*(n-missing['missing_photos']))
    demand(r['lower']['error_change']==pk['error_change']-m0 and r['upper']['error_change']==pk['error_change']+m0)
    demand(missing['new_probe_bounds']==[q['added_probe'],q['added_probe']+m0])
    demand(d['study'] in (root/'registration.md').read_text() and d['amendment'] in (root/'amendment.md').read_text() and d['route_sha'] in (root/'routing.md').read_text())
    table=list(csv.DictReader(open(root/'policies.csv',encoding='utf-8')))
    demand(len(table)==len(m) and all(int(r['errors'])==m[r['policy']]['errors'] for r in table))
    print('All aggregate checks passed.',len(listing),'file hashes,',n,'photos, 20,000 matched draws for every contrast, confirmed USD',cost/1e9,'and advancement decision',d['passes'])
if __name__=='__main__':main()
