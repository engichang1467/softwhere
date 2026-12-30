"""Verify the released aggregate arithmetic on Python 3.11+. No network or raw photographs needed."""
import csv,sys,json,math,random,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from stats_broad import estimate,gate,up,prob,sensitivity
from routing import ARMS
from future import scenarios
def main():
    assert __debug__
    z=Path(__file__).resolve().parent
    saved=set()
    for line in (z/'SHA256SUMS.txt').read_text().splitlines():
        h,f=line.split('  ',1)
        assert Path(f).name==f and f not in saved and not (z/f).is_symlink()
        assert hashlib.sha256((z/f).read_bytes()).hexdigest()==h
        saved.add(f)
    assert len(saved)==40 and len([p for p in saved if p.endswith('.png')])==14
    read=lambda k:json.loads((z/k).read_bytes())
    a=read('aggregate.json');q=a['flow'];x=a['all_cost'];l=a['luna']
    n=q['n'];m=a['subsets']['all']['counts'];t=a['primary']
    assert n==465 and q['pass1']==785 and q['pass2']==n and q['staged']==6700
    assert sum(q['prompts'].values())==n*3 and sum(q['split'].values())==sum(q['cohort'].values())==n
    assert q['historical_sources']==11934 and q['minimum_distance']>=33
    assert not a['release'] and not a['defaults_changed'] and not a['training']
    assert read('audit.json')==dict(arms=10,comparisons=21,matched=True,offers=6*n,unique=x['new_tasks'])
    for k in ['pool','random','triggers','broad','overlap','scheduled','uncovered','pad_overlap']:
        assert x[k]==l[k]
    assert x['pool']>=x['broad']==x['random']>=x['triggers']
    assert x['scheduled']+x['uncovered']==2*x['broad']-x['overlap']
    assert x['overflow']==bool(x['uncovered']) and x['scheduled']<=330
    assert sum(x['status'].values())==x['new_tasks']==n*12-2*x['missing_screen']+3*x['scheduled']
    assert l['new_tasks']==n*12-2*x['missing_screen']
    assert 0<=x['spend']<=x['exposure']==x['spend']+x['permanent']<=x['peak']<=8_000_000_000 and not x['held']
    spend=unknown=luna=0
    for k,v in a['stages'].items():
        p,rc,w,o=[8000,400,10000,40000] if k.startswith('a_') else [100,10,125,500]
        paid=v['inputs']-v['cached']-v['cache_writes'];assert paid>=0 and not v['uncertain']
        nano=paid*p+rc*v['cached']+w*v['cache_writes']+(0 if k=='verify' else o*v['outputs'])
        assert v['nano']==nano
        assert v['attempts']>=v['settled']>=v['ties']
        assert v['attempts']-v['settled']==a['failures'].get(k,0)
        spend+=nano;unknown+=v.get('unknown',0)
        if not k.startswith('a_'):luna+=nano+v.get('unknown',0)
    assert sum(v['attempts'] for v in a['stages'].values())==x['new_tasks']
    assert spend==x['spend'] and unknown==x['permanent']
    fees=a['costs']
    assert fees['A']==fees['B']==fees['F']==luna==l['exposure']
    assert fees['C']<=fees['N']==fees['D']<=fees['E']<=x['exposure']
    assert fees['U']<=fees['E'] and fees['P']<=x['exposure'] and fees['R']<=x['exposure']
    assert all(a['sizes'][arm][0]==3*x['broad'] for arm in 'ERP')
    assert a['ceiling']==min(fees[c]-luna for c in 'ERP')
    for code,p in a['matched'].items():
        assert p['spend']<=a['ceiling'] and p['bundles']<=x['broad']
        assert p['errors']==m['A']['errors']+p['added']-p['recovered']
    hist=a['hist']
    assert sum(r[-1] for r in hist)==n
    assert all(len(r)==3+len(ARMS) for r in hist)
    for j,k in enumerate(ARMS):
        v=m[k]
        assert v['offers']==6*n and v['kept']+v['miss']==2*n
        assert v['false']==sum(v[tag] for tag in ['wrong','ambiguous','absent','contradiction'])
        assert v['errors']==sum(r[2+j]*r[-1] for r in hist)
        assert v['errors']==v['false']+v['miss']==m['A']['errors']+v['added']-v['recovered']
        for g in ['part','cohort','occlusion','mode','kind','type','area','supplement','domain']:
            rows=[s['counts'][k] for tag,s in a['subsets'].items() if tag.startswith(g+'=')]
            for field in ['miss','false','offers','errors','kept','recovered','added']:
                assert sum(s[field] for s in rows)==v[field]
    assert all(all(z[k]==m[k]['miss']+z['w']*m[k]['false'] for k in ARMS) for z in a['weights'])
    for cmp,g in a['changes'].items():
        assert g['harm']==g['added']+g['lost'] and g['benefit']==g['removed']+g['recovered']
        assert g['harm']-g['benefit']==m[cmp[0]]['errors']-m[cmp[-1]]['errors']
    assert sum(h[-1] for h in a['harms'])==n
    for j,name in enumerate(['recovered','removed','lost','added']):
        assert sum(h[j]*h[-1] for h in a['harms'])==a['changes']['E-B'][name]
        assert sum(h[-1] for h in a['harms'] if h[j])==a['changes']['E-B'][name+'_photos']
    exp=estimate(hist)
    assert len(exp)==21 and {k:{f:v for f,v in row.items() if f!='sha256'} for k,row in exp.items()}==a['contrasts']
    # Independent full-photo effect simulation.
    slots=defaultdict(list)
    for row in hist:
        slots[tuple(row[:2])].extend([row[2+ARMS.index('E')]-row[2+ARMS.index('B')]]*row[-1])
    rng=random.Random(42)
    ys=[sum(sum(rng.choices(slots[g],k=len(slots[g]))) for g in sorted(slots)) for j in range(20000)]
    assert hashlib.sha256(','.join(map(str,ys)).encode()).hexdigest()==exp['E-B']['sha256']
    delivery=not a['missing_photos'] and not x['overflow'] and not x['permanent'] and x['broad']>0
    primary=gate(hist,exp,a['changes']['E-B'],delivery)
    assert all(t[k]==v for k,v in primary.items())
    for k in ['lost','added']:
        assert up(t[k],x['broad_photos'])==t[k+'_routed_upper']
    assert not t['passed'] and up(0,n)>.5 and a['outer_bounds']==sensitivity(t,a['missing_expressions'])
    for stage,k in [('false_upper','added'),('loss_upper','lost')]:
        p=t[stage]/100
        assert math.isclose(sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(t[k]+1)),.025,abs_tol=1e-9)
    planned=list(csv.DictReader((z/'replication-planning.csv').open()))
    assert [int(k['required_photos']) for k in planned]==[p['required_photos'] for p in scenarios()]
    print('Verified',len(saved),'files,',n,'photographs,',len(ARMS),'policies,',len(exp),'contrasts, 20,000 paired resamples, dollar cap and safety decision.')
if __name__=='__main__':main()

