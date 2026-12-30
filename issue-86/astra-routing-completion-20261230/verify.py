"""Validate exact policy distributions and the primary photo bootstrap using only Python 3.11+."""
import math,json,csv,hashlib
from pathlib import Path
from inference import exact_grid,photo_test,SEEDS,CODES,test
from inference import strata
from math import comb
def expected_fee(groups,c,k=75):
    amt=0.
    for stage in strata(c):
        n=sum(groups[g]['prompts'] for g in stage)
        p=sum(groups[g]['point_fee' if c=='U' else 'cost'] for g in stage)
        take=min(n,k);amt+=p*take/n;k-=take
    assert k==0
    return amt
def risk_prob(groups,c,k=75):
    """Probability of selecting at least one false candidate under the frozen allocation lottery."""
    safe=1.
    for stage in strata(c):
        n=sum(groups[g]['prompts'] for g in stage)
        m=sum(groups[g]['point_false' if c=='U' else 'false'] for g in stage)
        take=min(n,k);safe*=comb(n-m,take)/comb(n,take);k-=take
    assert k==0
    return 1.-safe

def main():
    assert __debug__
    z=Path(__file__).resolve().parent
    matches=set()
    for line in (z/'SHA256SUMS.txt').read_text().splitlines():
        h,k=line.split('  ',1)
        assert k not in matches and Path(k).name==k and not (z/k).is_symlink()
        assert hashlib.sha256((z/k).read_bytes()).hexdigest()==h
        matches.add(k)
    assert matches=={p.name for p in z.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'}
    get=lambda k:json.loads((z/k).read_bytes())
    a=get('results.json');g=a['groups'];c=get('receipt-audit.json');qa=get('reconstruction.json')
    assert a['training']==0 and not a['private_release'] and not a['active_defaults_changed']
    assert c['verified'] and c['paid']==a['attempts']==216 and c['missing']==c['duplicates']==0
    assert qa['seeds']==SEEDS and qa['eligible']==c['bundles']==194 and qa['matched']
    assert a['prior_attempts']+a['attempts']==c['combined']==6162
    assert a['incremental']==c['incremental']<=a['peak']==c['peak']<=a['cap']==2_000_000_000
    assert a['previous']==2299312800 and a['total']==a['previous']+a['incremental']
    assert g['new']['prompts']==72 and g['prior']['prompts']==122 and g['all']['prompts']==194
    assert g['new']['photos']==61 and g['all']['photos']==148
    assert g['T']['prompts']==14 and g['D']['prompts']==61 and g['O']['prompts']==119
    for key,v in g.items():
        assert v['supported']+v['unsupported']==v['correct']+v['false']+v['abstain']==v['prompts']
        assert v['false']==v['wrong']+v['unsupported_false'] and v['net']==v['correct']-v['false']
        assert v['point_correct']-v['correct']==v['lost_to_verify'] and v['point_false']-v['false']==v['protected']
    for tags in [('T','D','O'),('prior','new')]:
        for k in g['all']:
            if k!='photos':assert sum(g[i][k] for i in tags)==g['all'][k]
    for group in ['part','mode','cohort','occlusion','kind','supplement']:
        assert sum(q['prompts'] for k,q in g.items() if k.startswith(group+'='))==194
        assert sum(q['prompts'] for k,q in g.items() if k.startswith('new_'+group+'='))==72
    for k,v in a['stages'].items():
        u=v['inputs']-v['cached']-v['cache_writes']
        assert u>=0 and not v['uncertain'] and v['nano']==8000*u+400*v['cached']+10000*v['cache_writes']+40000*v['outputs']
    for tag in ('prior','new'):
        assert g[tag]['cost']==a['stages'][tag+'_location']['nano']+a['stages'][tag+'_marked']['nano']
        assert g[tag]['prompts']==a['stages'][tag+'_location']['calls']==a['stages'][tag+'_marked']['calls']//2
    assert g['new']['cost']==a['incremental'] and g['prior']['cost']==1838264000
    for code in 'TDO':
        rows=[row for row in a['cells'] if row[0]==code]
        assert sum(r[3] for r in rows)==g[code]['prompts']
        assert sum(r[1]*r[3] for r in rows)==g[code]['net']
        assert sum(r[2]*r[3] for r in rows)==g[code]['point_correct']-g[code]['point_false']
    exact=exact_grid(a['cells'])
    assert set(exact)==set(a['grid'])
    for code,sl in exact.items():
        for quota,item in sl.items():
            measured=a['grid'][code][quota]
            assert all(measured[key]==value for key,value in item.items())
            if code!='E':
                assert abs(item['mean']-measured['mc'])<=5*item['sd']/math.sqrt(SEEDS)+1e-10
    for k in CODES:
        rec=a['draws'][k];freq=rec['freq']
        assert sum(freq.values())==SEEDS
        assert sum(int(v)*w for v,w in freq.items())/SEEDS==rec['errors']['mean']==a['grid'][k]['75']['mc']
        assert a['budget'][k]['cost']['maximum']<=a['ceiling']==1127240000
    for k,v in a['paired'].items():
        assert v['better']+v['tied']+v['worse']==SEEDS
    h=a['primary']
    ref=photo_test(a['photo_rows'])
    assert all(h[k]==v for k,v in ref.items())
    assert math.isclose(h['estimate'],(a['grid']['H']['75']['mean']-169)*100/2790,abs_tol=1e-12)
    assert h['priority']==(h['hi']<-.20 and not a['draws']['H']['p_lost'])
    assert math.isclose(h['best_risk_limit'],100*(1-.025**(1/465)))
    assert sum(len(v) for v in exact.values())==qa['exact_runs']
    for row in csv.DictReader((z/'exact.csv').open()):
        code=row['code'];k=int(row['quota'])
        assert abs(1e9*float(row['extra_usd'])-expected_fee(g,code,k))<.00001
        assert float(row['any_new_false'])==risk_prob(g,code,k)
        assert float(row['mean'])==exact[code][str(k)]['mean']
    test()
    print('Verified',len(matches),'checksums, all analytic distributions, aggregate simulation checks, fees and 20000 paired photo draws.')
if __name__=='__main__':main()

