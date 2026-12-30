"""Public verification of the aggregate 2x2 study with Python 3.11+ and NumPy."""
import sys,json,hashlib,math,csv
from pathlib import Path
from factorial import CODES,SEEDS,DRAWS,ALPHA,quota,upper,cdf,infer,safety,test
def main():
    assert __debug__
    root=Path(__file__).resolve().parent;names=set()
    for ln in (root/'SHA256SUMS.txt').read_text().splitlines():
        h,f=ln.split('  ',1)
        assert Path(f).name==f and f not in names and not (root/f).is_symlink()
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
        names.add(f)
    assert len(names)==40 and len([f for f in names if f.endswith('.png')])==14
    read=lambda f:json.loads((root/f).read_bytes())
    z=read('aggregate.json');q=z['flow'];a=z['price'];l=z['luna'];g=z['groups'];b=g['all']['arms'];sim=z['sim']
    assert 'fixture_only' not in z and not z['training'] and not z['defaults_changed'] and not z['private_release']
    n=q['n'];assert n==2046 and g['all']['n']==n*3==6138 and q['pass2']==2160 and q['staged']==9000
    assert sum(q['split'].values())==sum(q['cohort'].values())==sum(q['layout'].values())==sum(q['source_type'].values())==n
    assert q['minimum_distance']>=33 and q['historical_sources']==18718 and q['historical_measured_profiles']==3921
    assert sum(q['prompts'].values())==n*3
    assert read('verification.json')==dict(arms=6,matched=True,offers=12276,photos=n,seeds=SEEDS if sim else 0)
    assert z['census']==bool(sim)==(a['scheduled']==a['residual'] and a['uncovered']==0)
    assert sum(x[-1] for x in z['hist'])==n
    assert a['new_tasks']==l['new_tasks']+3*a['scheduled'] and l['new_tasks']==12*n-2*l['missing_screen']
    assert a['scheduled']+a['uncovered']==a['residual']==a['pool']-a['triggers']==a['outside']+a['conflict']
    assert a['core']<=660 and quota(a['residual'])==a['k'] and a['k']<=330
    assert a['scheduled']==min(a['residual'],990) and z['census']==(not a['overflow'])
    for tag in ['pool','triggers','residual','conflict','outside','k','core','scheduled','overflow','uncovered']:
        assert a[tag]==l[tag]
    for v in (a,l):
        assert sum(v['status'].values())==v['new_tasks']
        assert v['spend']+v['permanent']==v['exposure']<=v['peak']<=20_000_000_000 and v['held']==0
    total=unknown=base=0
    for k,v in z['stages'].items():
        u=v['inputs']-v['cached']-v['cache_writes'];assert u>=0 and not v['uncertain']
        rate=[8000,400,10000,40000] if k.startswith('a_') else [100,10,125,500]
        usd=sum(a1*a2 for a1,a2 in zip(rate,[u,v['cached'],v['cache_writes'],v['outputs'] if k!='verify' else 0]))
        assert usd==v['nano'] and v['good']+v.get('failed',0)==v['attempts']
        total+=usd;unknown+=v.get('uncertain_nano',0)
        if not k.startswith('a_'):base+=usd+v.get('uncertain_nano',0)
    assert total==a['spend'] and unknown==a['permanent'] and base==l['exposure']
    assert sum(v['attempts'] for v in z['stages'].values())==a['new_tasks']
    for code in ['A','B',*CODES]:
        r=b[code];assert r['errors']==r['miss']+r['false'] and r['miss']+r['correct']==n*2
        assert r['errors']==b['B']['errors']+r['added']+r['lost']-r['recovered']-r['removed']
        if code in CODES:
            assert r['lost']==r['removed']==r['loss_photo']==0
            assert r['calls']==a['k']*(1 if code[-1]=='P' else 3)
        for dim in ['part','cohort','occlusion','mode','type','kind','area','source_type','unknown','returning']:
            x=[row['arms'][code] for k,row in g.items() if k.startswith(dim+'=')]
            for k in ('errors','false','miss','correct','added','recovered','extra','calls'):assert sum(j[k] for j in x)==r[k]
    assert g['all']['O']['n']==a['outside'] and g['all']['D']['n']==a['conflict']
    exact=infer(z['hist'],z['census']);fixed=infer(z['hist'],False) if z['census'] else exact
    for table,data in [('primary',exact),('fixed',fixed)]:
        for term,v in data.items():
            for col,t in v.items():
                same=t==z[table][term][col]
                assert same or (type(t)==float and math.isclose(t,z[table][term][col],abs_tol=1e-10))
    assert z['safety']==safety({k:b[k]['new_photo'] for k in CODES})
    for code in CODES:
        assert z['potential'][code[1]]['photos']>=z['safety'][code]['photos']
        assert abs(100*b[code]['errors']/12276-fixed[code]['estimate'])<1e-10
    for v in z['potential'].values():
        assert upper(v['photos'],n)==v['upper'] and v['pass_limit']==(v['upper']<.5)
    if sim:
        for code in CODES:
            p=sim['summary'][code];freq=p['freq']
            assert p['seed42']==b[code]['errors'] and sum(freq.values())==SEEDS
            assert math.isclose(sum(int(e)*v for e,v in freq.items())/SEEDS,p['errors']['mean'])
            assert abs(p['errors']['expected']*100/12276-exact[code]['estimate'])<1e-9
            assert sim['matched'][code]['price']['max']<=sim['price_limit']
            assert sim['sweep'][code][str(a['k'])]==p['errors']
        for m in ['P','M']:
            full=str(a['residual']);assert sim['sweep']['H'+m][full]['expected']==sim['sweep']['O'+m][full]['expected']
    reg=z['decision']
    assert reg['delivery']==(not z['missing'] and not a['permanent'] and not a['held'] and a['k']>0 and z['census'])
    assert reg['harm']==all(v['pass_limit'] for v in z['safety'].values())
    assert reg['worst_case']==all(v['pass_limit'] for v in z['potential'].values())
    assert reg['routing']==exact['route']['priority'] and reg['point']==exact['point']['priority']
    assert reg['all']==all(v for k,v in reg.items() if k!='all')
    supp=read('robustness.json')
    assert supp['photos']+supp['incomplete_photos']==2046 and supp['incomplete_prompts']==z['missing']
    assert supp['photos']==sum(v[-1] for v in supp['histogram'])
    assert sum(row['n'] for row in supp['gaps'])==sum(z['losses'].values())
    assert supp['reported_invalid']<=supp['maximum_invalid']
    assert supp['reported_invalid']+a['spend']==supp['all_reported']<=a['exposure']
    assert supp['maximum_invalid']+supp['transport_allowance']==a['permanent']
    cg=infer(supp['histogram'],z['census'])
    for k,v in cg.items():
        for field in ('estimate','low','high','adjusted_upper'):assert abs(v[field]-supp['effects'][k][field])<1e-9
    for k,v in supp['point_bounds'].items():
        rad=supp['incomplete_prompts']*(8 if k=='interaction' else 4)*100/12276
        assert abs(v['low']-exact[k]['estimate']+rad)<1e-8 and abs(v['high']-exact[k]['estimate']-rad)<1e-8
    for k,v in supp['affected_harm'].items():assert v['photos']>=z['potential'][k]['photos'] and abs(upper(v['photos'],n)-v['limit'])<1e-8
    test()
    print('Checksums, sources, four arms, fixed allocation, primary effects, 20,000 bootstrap draws, endpoint costs and decision verified.',reg)
if __name__=='__main__':main()

