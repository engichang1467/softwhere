"""Run offline with Python 3.11+ and NumPy. Supply a complete copy of this GitHub directory."""
from pathlib import Path
import math, sys, csv, json, hashlib
import policies as p
ROOT=Path(__file__).resolve().parent
def check(a,b):
    if a is None:assert b is None or b==''
    elif b is None:assert a is None or a==''
    elif isinstance(a,str) and isinstance(b,str):assert a==b
    else:assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-11),(a,b)
def rows(k):
    with (ROOT/k).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))
def run():
    assert __debug__
    p.checkrules()
    files=set()
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        h,k=line.split('  ',1)
        assert Path(k).name==k and k not in files and not (ROOT/k).is_symlink()
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==h,k
        files.add(k)
    assert len(files)==19 and len([k for k in files if k.endswith('.png')])==10
    pub=json.loads((ROOT/'aggregate.json').read_bytes())
    m=pub['policies'];g=pub['guardrails']
    assert g['attempts']==26104==sum(g['status'].values()) and g['ties']==93
    assert g['new_calls']==g['new_cost']==g['changed_defaults']==g['training']==g['release']==0
    assert g['old_reported_nanodollars']<=g['old_conservative_nanodollars']==9823067900
    records=rows('policy-metrics.csv')
    tab={(r.pop('base'),r.pop('policy')):r for r in records}
    assert len(tab)==len(records)==g['configs']==102 and set(m)==set(p.BASES)
    for base,n in zip(p.BASES,[631,595,304,303,486,453,480,452]):
        keep=m[base]['Keep']
        assert set(m[base])==set(p.variants(base)) and keep['errors']==n
        for rule,v in m[base].items():
            checked=p.infer(pub['histogram'][base][rule])
            assert checked['n']==2046
            for k,w in checked.items():check(w,v[k])
            for k,w in p.calc(keep['correct'],keep['false'],checked['F'],checked['L']).items():check(w,v[k])
            for k,w in v.items():check(w,tab[base,rule][k])
            assert v['alt_removed']+v['unsupported_removed']==v['F']
            assert v['errors']==n+v['L']-v['F']==v['miss']+v['false']
            assert v['approved']==v['correct']+v['false'] and v['correct']+v['miss']==4092
            assert v['repaired']+v['harmed']-v['both']<=2046
            assert v['false']>=v['remaining_false_photos']>=v['additional_false_photos']
            for k in ('F','L','good','bad'):
                t={'good':'correct','bad':'false'}.get(k,k)
                assert sum(v[a+'_'+k] for a in 'ABR')==(v if k in ('F','L') else keep)[t]
            check(p.exact_upper(v['B_L'],v['B_good']),v['B_loss_upper'])
            check(p.exact_upper(v['additional_false_photos'],2046),v['additional_upper'])
            if rule=='J':
                for k in ('F','L'):assert v[k]==m[base]['R3'][k]+m[base]['B3'][k]
    group=rows('error-groups.csv');seen={}
    for row in group:
        base,rule,field=[row[n] for n in ['origin','rule','field']]
        val=[int(row[k]) for k in ['right','wrong','F','L','unsupported','wrong_alt']]
        assert val[1]==val[4]+val[5] and val[0]>=val[3] and val[1]>=val[2]
        seen.setdefault((base,rule,field),[]).append(val)
    for (base,rule,field),v in seen.items():
        assert list(map(sum,zip(*v)))==seen[base,rule,'all'][0]
        r,w,f,l,u,a=seen[base,rule,'all'][0]
        src='R' if base in ('M','P') else base
        z=m[base][rule]
        assert (r,w,f,l)==(z[src+'_good'],z[src+'_bad'],z['F'],z['L'])
    c=pub['complete']
    assert c['n']==2044
    for k,v in p.infer(pub['complete_hist']).items():check(v,c[k])
    for a,b in zip(rows('deletions.csv'),pub['sensitivity']):
        for k,v in b.items():check(a[k],v)
    a=m['M']['J']
    assert pub['tests']==dict(fewer=a['high']<0,none_lost=a['L']==0,photo_safety=a['upper']<.5)
    assert pub['signal']==all(pub['tests'].values())
    assert (a['F'],a['L'],a['errors'])==(4,65,365)
    assert m['B']['B0']['errors']==m['A']['Keep']['errors']
    print('Verified file hashes, 102 rows, aggregate arithmetic, gross errors and paired estimates. Signal:',pub['signal'])
if __name__=='__main__':run()

