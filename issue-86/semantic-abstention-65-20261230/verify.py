"""Offline reproducibility checks on the de-identified tables of the 65-case audit."""
import numpy as np
import sys,math,json,csv,hashlib
from pathlib import Path
import semantic as s
P=Path(__file__).resolve().parent
def check(a,b):
    if a is None:assert b is None or b==''
    elif isinstance(a,str):assert a==b
    else:assert math.isclose(a,float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def tab(k):
    with (P/k).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def checksum():
    files=set()
    for line in (P/'SHA256SUMS.txt').read_text().splitlines():
        h,name=line.split('  ',1)
        assert name==Path(name).name and name not in files and not (P/name).is_symlink()
        files.add(name)
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==h,name
    assert len(files)==22 and sum(x.endswith('.png') for x in files)==10
def totals(rows,field):return sum(int(x[field]) for x in rows)
def verify():
    assert __debug__
    s.tests()
    a=json.loads((P/'aggregate.json').read_bytes())
    assert a['codes']==list(s.CODES)
    assert a['integrity']['training']==a['integrity']['api_calls']==a['integrity']['incremental_usd']==0
    funnel=tab('funnel.csv');cross=tab('cross-tab.csv');group=tab('subgroups.csv')
    assert len(funnel)==5 and len(cross)==3*6*8
    assert len({(x['first'],x['rival'],x['reference']) for x in cross})==144
    assert [totals(funnel,f) for f in ('prompts','approved','right','wrong')]==[6138,3801,3631,170]
    for f in funnel:
        cols=['supported','ambiguous','absent','contradiction']
        assert sum(int(f[k]) for k in cols)==int(f['prompts'])
        assert sum(int(f[k+'_approved']) for k in cols)==int(f['approved'])
        if f['reason'] in s.TYPES:
            rows=[x for x in cross if x['first']==f['reason']]
            assert totals(rows,'n')==int(f['approved'])
            for k in ('right','wrong'):check(totals(rows,k),f[k])
    assert [totals(cross,k) for k in ['n','right','wrong']]==[65,10,55]
    for x in cross:
        n=int(x['n'])
        assert int(x['right'])+int(x['wrong'])==n
        assert int(x['wrong'])==(n if x['reference'] in ('ambiguous','absent','contradiction') else 0)
        # No raw probability margins are public. SCORE can veto more than JOINT.
        v=s.veto(x['first'],'accept',x['rival'])
        for k in s.CODES[:-1]:assert int(x[k])==(n if k in v else 0)
        assert int(x['JOINT'])<=int(x['SCORE'])<=n
    records=tab('policies.csv');table={z['policy']:z for z in records}
    assert len(records)==len(table)==9
    for code in s.CODES:
        x=a['profiles'][code];t=table[code]
        for key,val in s.compare(a['hist'][code]).items():check(val,x[key])
        for key,val in x.items():check(val,t[key])
        f,l=x['F'],x['L']
        assert f+l==totals(cross,code)==x['withheld']
        assert f==sum(int(c[code]) for c in cross if int(c['wrong']))
        assert f+x['bad_kept']==55 and l+x['good_kept']==10
        assert x['subset_errors']==l+55-f and x['kept']==65-l-f
        assert x['keep_delta']==l-f and x['all_delta']==l-f+45
        for axis in {c['axis'] for c in group}:
            rows=[g for g in group if g['policy']==code and g['axis']==axis]
            assert [totals(rows,z) for z in ['prompts','right','wrong','F','L']]==[65,10,55,f,l]
    bases={'A':631,'B':595,'M':304,'P':303,'HM':486,'OM':453,'HP':480,'OP':452}
    runs=tab('workflows.csv')
    assert len(runs)==len({(x['policy'],x['base']) for x in runs})==72
    for row in runs:
        z=a['profiles'][row['policy']]
        n=sum(int(row[v]) for v in ('miss','false'))
        assert n==int(row['errors'])==bases[row['base']]+z['keep_delta']
        assert int(row['miss'])+int(row['correct'])==4092
        if row['base']=='M':
            assert int(row['false'])==185-z['F'] and int(row['correct'])==3973-z['L']
    for key,val in s.compare(a['complete_hist']).items():check(val,a['complete'][key])
    for name,ls in a['sensitivity'].items():
        rows=[r for r in tab('omissions.csv') if r['comparator']==name]
        assert len(rows)==len(ls)==5
        for r,it in zip(rows,ls):
            for k,v in it.items():check(v,r[k])
        check(ls[-1]['low'],a['complete'][name+'_pp'])
    j=a['profiles']['JOINT']
    assert a['tests']==dict(vs_keep=j['keep_high']<0,vs_all=j['all_high']<0,preserve=j['L']==0,harm=j['upper']<.5)
    assert a['signal']==all(a['tests'].values())
    print('Checked 144 cells, nine policies, paired inference and 72 workflow rows. Signal:',a['signal'])
if __name__=='__main__':
    checksum()
    verify()

