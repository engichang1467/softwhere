"""Verify the anonymous evidence bundle with Python 3.11+ and NumPy. No API access."""
import csv,json,math,hashlib
from pathlib import Path
import diagnostic as d
P=Path(__file__).resolve().parent
def hashes():
    files=set()
    for row in (P/'SHA256SUMS.txt').read_text().splitlines():
        h,k=row.split('  ',1);assert k not in files and Path(k).name==k and not (P/k).is_symlink()
        assert hashlib.sha256((P/k).read_bytes()).hexdigest()==h,k
        files.add(k)
    assert len(files)==28 and sum(k.endswith('.png') for k in files)==10
def tab(k):
    with (P/(k+'.csv')).open(newline='') as x:return list(csv.DictReader(x))
def by(t,col='group'):return {r[col]:r for r in tab(t)}
def same(a,b):
    if a is None:assert b is None or b==''
    elif isinstance(a,bool):assert str(a)==str(b)
    else:assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def n(row,*args):return sum(int(row[key]) for key in args)
def verify():
    assert __debug__
    d.tests()
    Q=json.loads((P/'aggregate.json').read_bytes())
    C=Q['counts']
    assert C['cost']==C['net_calls']==C['training']==C['overlap']==C['shared_photos']==C['change']==0
    assert C['distinct_photos']==44 and C['marked_receipts']==12274 and C['attempts']==26104
    f=by('flow');assert n(f['All prompts'],'strict')==3801 and n(f['All prompts'],'n')==6138
    for k,r in f.items():
        assert n(r,'right','wrong')==n(r,'strict')<=n(r,'n')
        assert n(r,'pair_observed')==n(r,'tied','scorable')
        assert n(r,'both')<=n(r,'scorable')
    for tot,a,b in [('All strict','All65','Unique strict'),('All strict','Dual strict','Other strict'),('Dual strict','D31','Other dual'),
                    ('All65','D31','Other34'),('Unique strict','Other dual','Other single'),('C395','C30','C365 outside A'),
                    ('C30','C13','Other17'),('C30','C14','C16 unique'),('C14','C13','C1 other'),('Both accept','Dual strict','Both without strict')]:
        for field in set(f[tot])-{'group','photos'}:assert n(f[tot],field)==n(f[a],field)+n(f[b],field),(tot,field)
    assert n(f['Two resolved marks'],'n')==6046 and n(f['Both accept'],'n')==1539
    ge=by('geometry');dirs=tab('directions');marks=tab('role-verdicts')
    for k,r in ge.items():
        total=n(r,'n')
        assert total==n(f[k],'n')
        for name in ['first','loc']:
            assert sum(n(r,name+'_'+c) for c in ('subject','landmark','neither','no_unique','missing'))==total
        assert n(r,'delta_n')==n(r,'negative','zero','positive')==n(r,'loc_subject','loc_landmark','loc_neither')
        for axis in ('axis','direction'):
            ch=[v for v in dirs if v['group']==k and v['axis']==axis]
            assert sum(n(v,'n') for v in ch)==total
            for v in ch:assert n(v,'n')==n(v,'subject','landmark','neither','no_point')
            assert sum(n(v,'strict') for v in ch)==n(f[k],'strict')
        for obj in ('subj','land'):assert sum(n(v,'n') for v in marks if v['group']==k and v['role']==obj)==total
    assert n(ge['C13'],'loc_subject')==12 and n(ge['C13'],'loc_landmark')==1
    ctl=by('controls');counts=by('score-counts')
    for k,v in ctl.items():
        for key in ['size','center']:assert n(v,key+'_less',key+'_greater',key+'_equal')==n(v,'n')
        for side in ['selected','rival']:assert n(v,side+'_self')<=n(v,'n')
        assert n(v,'both_strict')<=min(n(v,'selected_strict'),n(v,'rival_strict'))
        assert n(counts[k],'paired','ties')==n(v,'n')
        for score in ('prob','margin','conf'):
            assert n(counts[k],score+'_higher',score+'_equal',score+'_lower')==n(counts[k],'paired')
    for r in tab('scores'):
        assert n(r,'n')==n(counts[r['group']],'paired')
        if n(r,'n')>=3:assert -1<=float(r['p25'])<=float(r['median'])<=float(r['p75'])<=1
    for j in tab('target-omissions'):
        assert n(j,'n')<=n(f[j['group']],'n')
    strata=tab('strata')
    for name,field in set((r['group'],r['field']) for r in strata):
        t=[v for v in strata if (v['group'],v['field'])==(name,field)]
        for k in ('n','wrong','right','strict','weak'):
            assert sum(n(v,k) for v in t)==n(f[name],k)
    ref=by('policies','policy')
    for hist,key in [('hist','policies'),('complete_hist','complete')]:
        z=d.resample(Q[hist])
        for name,row in z.items():
            for c,value in row.items():
                same(value,Q[key][name][c])
                if key=='policies':same(value,ref[name][c])
    for k,v in ref.items():
        for c in ['F','L']:assert n(v,c)==n(v,'inside_'+c,'outside_'+c)
        assert n(v,'keep_delta')==n(v,'L')-n(v,'F')==n(v,'all_delta')-45
        assert n(v,'withheld')==n(v,'L','F')
        assert n(v,'C13_removed','D31_removed')<=n(v,'withheld')
    assert n(ref['DUAL65'],'F','L')==31 and n(ref['DUAL'],'F','L')==578
    assert n(ref['DUAL'],'withheld')+n(ref['WEAK'],'withheld')-C['dual_weak']==n(ref['UNION'],'withheld')
    start={'A':631,'B':595,'M':304,'P':303,'HM':486,'OM':453,'HP':480,'OP':452}
    rows=tab('workflows')
    assert len(rows)==64==len({(v['policy'],v['base']) for v in rows})
    for row in rows:
        t=ref[row['policy']]
        assert n(row,'wrong','miss')==n(row,'errors')==start[row['base']]+n(t,'keep_delta')
        assert n(row,'miss','right')==4092
        if row['base']=='M':
            assert n(row,'wrong')+n(t,'F')==185 and n(row,'right')+n(t,'L')==3973
        if row['base']=='A':
            assert n(row,'wrong')+n(t,'F')==170 and n(row,'right')+n(t,'L')==3631
    for row in tab('robustness'):
        assert float(row['low'])<=float(row['high'])
        if row['unit']=='Incomplete':
            same(row['low'],Q['complete'][row['rule']]['keep_pp' if row['base']=='KEEP' else 'all_pp'])
    print('Verified flow, geometry, paired scores, strata, policy arithmetic, 64 workflows and two paired bootstraps.')
if __name__=='__main__':
    hashes()
    verify()

