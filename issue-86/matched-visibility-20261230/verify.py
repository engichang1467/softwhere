"""Public, offline replay and independent checks of the synthetic evaluator."""
from pathlib import Path
from collections import Counter
import csv,json,math,hashlib,itertools
import visibility as v
ROOT=Path(__file__).resolve().parent
def tab(name):
    with (ROOT/name).open(newline='') as f:return list(csv.DictReader(f))
def checksums():
    files=set()
    for rec in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        h,f=rec.split('  ',1)
        assert Path(f).name==f and f not in files and not (ROOT/f).is_symlink()
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
        files.add(f)
    assert len(files)==26 and len([k for k in files if k.endswith('.png')])==10
def enumerate_exact(rows):
    """Independent control, enumerate each axis, then combine its frequency counts."""
    f=[]
    for axis in [0,1]:
        u=[(2*seq-1)*(x['v_reversed']-x['h_reversed']) for a,seq,x in rows if a==axis]
        total=sum(u)
        f.append(Counter(2*sum(z)-total for z in itertools.combinations(u,len(u)//2)))
    observed=abs(sum(x['v_reversed']-x['h_reversed'] for a,s,x in rows))
    return sum(l*r for i,l in f[0].items() for j,r in f[1].items() if abs(i+j)>=observed)
def same(x,y):
    if isinstance(x,(bool,v.np.bool_)):assert str(bool(x))==str(y)
    else:assert math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=1e-12),(x,y)
def symmetry():
    orig=v.sample16();q0,p0,k0,d0=v.schedule(orig)
    for i,r in enumerate(orig):
        flip={'names':r['names'][::-1],'boxes':r['boxes'][::-1]}
        other=list(orig);other[i]=dict(r,**flip)
        assert v.schedule(other)==(q0,p0,k0,d0)
    bad=[dict(orig[0],id=orig[1]['id'])]+orig[1:]
    v.mustfail(lambda:v.schedule(bad))
    # Hold the wrong role constant and verify that changing the relation alone changes truth.
    for uid,r in q0.items():
        ref=k0[uid]
        if ref['kind']!='true':continue
        text=r['text'];row=d0[ref['photo']]['ordered']
        for pair in v.RELATIONS:
            for j,term in enumerate(pair):
                if ' '+term+' the ' in text:
                    wrong=text.replace(' '+term+' the ',' '+pair[1-j]+' the ')
                    assert v.truth(row['names'],row['boxes'],row['w'],row['h'],wrong)[2]==-1
                    assert any(t['text']==wrong and k0[i]['photo']==ref['photo'] for i,t in q0.items())
def run():
    assert __debug__
    a=json.loads((ROOT/'results.json').read_bytes());co=a['cohort']
    assert a['usd']==0 and not a['live'] and not a['training']
    assert co['n']==32 and co['slots']==768 and co['phrases']==192 and co['classes']==32
    assert co['min_distance']>=33 and sum(co['class_frequencies'])==64
    assert co['candidates']['staged']==[120,120] and sum(co['ratings'].values())==240
    assert co['ratings']['AA']-sum(co['quality'].values())==co['n']+co['extra']
    assert sum(r['items'] for r in co['screens'].values())==480
    assert len(co['screens'])==5 and all(v0['items']==v0['approvals']+v0['declines'] for v0 in co['screens'].values())
    assert all(set(co['directions'][t].values())=={16} for t in ['true','reversed'])
    for g in co['axes']:
        assert g['photos']==16 and g['visible_first']==g['x_before_y']==g['x_first_slot']==8
        assert g['gap_min']>=.05 and g['overlap_min']>=.25 and g['smaller_min']>=.005
    for x,g in zip(tab('geometry.csv'),co['axes']):
        for k,t in g.items():same(t,x[k])
    cells=tab('design.csv')
    assert len(cells)==len(set((r['axis'],r['shown_first'],r['kind']) for r in cells))==12
    for r in cells:
        assert int(r['hidden'])==int(r['shown'])==32 and int(r['first_subject'])==int(r['prompts'])==16
    from periods import secondary
    pr=tab('periods.csv');sec=secondary(a)
    assert len(pr)==len(sec)==32
    for row,item in zip(pr,sec):
        for k,v0 in item.items():
            if k in ['cohort','fixture']:assert row[k]==v0
            else:same(row[k],v0)
    symmetry()
    example=v.run(v.sample16())
    effects={(r['cohort'],r['fixture']):r for r in tab('synthetic-effects.csv')}
    outcomes={(r['cohort'],r['fixture'],int(r['visible'])):r for r in tab('synthetic-outcomes.csv')}
    counts=tab('synthetic-counts.csv')
    assert len(effects)==32 and len(outcomes)==64
    for cohort in ('fabricated','panel'):
        t=a[cohort];n=t['photos'];wire=t['wire']
        assert n==(16 if cohort=='fabricated' else 32)
        assert len(t['results'])==16 and len(t['rejected'])==28 and len(wire['rejected_wire'])==12
        assert t['slots']==wire['base_slots']==24*n and wire['payloads']==120*n and wire['only_context_changed']==60*n
        assert wire['all_hidden_identical']==wire['all_visible_distinct']==12*n and wire['model_dispatches']==wire['api_cost']==0
        faults={r['test'] for r in tab('negative-tests.csv') if r['cohort']==cohort and int(r['rejected'])}
        assert faults==set(t['rejected']+wire['rejected_wire']) and len(faults)==40
        for code,reference in t['results'].items():
            records=[(a1,b1,c) for a1,b1,c,size in t['groups'][code] for _ in range(size)]
            assert len(records)==n
            vals=v.analyze(records)
            v.check_rates(code,vals,records)
            assert enumerate_exact(records)==vals['extreme'] and vals['permutations']==math.comb(n//2,n//4)**2
            for col,x in vals.items():
                same(x,reference[col]);same(x,effects[cohort,code][col])
                if cohort=='fabricated':same(x,example['results'][code][col])
            for i,prefix in enumerate(['h','v']):
                printed=outcomes[cohort,code,i]
                for col,col0 in dict(reversed_any='reversed',true_subject='true',object_subject='object',both='both',neither='none',other_accepted='rival',total_errors='errors').items():
                    same(vals[prefix+'_'+col0],printed[col])
            group=[row for row in counts if row['cohort']==cohort and row['fixture']==code]
            assert sum(int(r['multiplicity']) for r in group)==n
            for k in records[0][2]:
                assert sum(int(r[k])*int(r['multiplicity']) for r in group)==vals[k]
    print('Verified cohort balance, 32 synthetic readouts, paired resampling, independent assignment enumeration and 80 negative tests.')
if __name__=='__main__':
    checksums()
    run()

