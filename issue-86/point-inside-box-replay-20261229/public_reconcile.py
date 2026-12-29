"""Check all aggregate evidence using only Python 3.11+ and NumPy. No model or network needed."""
import csv,hashlib,json,math
from pathlib import Path
from collections import Counter
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay_rules import decide,weights,paired,exact_errors
if not __debug__:raise RuntimeError("Assertions must be enabled")
root=Path(__file__).resolve().parent
def read(name):
    return json.loads((root/name).read_bytes())
def sha(name):
    return hashlib.sha256((root/name).read_bytes()).hexdigest()
def csvrows(name):
    with (root/name).open(newline='',encoding='utf-8') as h:return list(csv.DictReader(h))
def exact_empirical(photo_table,model):
    # Each coefficient counts ordered stratified resamples with a given total change.
    h=Counter({0:1})
    for label,size in zip(('ordinary','ambiguous','absent'),[32,16,16]):
        freq=Counter()
        for row in photo_table:
            if row['stratum']==label:freq[row[model]]+=row['photos']
        assert sum(freq.values())==size
        for _ in range(size):
            v=Counter()
            for old,n in h.items():
                for change,w in freq.items():v[old+change]+=n*w
            h=v
    total=sum(h.values())
    assert total==32**32*16**32
    def quant(p):
        k=0
        for x,c in sorted(h.items()):
            k+=c
            if k*80>=p*total:return x*100/256
    return [quant(1),quant(79)]
def reconcile():
    assert sha('geometry.json')=='8c3c8b4a6f7b4eaaa38c0cfe4a25e0a6be5d5eb3af4a446c800b5245522ac04a'
    a=read('geometry.json')
    assert not a["training"] and not a["release"] and a["provider_calls_new"]==a["study_cost_new"]==0
    assert a["prior_tasks"]==2304 and a["unresolved_describe"]==1 and a['unresolved_verify']==0
    assert a["photos"]==64 and a["prompts"]==128 and a["offers_per_model"]==256
    for i in range(5):
        assert decide(True,True,i,0,[0,0,3,1],5,1)==(True,True,i<3)
    assert decide(True,False,None,None,[0,0,3,1],5,1)==(True,False,False)
    assert decide(False,True,2,0,[0,0,3,1],5,1)==(False,False,False)
    for view in ("none0","none1"):
        x=a[view];allm=x["counts"]
        for model,v in allm.items():
            for rule,t in v.items():
                assert t['probes']==t['distractor']+t['ambiguous']+t['absent']
                assert t['supported']+t['lost']==96 and t['errors']==t['lost']+t['probes']
                assert t['approved']==t['supported']+t['probes']==t['single']+2*t['dual']
                assert t['single']+t['dual']+t['withheld_both']==128
                if rule=='inside':assert t['dual']==0
            for name,u in x['transitions'][model].items():
                old,new=name.split('_to_')
                assert u['net']==v[new]['errors']-v[old]['errors']==u['harm']-u['repair']
                assert u['harm']==v[old]['supported']-v[new]['supported']>=0
                assert u['repair']==v[old]['probes']-v[new]['probes']>=0
                for label,n in zip(('supported','distractor','ambiguous','absent'),(96,96,32,32)):
                    slots=u['classes'][label]
                    assert sum(slots.values())==n
                    assert slots['harm']+slots['repair']==v[old][label]-v[new][label]
                assert u['repair']+u['harm']+u['stable_correct']+u['stable_error']==256
        for name,q in x['uniform'].items():
            d=[int(v) for v,n in q['shifts'].items() for _ in range(n)]
            counts=exact_errors(d,allm['luna'][name]['errors'])
            assert counts=={int(k):int(v) for k,v in q['frequencies'].items()}
            assert math.comb(128,32)==int(q['schedules'])==sum(counts.values())
            mean=sum(k*c for k,c in counts.items())/sum(counts.values())
            assert mean==q['expected']['errors']==(3*allm['luna'][name]['errors']+allm['astra'][name]['errors'])/4
    w=weights()
    rows=a['photo_histogram']
    primary=[r for r in a['intervals'] if r['primary']]
    assert len(primary)==2
    for p in primary:
        model=p['model']
        v=[r[model] for r in rows for _ in range(r['photos'])]
        z=paired(v,256,w)
        assert all(p[k]==z[k] for k in z)
        assert p['change']==sum(v)==a['none0']['transitions'][model]['unique_to_inside']['net']
        loo=[100*(sum(v)-i)/252 for i in v]
        assert p['leave_one_out']==[min(loo),max(loo)]
        print(model,"G-U pp",p['estimate'],"adjusted",p['ci975'],"exact empirical percentiles",exact_empirical(rows,model))
    assert len(csvrows("verification.csv"))==24 and len(csvrows("intervals.csv"))==36
    for it in csvrows('verification.csv'):
        t=a[it['view']]['counts'][it['model_or_route']][it['rule']]
        for k in ('supported','lost','probes','distractor','ambiguous','absent','errors','dual','error_prompts','error_photos'):
            assert t[k]==int(it[k])
    assert len(csvrows('changes.csv'))==24 and len(csvrows('offer-classes.csv'))==96
    for it in csvrows('random-schedules.csv'):
        assert a[it["view"]]['uniform'][it["rule"]]['frequencies'][it["errors"]]==it["schedules"]
    post=read("diagnostics.json")
    assert post['registered'] is False
    for rule,z in post["hidden_prior_errors_by_offer"].items():
        assert sum(z.values())==256
        for model in ('luna','astra'):
            assert z["both_wrong"]+z["only_"+model+"_wrong"]==a["none0"]["counts"][model][rule]["errors"]
    print('Aggregate checks passed. Private records are needed to rebuild individual decisions.')
if __name__=='__main__':
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        expected,file=line.split('  ')
        assert file==Path(file).name and sha(file)==expected,file
    reconcile()
