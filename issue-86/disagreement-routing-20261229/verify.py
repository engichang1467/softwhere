"""Offline verification of aggregate disagreement-routing evidence. Python 3.11+ and NumPy."""
from collections import Counter
from pathlib import Path
from math import comb,isclose
import csv,hashlib,json,sys
import numpy as np
if not __debug__:raise RuntimeError("enable assertions")
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from policy import side,rescue,hist,orders,interval,route_weights,photo_weights,change
from crosscheck import audit_hist,audit_resampling,verify_plan,independent_decisions

def sha(f):return hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
def rows(f):
    with (ROOT/f).open(newline="",encoding="utf-8") as stream:return list(csv.DictReader(stream))
def check(z):
    assert sha('routing.json')=='a3c552b3daa5dc10a557ef2533eef7d2ab9ba5905d894099e66973b1622dcf49'
    assert sha('posthoc.json')=='7e7ee793b6e4e778d9ccb323639e52c7a30583aa8c96695ce0e640bf9c4548cf'
    for f,expected in z['study_design'].items():assert sha(f)==expected
    assert z['schedule_digest']=='9250b62f30a2a7d307a2ba637539e6a72b836261c6d1246ce5361524416693f0'
    assert z['analysis_manifest_sha256']=='3a6b2eac7e10862a41a972b929e7c6f51bfcbba89d04e537d80679cad425ebd5'
    assert z["accounting"]['new_api_calls']==z["accounting"]["training_steps"]==z['accounting']['incremental_api_usd']==0
    assert z["accounting"]["prior_receipts"]==2304 and z["accounting"]["quota"]==32
    ctr=z['controls']['luna']['inside'];n=ctr["errors"]
    assert n==8 and z['controls']['astra']['inside']['errors']==6
    for model,rules in z["controls"].items():
        for t in rules.values():assert t["errors"]==96-t["supported"]+t["probes"]
    flags=z["diagnostics"]
    assert flags["flagged"]+flags['not_flagged']==128
    assert flags['flagged']==flags['with_sibling']+flags['without_sibling']
    for name,arm in z['arms'].items():
        for key,p in arm["policies"].items():
            s=p["result"];v=p["changes"]
            assert s["dual"]==0 and s["missed"]==96-s["supported"]
            assert s["errors"]==s["missed"]+s["probes"]==n-v["repairs"]+v["harms"]
            assert s["probes"]==sum(s[k] for k in ("ambiguous","distractor","absent"))
            assert s["supported"]==ctr["supported"]+v["supported_gains"]-v["new_supported_losses"]
            assert s["probes"]==ctr["probes"]-v["removed_probes"]+v["new_probes"]
            assert v["restored"]<=min(v["supported_gains"],4)
            assert v["safety"]==(v["restored"]==4 and v["new_supported_losses"]==0 and v["new_probes"]==0)
            assert v['repairs']==v['supported_gains']+v['removed_probes']
            assert v['harms']==v['new_supported_losses']+v['new_probes']
            assert sum(v[f] for f in ('stable_correct','stable_errors','repairs','harms'))==256
            assert sum(q['expressions'] for q in p['parts'].values())==p['quota']==32
            assert p['calls']==3*p['quota']==96
            assert p['astra_nano']==sum(q['astra_nano'] for q in p['parts'].values())
            assert p['modeled_total_nano']==p['astra_nano']+z['accounting']['luna_baseline_nano']
            for f in ("repairs","harms","new_supported_losses","new_probes","net","restored"):
                assert sum(q[f] for q in p['parts'].values())==v[f]
            if name=='guard':assert v['new_supported_losses']==v['removed_probes']==0
        actual=arm['policies']['conflict']['result']['errors']
        for mode,q in arm['distributions'].items():
            delta=[int(a) for a,b in q['shifts'].items() for _ in range(b)]
            h=hist(delta,q['initial'],q['quota'])
            assert h==audit_hist(delta,q['initial'],q['quota'])=={int(a):int(b) for a,b in q['frequencies'].items()}
            total=comb(len(delta),q['quota']);assert total==int(q['total'])==sum(h.values())
            assert isclose(q['expected'],sum(a*b for a,b in h.items())/total)
            assert q['same']==h.get(actual,0)/total
            assert q['fewer']==sum(k for i,k in h.items() if i<actual)/total
            assert q['more']==sum(k for i,k in h.items() if i>actual)/total
        assert arm["uniform"]["errors"]==arm["distributions"]["uniform"]["expected"]
        print(name, "conflict / uniform / uncertainty",actual,arm["uniform"]["errors"],arm["policies"]["uncertainty"]["result"]["errors"])
    primary=[]
    for v in z["intervals"]:
        arm=z['arms'][v['method']]
        vals={s:q['result']['errors'] for s,q in arm['policies'].items()}
        vals.update(luna=n,uniform=arm["uniform"]["errors"])
        diff=vals[v['router']]-vals[v['comparator']]
        assert diff==v['delta_errors'] and diff*100/256==v['delta_pp']
        q=np.array([int(k)*100/1024 for k,num in v['draw_hist_quarter_errors'].items() for _ in range(num)])
        seen=interval(q)
        assert all(seen[k]==v[k] for k in seen)
        if v["primary"]:
            assert v["method"]=="replace" and v["router"]=="conflict"
            primary.append(v)
            print("Primary",v["comparator"],v["delta_pp"],v["ci975"])
    assert len(primary)==2 and {p['comparator'] for p in primary}=={'uniform','uncertainty'}
    passing=all(p['ci975'][1]<0 for p in primary)
    safe=z['arms']['replace']['policies']['conflict']['changes']['safety']
    decision=z["decision"]
    assert passing==decision["both_adjusted_upper_negative"] and safe==decision["all_three_safeguards"]
    assert (safe and passing)==decision["qualifies_for_further_validation"]
    assert not decision['released'] and not decision['change_defaults']
    post=json.loads((ROOT/'posthoc.json').read_text())
    assert post['registered'] is False and sum(v['prompts'] for v in post['parts'].values())==128
    assert sum(v['recheck_nano'] for v in post['parts'].values())==z['accounting']['astra_all_nano']
    for name,arm in z['arms'].items():
        for key in ['repairs','harms']:
            assert sum(v[name][key] for k,v in post['parts'].items() if k!='unflagged_out')==arm['policies']['conflict']['changes'][key]
    assert len(rows("contrasts.csv"))==16 and len(rows("policies.csv"))==8 and len(rows("components.csv"))==16
    assert len(rows('controls.csv'))==6
    for it in rows('policies.csv'):
        p=z['arms'][it['method']]['policies'][it['list']]
        assert int(it['errors'])==p['result']['errors']
    for it in rows('assignment-frequencies.csv'):
        assert z['arms'][it['method']]['distributions'][it['draw']]['frequencies'][it['errors']]==it['schedules']
    print("All numeric and decision checks passed.")

def small_example():
    # No study records. Independent comparison of the two decision implementations.
    boxes=((0,0,5,5),(5,0,10,5))
    for p in (None,(0,0),(5,0),(6,6)):
        l,f=side((True,False),p,boxes)
        a,_=side((True,True),(2,1),boxes)
        other=independent_decisions((True,False),p,boxes,(True,True),(2,1))
        assert other==dict(trigger=any(f),luna=l,astra=a,guard=rescue(l,f,a))
    r=list(range(128));u=r[::-1]
    for n in (0,13,32,65,128):
        f=[i<n for i in r];table=orders(f,r,u)
        assert verify_plan(f,r,u,{k:v[:32] for k,v in table.items()})

if __name__=='__main__':
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        h,k=line.split('  ');assert Path(k).name==k and sha(k)==h,k
    small_example()
    check(json.loads((ROOT/'routing.json').read_bytes()))
