"""Check the public AI summary. Uses Python's standard library and no network."""
import hashlib
import json
if not __debug__:
    raise RuntimeError("This audit requires enabled assertions")
from pathlib import Path

root=Path(__file__).resolve().parent
for line in (root/"SHA256SUMS.txt").read_text().splitlines():
    digest,path=line.split("  ")
    assert Path(path).name==path
    assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,path
x=json.loads((root/"ai-aggregate.json").read_text())
assert x['extra_provider_calls']==0 and x['original_receipts']==891
assert x['study_cost_nano']==1174333300
assert x['locks']['stage_order_verified'] and x['locks']['eligible']==x['locks']['valid']==1200
for key,stage in x['locks']['locks'].items():
    assert stage['n']==400 and stage['stage']==key and stage['origin']=='codex_agent'
assert x['locks']['clean_and_marked_bytes_checked']==800
assert x['locks']['human_judgments_used']==0 and x['scientific_release'] is False
j=x['ensemble']
assert sorted(j["agent_photo_counts"])==[66,67,67]
assert j["photos"]==100 and j["prompts"]==200
assert j['bootstrap']['seed']==42 and j['bootstrap']['draws']==20000
t=x['supplementary']
for k,n in [('all',200),('routed',97),('unrouted',103)]:
    group=t['agreement'][k]
    assert group['n']==n
    assert group['total_flagged']==group['any_disagreement']+group['all_three_stages_agree_but_error']
    assert group['shared_error_union']<=group['total_flagged']<=n
    for s in ['describe','locate','verify']:
        assert 0<=group['three_agree'][s]<=group['codex_agree'][s]<=n
assert t['agreement']['all']['codex_agree']==j['agent_agreement']['agree']
for k in ['any_disagreement','total_flagged','same_locate_error','same_verify_error','shared_error_union']:
    assert t['agreement']['all'][k]==t['agreement']['routed'][k]+t['agreement']['unrouted'][k]
for k,v in x['policy']['workflows'].items():
    w=t['decisions'][k]
    g=v['by_group']
    assert v['accepted']+v['withheld']==200
    assert sum(s["total"] for s in g.values())==200
    assert w['correct']==g['assigned_positive']['accepted']
    assert w['correct']+w['missed']==140
    assert w['false_accepted']==sum(g[i]['accepted'] for i in ['wrong_box','absent','ambiguous'])
    assert w['correct']+w['false_accepted']==v['accepted']
    assert w['false_accepted']+w['missed']==w['errors']
    print(k, "valid retained",w['correct'],"of 140 | invalid accepted",w['false_accepted'],"of 60")
for k,v in t["effects"].items():
    for field,r in v.items():
        assert abs(100*(r['b']-r['a'])/r['n']-r['delta_pp'])<1e-8
        assert r['valid_draws']==20000
for k,count in [('luna_verify',31),('targeted_verify',11)]:
    assert t['decisions'][k]['errors']==count
print("Public aggregate and file checks passed. Individual judgments remain private.")
