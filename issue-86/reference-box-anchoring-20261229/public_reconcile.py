"""Reconcile aggregate data and the local downloaded evidence bundle offline."""
if not __debug__:raise RuntimeError('Do not disable assertion checks.')
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

p=Path(__file__).resolve().parent
for line in (p/"SHA256SUMS.txt").read_text().splitlines():
    h,name=line.split('  ')
    assert name==Path(name).name
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
s=json.loads((p/"aggregate.json").read_bytes())
assert s["training"] is False and s["winner"] is None and s["run"]["released"] is False
a=s['metrics']['anchors']
r=s['metrics']['routing']
b=s['run']['billing']
e=s['supplements']['exact']
assert b['verified'] and b['receipt_count']==2304 and b['reserved_nano']==0
assert b['spent_nano']<=b['upper_nano']<=8000000000 and b['peak_nano']<=8000000000
assert b['spent_nano']==sum(t['cost_nano'] for t in s['timing']['charges'].values())
assert b['spent_nano']==s['supplements']['cost_crosscheck']['spent_nano']
assert s["sensitivity"]["unresolved"]["describe"]+s["sensitivity"]["unresolved"]["verify"]==b["tie_count"]
assert s["study"]["panel_sha256"]==s["supplements"]["provenance"]["panel_sha256"]
assert e["total_schedules"]==math.comb(128,32)
assert s['supplements']['order']['unique_tasks']==2304
def rows(name):
    with (p/name).open(newline="") as f:return list(csv.DictReader(f))
assert len(rows('point-cells.csv'))==36 and len(rows('switches.csv'))==864
assert sum(int(row['calls']) for row in rows('spending.csv'))==2304
assert sum(int(row['estimated_nanodollars']) for row in rows('spending.csv'))==b['spent_nano']
for x in rows("point-cells.csv"):
    n=int(x["prompts"])
    assert sum(int(x[z]) for z in ['assigned_clicks','other_clicks','outside','no_point'])==n
    assert int(x["unique"])+int(x["no_point"])==n
    c=a['cells'][x["model"]][x["kind"]][x["outline"]+x["prior_visible"]]
    assert int(x['other_clicks'])==c['foil_site']['numerator']
for role in ('luna','astra'):
    z=a["cells"][role]['positive']
    blocked=a['primary'] if role=='luna' else a['secondary']['astra']
    before=z['none0']['foil_site']['numerator']
    after=z['foil0']['foil_site']['numerator']
    assert before==blocked['before'] and after==blocked['after']
    assert after-before==blocked['n01']-blocked['n10']==blocked['numerator']
    assert math.isclose((after-before)/96,blocked['estimate'],abs_tol=1e-10)
    print(role,"distractor clicks",before,"to",after,"out of 96")
for rule in ('veto','raw'):
    arm=r['methods'][rule]
    ex=e[rule]
    quota=arm["grid"]["32"]
    freq=ex["frequencies"]
    size=sum(freq)
    assert size==math.comb(128,32)
    weighted=sum(i*n for i,n in enumerate(freq))
    assert 4*weighted==(3*ex["luna_errors"]+ex["astra_errors"])*size
    assert math.isclose(weighted/size,quota["expected_random"]["errors"])
    assert sum(int(x) for x in arm["schedules"]["distribution"].values())==20000
    total=quota['uncertainty']['errors']
    assert total==ex['uncertainty']['errors']
    assert math.isclose((total-weighted/size)*100/256,arm['paired']['error_rate']['delta_pp'],abs_tol=1e-10)
    for n in [16,32,64]:
        for m in ['uncertainty','fixed_random','expected_random']:
            x=arm["grid"][str(n)][m]
            assert x["errors"]==96-x["assigned_kept"]+x["probes_accepted"]
    print(rule, "uncertainty vs uniform", total, "vs", weighted/size, "of 256")
t=s["timing"]
c=t["charges"]
luna=sum(c[key]["cost_nano"] for key in ("luna_describe","luna_screen","luna_verify"))+t["point_cell_nano"]["luna"]["none0"]
assert t["screen_plus_clean_two_offers_nano"]["luna"]==luna==45498200
assert t["screen_plus_clean_two_offers_guard_upper_nano"]["luna"]-luna==b["upper_nano"]-b["spent_nano"]
p32=r["methods"]["veto"]["grid"]["32"]
assert t["modeled_deployment_nano"]==dict(ranked=luna+p32["uncertainty"]["recheck_nano"],fixed=luna+p32["fixed_random"]["recheck_nano"],expected=luna+p32["expected_recheck_nano"])
z=json.loads((p/"posthoc.json").read_bytes())
assert z["registered"] is False and z["winner"] is None
for model in ("luna","astra"):
    h=z[model]["all"]
    d=z[model]["accepted_distractor"]
    assert h["accepted"]==d["n"]==d["accepted"]
    assert h["both"]<=h["accepted"]
    for v in (h,d):assert v["n"]==sum(v[k] for k in ("foil","own","outside","abstained"))
    assert a["cells"][model]["positive"]["foil1"]["foil_site"]["numerator"]==h["foil"]
for rule in ("raw","veto"):
    split=list(z["decomposition"].values())
    assert sum(v["ranked_prompts"] for v in split)==32
    assert sum(v["prompts"] for v in split)==128
    assert sum(v["by_rule"][rule]["ranked"] for v in split)==e[rule]["uncertainty"]["errors"]
    assert sum(v["by_rule"][rule]["expected_uniform"] for v in split)==e[rule]["mean"]
print("File checks and aggregate arithmetic verified. Original prompts and receipts remain private.")
