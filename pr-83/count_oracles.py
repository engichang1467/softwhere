"""Enumerate all success sets in the K72 four-option oracle. No photos are used."""
import hashlib
import itertools
import json
from pathlib import Path
from textaware.refcoco_menu import public_summary

def record(u, v):
    options = []
    for j in range(4):
        answers = [dict(correct=bool(bits & (1 << j)), valid=True) for bits in (u, v)]
        options.append(dict(option=j, recipients=answers))
    return dict(menu=dict(fallback=False), payloads=dict(H=options, R=options, R4=options))

cases = list(itertools.product(range(16),repeat=2))
counts = dict(neither=0, one=0, shared=0, disjoint=0)
matrix=[]
for left,right in cases:
    rows=[[int(bool(mask & (1 << j))) for j in range(4)] for mask in (left,right)]
    shared=max(a+b for a,b in zip(*rows))
    independent=sum(map(max, rows))
    cell=public_summary([record(left,right)])
    item=cell["payloads"]["H"]
    assert item["shared_hits"]==shared
    assert item["separate_hits"]==independent
    assert item["disjoint_photos"]==independent-shared
    assert item["winning_sets"][left][right]==1
    state=["neither","one","shared"][independent] if independent==shared else "disjoint"
    counts[state]+=1
    matrix.append(state)
combined=public_summary(record(a,b) for a,b in cases)
assert combined["photos"]==256
assert combined["payloads"]["H"]["winning_sets"]==[[1]*16 for _ in range(16)]
assert counts==dict(neither=1,one=30,shared=175,disjoint=50)
assert combined["payloads"]["H"]["disjoint_photos"]==counts["disjoint"]
result=dict(schema="k72-oracle-audit-v1", exhaustive_cases=len(cases), disagreements=0,
            options=4, requests=2, counts=counts, cells=matrix,
            meaning="All binary success masks, not images or estimated frequencies.",
            evaluator_sha256=hashlib.sha256(Path("textaware/refcoco_menu.py").read_bytes()).hexdigest())
print(json.dumps(result,sort_keys=True,indent=2))
