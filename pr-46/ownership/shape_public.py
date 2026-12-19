"""Measure B8 to B1 pixel deltas from PR 45 only after byte-exact endpoint checks."""
import json
import hashlib
from pathlib import Path
import numpy as np

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def exact(seed, groups):
    base=Path("personal")
    d=base/f"pr45-k72-d{seed}/hybrid-{seed}"
    source=read(d/"scoring.json")
    roots=[base/("pr46-k72-"+groups[role+seed])/("ownership-"+seed) for role in ("score","single")]
    for r in roots:
        assert (r.parent/"confirmed.sha256").read_text().split()[0]==sha(r/"complete.json")
        assert read(r/"run.json")["archive_receipts"]["d"+seed]==sha(d/"complete.json")
    assert source["metrics"]["audit/endpoints_exact"]==1
    idx=[0,2,5,7]
    methods=["soft_native","soft_gap8","matched_native","matched_gap8"]
    allrows=[]
    for rank in range(4):
        f=d/f"shape-{rank}.npz"
        assert sha(f)==source['sha256'][rank]
        with np.load(f,allow_pickle=False) as prev:
            for r,k in zip(roots,(8,1)):
                with np.load(r/f"masks-{rank}.npz",allow_pickle=False) as z:
                    assert np.array_equal(z["ids"],prev["ids"])
                    assert np.array_equal(z["stamps"][:,::2],prev[f"stamp{k}"][:,idx])
                with np.load(r/f"shared-rank{rank}.npz",allow_pickle=False) as z:
                    assert np.array_equal(z["ids"],prev["ids"])
                    assert np.array_equal(z["counts"][:,::2],prev["counts8" if k==8 else "counts"][:,idx])
                    assert np.array_equal(z["sites"][:,::2],prev[f"sites{k}"][:,idx])
            allrows.append(prev["changes"][:,idx])
    a=np.concatenate(allrows)
    assert a.shape==(2019,4,3)
    out={}
    for i,m in enumerate(methods):
        v,x,y=a[:,i].T
        assert v.sum()==488668796 and (y<=x).all() and (y<=v).all()
        p=100*y[v>0]/v[v>0]
        out[m]=dict(full_changes=int(x.sum()),valid_changes=int(y.sum()),valid=int(v.sum()),
                    full_mask_changes=int(np.count_nonzero(x)),valid_mask_changes=int(np.count_nonzero(y)),
                    valid_fraction_pct=float(100*y.sum()/v.sum()),full_fraction_pct=float(100*x.sum()/(2019*518**2)),
                    median_pct=float(np.median(p)),p95_pct=float(np.percentile(p,95)))
    return out

if __name__=="__main__":
    import sys
    p=Path('personal/owner46')
    groups=read(p/"groups.json")
    for seed in sys.argv[1:]:
        data=exact(seed,groups)
        print(seed,data["soft_gap8"])
        (p/f"changes{seed}.json").write_text(json.dumps(data,indent=2,sort_keys=True))
