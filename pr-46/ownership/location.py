"""Describe the aggregate spatial control without exposing individual images or layouts."""
import hashlib
import json
from pathlib import Path
import numpy as np


def count(sites):
    return np.bincount(sites.astype(np.int64).ravel(),minlength=37**2).reshape(37,37)


def summary(tags):
    evidence={}
    for seed in ("42","43"):
        for role in ("score","single"):
            key=role+seed
            root=Path("personal")/("pr46-k72-"+tags[key])/("ownership-"+seed)
            complete=hashlib.sha256((root/"complete.json").read_bytes()).hexdigest()
            assert (root.parent/"confirmed.sha256").read_text().split()[0]==complete
            sites=[]
            for rank in range(4):
                file=root/f"shared-rank{rank}.npz"
                assert hashlib.sha256(file.read_bytes()).hexdigest()==file.with_suffix(".sha256").read_text().strip()
                with np.load(file,allow_pickle=False) as z:
                    assert int(z["rank"])==rank
                    assert z["methods"].tolist()==[s+"_"+a+"_"+o for s in ("soft","matched")
                                    for a in ("native","gap8") for o in ("own","donor")]
                    sites.append(z["sites"])
            sites=np.concatenate(sites)
            assert sites.shape==(2019,8,72) and sites.min()>=0 and sites.max()<1369
            out={}
            for j,name in [(0,"soft"),(4,"matched")]:
                changed=[16,17,34,35,52,53,70,71] if name=="soft" else list(range(64,72))
                kept=np.delete(np.arange(72),changed)
                for q in (j,j+1):
                    assert np.array_equal(sites[:,q,kept],sites[:,q+2,kept])
                    assert np.all(sites[:,q,changed]!=sites[:,q+2,changed])
                for label,arm,slots in [("kept",j,kept),("removed",j,changed),("added",j+2,changed)]:
                    a=count(sites[:,arm,slots])
                    b=count(sites[:,arm+1,slots])
                    assert np.array_equal(a,b) and a.sum()==2019*len(slots)
                    border=int(a.sum()-a[1:-1,1:-1].sum())
                    out[name+"_"+label]=dict(counts=a.tolist(),total=int(a.sum()),border_pct=100*border/int(a.sum()))
            evidence[key]=out
    return evidence


if __name__=="__main__":
    import sys
    tags=json.loads(Path(sys.argv[1]).read_bytes())
    data=summary(tags)
    with Path(sys.argv[2]).open("x") as out:
        json.dump(data,out,sort_keys=True,separators=(",",":"))
        out.write("\n")
    for k,items in data.items():
        print(k,{m:round(v["border_pct"],2) for m,v in items.items()})
