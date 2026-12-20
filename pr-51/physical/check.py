"""Independent public checks. Requires Python 3.11+ and NumPy. Run without -O."""
from pathlib import Path
import csv, hashlib, re
import numpy as np

if not __debug__:
    raise RuntimeError("Run this check without -O")
P = Path(__file__).resolve().parent
def records(name,expected):
    with (P/(name+".csv")).open(newline="") as f:
        data=list(csv.DictReader(f))
    assert len(data)==expected
    return data

def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)

def verify():
    manifest = (P/"SHA256SUMS").read_text().splitlines()
    names = set()
    for line in manifest:
        sha, name = line.split("  ")
        assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name) and name not in names
        assert not (P/name).is_symlink() and (P/name).is_file()
        assert hashlib.sha256((P/name).read_bytes()).hexdigest() == sha, name
        names.add(name)
    assert len(names)==48 and sum(n.endswith(".png") for n in names)==38
    assert {"README.md","effects.csv","quality.csv","paired.csv","check.py","softwhere-pr51.pdf","profiles.csv"} <= names
    print("Checksums",len(names))
    order = ["42A","42B","43B","43A"]
    m = ["soft_rank72","soft_full64","soft_skip64","soft_native72","matched64","matched72","grid64","grid72"]
    # Each row is a summary of 32 complete requests or an entire session.
    medians=np.zeros((4,32,8))
    with (P/"block-medians.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            s=order.index(r["session"])
            k=m.index(r["method"])
            v=int(r["slot"])
            assert 0<=v<32 and int(r["rank"])==v%4 and int(r["count"])==32
            assert not medians[s,v,k]
            medians[s,v,k]=float(r["median_ns"])
    assert np.isfinite(medians).all() and medians.min()>0
    assert medians.size*32==32768
    pooled=np.zeros((4,8,3))
    with (P/"latency.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            s=order.index(r["session"])
            k=m.index(r["method"])
            assert int(r["count"])==1024 and not pooled[s,k,0]
            pooled[s,k]=[float(r[f"p{p}_ms"]) for p in (50,90,95)]
    assert np.isfinite(pooled).all() and pooled.min()>0
    assert (np.diff(pooled,axis=2)>=0).all()
    with (P/"recall.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==64
    full={(int(x["seed"]),x["endpoint"],x["method"]):x for x in rows}
    assert len(full)==64
    draws=np.random.default_rng(42).integers(32,size=(20000,32))
    passed={k:True for k in m[1:3]}
    contrasts=records("paired",96)
    matched=set()
    for s,label in enumerate(order):
        med=medians[s]
        for c in (row for row in contrasts if row["session"]==label):
            left,right=c["candidate"],c["reference"]
            assert left!=right and (label,left,right) not in matched
            matched.add((label,left,right))
            a,b=m.index(left),m.index(right)
            r=med[:,a]/med[:,b]
            d=(med[:,a]-med[:,b])/1e6
            ratio=pooled[s,a,0]/pooled[s,b,0]
            close([np.median(r),ratio,np.median(d)],
                  [float(c[k]) for k in ("median_block_ratio","pooled_p50_ratio","median_delta_ms")])
            close(np.quantile(np.median(r[draws],axis=1),[.025,.975]),
                  [float(c[k]) for k in ("ratio_lo95","ratio_hi95")])
            close(np.quantile(np.median(d[draws],axis=1),[.025,.975]),
                  [float(c[k]) for k in ("delta_lo95_ms","delta_hi95_ms")])
            wins=int((r<1).sum())
            ok=bool(ratio<=.95 and wins>=25)
            assert int(c["wins"])==wins and int(c["screen"])==int(ok)
            if left in passed and b>=4:
                passed[left]&=ok
        for arm in passed:
            assert all((label,arm,ref) in matched for ref in m[4:])
        print(label,"paired policies and blocks checked")
    assert len(matched)==96
    summary={(int(x["seed"]),x["method"]):x for x in records("quality",16)}
    assert len(summary)==16
    scores={}
    for (s,endpoint,method),r in full.items():
        images,components=(810,8489) if endpoint.startswith("crowded") else (1356,10615)
        hits=int(r["hits"])
        assert 0<=hits<=components and images==int(r["images"]) and components==int(r["components"])
        rate=hits*100.0/components
        close(rate,float(r["recall_pct"]))
        scores[s,endpoint,method]=rate
        if endpoint=="crowded":
            qa=summary[s,method]
            assert int(qa["images"])==2019 and int(qa["crowded_images"])==810
            assert hits==int(qa["crowded_hits"]) and int(qa["crowded_components"])==8489
            close(rate,float(qa["crowded_pct"]))
            scores[s,"miou",method]=float(qa["miou_pct"])
    required=set()
    quality_ok=True
    checked=set()
    for c in records("effects",240):
        s,endpoint,a,b=int(c["seed"]),c["endpoint"],c["candidate"],c["reference"]
        assert (s,endpoint,a,b) not in checked
        checked.add((s,endpoint,a,b))
        edges=[float(c[k]) for k in ("lo95","hi95","lo9875","hi9875")]
        assert -100<=edges[2]<=edges[0]<=edges[1]<=edges[3]<=100
        close(scores[s,endpoint,a]-scores[s,endpoint,b],float(c["delta_pp"]))
        if endpoint!="miou":
            assert int(c["gained"])-int(c["lost"])==int(full[s,endpoint,a]["hits"])-int(full[s,endpoint,b]["hits"])
        if a==m[1] and endpoint=="crowded" and b in (m[0],m[3]):
            required.add((s,b))
            quality_ok &= round(edges[0],12)>=-.50
            print(s,"anchors vs",b,"pp and nominal bounds",round(float(c["delta_pp"]),3),edges[:2])
    assert required=={(s,b) for s in (42,43) for b in (m[0],m[3])}
    for s in (42,43):
        for k in ("crowded","crowded_two","eligible","eligible_two","miou"):
            close(scores[s,k,m[1]],scores[s,k,m[2]])
        print(s,"hits",[full[s,"crowded",method]["hits"] for method in m])
    profiles=records("profiles",44)
    jobs=set("pre r42 r43 a42 b42 b43 a43 c42 d42 d43 c43".split())
    assert {(p["tag"],int(p["rank"])) for p in profiles}=={(t,i) for i in range(4) for t in jobs}
    for p in profiles:
        assert int(p["steps"])==5 and p["method"] in m
        assert 0<float(p["peak_hbm_gib"])<32
    for s in ("42","43"):
        for roles in ("ab","cd"):
            assert sorted(p["method"] for p in profiles if p["tag"] in {r+s for r in roles})==sorted(m)
    print("Crowded-recall criterion",quality_ok)
    print("Competitive latency criterion",passed)
    print("Joint criterion",{k:quality_ok and v for k,v in passed.items()})
    assert not quality_ok and not any(passed.values())
    print("Verified 32,768 calls in pooled timing units, 240 quality contrasts, 96 paired time contrasts, 44 profiles.")

if __name__=="__main__":
    verify()
