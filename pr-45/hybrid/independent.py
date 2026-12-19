"""Independently recompute aggregate metrics and scene intervals from private evidence.

Run from the final PR checkout with PYTHONPATH=. using the repo's CPU uv extra.
Arguments: release quality.json, output path, scoring-42, timing-42, shapes-42,
scoring-43, timing-43 and shapes-43 (six private run directories).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csr_matrix

from lookwhere.dense_hybrid_stats import collect
from lookwhere.dense_hybrid_run import confirmed
from lookwhere.dense_engine import _checksum

P = Path("personal")
ARGS = SimpleNamespace(archives=P, root=P/"dense-data", groups=P/"ade-neighbors", audit=P/"ade-audit",
                       manifest=P/"readout44/release/quality.json")
METHODS = [f"{m}_{p}" for m in ("soft", "matched") for p in ("native", "gap4", "gap8", "rand4", "rand8")]
METHODS += ["grid", "random_d2"]
FOCUS = "soft_gap8"
REQUIRED = ["matched_native", "matched_gap8", "grid"]
PRIMARY = REQUIRED + ["soft_native", "soft_rand8", "random_d2"]


def components(record):
    # PIL geometry and scipy connected labeling, independent of the evaluation utilities.
    with Image.open(record.mask) as source:
        w, h = source.size
        width, height = 518*w//min(w, h), 518*h//min(w, h)
        m = source.resize((width, height), Image.Resampling.NEAREST)
        x, y = round((width-518)/2), round((height-518)/2)
        crop = np.asarray(m.crop((x, y, x+518, y+518)))
    patches = crop.reshape(37, 14, 37, 14).transpose(0, 2, 1, 3).reshape(37**2, 196)
    idx = patches + np.arange(37**2)[:, None] * 151
    counts = np.bincount(idx.ravel(), minlength=37**2 * 151).reshape(-1, 151)
    labels = counts.argmax(1).reshape(37, 37)
    result = []
    for category in np.unique(labels):
        if category:
            regions, _ = ndimage.label(labels == category)
            sizes = np.bincount(regions.ravel())
            for k in np.flatnonzero((sizes >= 3) & (sizes <= 25)):
                if k:
                    result.append(np.flatnonzero(regions.ravel() == k))
    return result


def recall(records, sites):
    n, methods = sites.shape[:2]
    hits = np.zeros((n, methods, 2), np.int64)
    sizes = np.zeros(n, np.int64)
    for i, record in enumerate(records):
        layout = np.zeros((methods, 1369), bool)
        layout[np.arange(methods)[:, None], sites[i]] = True
        for comp in components(record):
            seen = layout[:, comp].sum(1)
            sizes[i] += 1
            hits[i] += np.stack([seen > 0, seen > 1], -1)
    return hits, sizes

def estimate(aggregates):
    shared = aggregates[..., 0, :]
    total = aggregates[..., 1, :]
    rate = np.divide(shared, total, out=np.zeros_like(shared, dtype=float), where=total > 0)
    return 100 * rate.sum(-1) / (total > 0).sum(-1)


def metric_panel(raw, memberships):
    # Group in lexical order using an indicator matrix. Bootstrap on whole scenes.
    n = len(memberships)
    unique, index = np.unique(memberships, return_inverse=True)
    s = len(unique)
    assert (s,n) == (2010,2019)
    indicator=csr_matrix((np.ones(n), (index.ravel(),np.arange(n))), shape=(s,n))
    table = indicator @ csr_matrix(raw.reshape(n,-1), dtype=np.float64)
    pooled = np.asarray(table.sum(axis=0)).reshape((1,*raw.shape[1:]))
    values = [estimate(pooled)]
    rng = np.random.default_rng(42)
    for i in range(0,20000,100):
        idx = rng.integers(s,size=(100,s))
        weights = csr_matrix((np.ones(idx.size),(np.repeat(np.arange(100),s),idx.ravel())),shape=idx.shape)
        sums = (weights @ table).toarray().reshape((100,*raw.shape[1:]))
        values.append(estimate(sums))
    out = np.vstack(values)
    assert out.shape == (20001,raw.shape[1]) and np.isfinite(out).all()
    return out


def ci(x):
    return [float(x[0]),*np.percentile(x[1:],[2.5,97.5]).tolist()]


def verify_series(vals, expected, diffs):
    for j,m in enumerate(METHODS):
        diffs.append(np.subtract(ci(vals[:,j]),expected["percent"][m]))
    for pair,interval in expected["delta_pp"].items():
        if "mild" in pair:
            continue
        if pair.startswith("interaction"):
            a,b,c,d = [METHODS.index(name) for name in ("soft_gap"+pair[-1],"soft_native",
                                                          "matched_gap"+pair[-1],"matched_native")]
            panel = (vals[:,a]-vals[:,b])-(vals[:,c]-vals[:,d])
        else:
            a,b=pair.split("-")
            panel = vals[:,METHODS.index(a)]-vals[:,METHODS.index(b)]
        diffs.append(np.subtract(ci(panel),interval))


def audit_latency(troot, seed_result, checks):
    ms = np.stack([np.load(troot/f"block-{i}.npz")["elapsed_ns"] for i in range(32)])*1e-6
    assert ms.shape == (32,32,12)
    chosen = np.random.default_rng(42).integers(32,size=(20000,32))
    output={}
    for name in METHODS:
        j=METHODS.index(name)
        ts=seed_result["timing"][name]
        for p in (50,90,95):
            assert np.isclose(np.percentile(ms[:,:,j],p), ts[f"p{p}_ms"],atol=1e-7,rtol=0)
        checks["parity_"+name]=not any(ts[k] for k in ("mask_changes","site_changes","count_changes"))
        if name==FOCUS:
            continue
        x=ms[:,:,METHODS.index(FOCUS)]
        y=ms[:,:,j]
        ratios=np.median(x,1)/np.median(y,1)
        pooled=float(np.median(x)/np.median(y))
        wins=int(np.sum(ratios<1))
        limit=np.percentile(np.median(ratios[chosen],axis=1),[2.5,97.5])
        expected=seed_result["latency"][FOCUS+"-"+name]
        assert (np.isclose(pooled,expected["pooled_median_ratio"],atol=1e-8,rtol=0) and wins==expected["wins"]
                and np.allclose(limit,expected["block_ci"],atol=1e-8,rtol=0))
        if name in REQUIRED:
            checks["speed_"+name]=pooled<=.95 and wins>=25
            output[name]=dict(first16=float(np.median(ratios[:16])),last16=float(np.median(ratios[16:])),
                              by_chip=[dict(ratio=float(np.median(ratios[r::4])),wins=int((ratios[r::4]<1).sum()))
                                       for r in range(4)])
    return output


def numerical(droot, score_root, time_root, keys, shared, groups, b8, study):
    config,diag=confirmed(droot)
    assert config["role"]=="shapes" and config["seed"]==study["seed"]
    assert config["source_receipt"]==_checksum(score_root/"complete.json")
    assert config["timing_receipt"]==_checksum(time_root/"complete.json")
    assert config["plan_sha256"]==study["schedule"]
    assert diag["timed"]==1024 and diag["recipients"]==2019
    saved={}
    for i in range(4):
        p=droot/f"shape-{i}.npz"
        assert _checksum(p)==diag["sha256"][i]
        with np.load(p,allow_pickle=False) as shard:
            for name, counts in zip(shard["ids"],shard["counts"],strict=True):
                assert name not in saved
                saved[name]=counts
    assert set(saved)==set(keys)
    b1counts=np.array([saved[k] for k in keys])
    assert np.array_equal(b1counts.sum((2,3)),shared.sum((2,3)))
    vals=metric_panel(b1counts,groups)
    shape={}
    j=METHODS.index(FOCUS)
    for k,m in enumerate(METHODS):
        s=diag["metrics"]
        assert abs(s[m+"/b1_miou_pct"]-vals[0,k])<1e-9
        assert abs(s[m+"/b8_miou_pct"]-b8[0,k])<1e-9
        shape[m]=dict(b1=ci(vals[:,k]),b1_minus_b8=ci(vals[:,k]-b8[:,k]),
                      advantage=ci(vals[:,j]-vals[:,k]),
                      shift=ci((vals[:,j]-vals[:,k])-(b8[:,j]-b8[:,k])))
    return dict(commit=config["commit"],metrics=diag["metrics"],shape=shape,shards=diag["sha256"])

def examine(study, paths):
    seed=study["seed"]
    score_root,time_root,droot=paths
    records,src,panels,_,_,_,_,_=collect(seed,score_root,time_root,ARGS)
    keys=src["ids"]
    groups=[src["scenes"][k] for k in keys]
    assert [r.id for r in records]==keys
    diffs=[]
    checks={}
    for head in ("dense","shared"):
        panel=panels[head]
        assert list(panel["methods"])==METHODS
        observed=panel["counts"]
        assert (observed.sum((0,2,3))==2*488668796).all()
        score=metric_panel(observed,groups)
        verify_series(score,study[head],diffs)
    for i,ref in enumerate(PRIMARY):
        gap=ci(score[:,METHODS.index(FOCUS)]-score[:,METHODS.index(ref)])
        checks["miou_"+ref]=gap[1]>(.5 if i<3 else 0)
    sites=panel["sites"].astype(np.int64)
    assert sites.shape==(2019,12,72) and sites.min()>=0 and sites.max()<1369
    for row in sites:
        dy,dx=np.divmod(row,37)
        distances=np.maximum(abs(dy[:,:,None]-dy[:,None,:]),abs(dx[:,:,None]-dx[:,None,:]))
        assert np.all((distances<2).sum((1,2))==72)
    for first,q in ((0,4),(5,1)):
        for offset,removed in enumerate((4,8,4,8),1):
            diff=(sites[:,first]!=sites[:,first+offset]).reshape(2019,q,-1)
            assert np.all(diff.sum(-1)==removed//q)
            assert diff[:,:,-(removed//q):].all()
    hits,sizes=recall(records,sites)
    for scope,t,images,n in (("eligible",3,1356,10615),("crowded",6,810,8489)):
        valid=sizes>=t
        assert valid.sum()==images and sizes[valid].sum()==n
        for col,field in enumerate(("any_hit","two_hits")):
            raw=np.stack([hits[:,:,col],np.broadcast_to(sizes[:,None],hits.shape[:2])],2)
            raw[~valid]=0
            values=metric_panel(raw[...,None],groups)
            verify_series(values, study["components"][scope][field],diffs)
            if col==0:
                change=ci(values[:,METHODS.index(FOCUS)]-values[:,METHODS.index("soft_native")])
                checks["recall_"+scope]=change[1]>=-.5
    latency=audit_latency(time_root,study,checks)
    assert checks==study["checks"]
    err=float(np.abs(diffs).max())
    assert err < 1e-9,err
    extra=numerical(droot,score_root,time_root,keys,observed,groups,score,study)
    print("Verified",seed,len(diffs),"intervals",err,"max difference",flush=True)
    return dict(seed=seed,quality_intervals=len(diffs),max_error=err,
                allocation_sites=int(sites.size),checks=checks,stability=latency,numerical=extra)


def main():
    q,out,*paths=map(Path,sys.argv[1:])
    evidence=json.loads(q.read_bytes())
    ARGS.commit=evidence["commit"]
    assert len(paths)==6 and not out.exists()
    assert estimate(np.array([[[[1,0,0],[1,2,0]]]])).item()==50
    result={str(s):examine(evidence["seeds"][str(s)],paths[3*i:3*i+3]) for i,s in enumerate((42,43))}
    assert bool(evidence["advance"])==all(all(a["checks"].values()) for a in result.values())
    with out.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)

if __name__ == "__main__":
    main()
