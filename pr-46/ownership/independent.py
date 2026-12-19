"""Independent count, component, connected group and paired timing readback.
From a PR 46 checkout pass quality.json, groups.json and a fresh audit.json output.
Only uses private, already staged inputs and the .npz files from the study.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import csr_matrix

from lookwhere.dense_overlap import load_overlap
from lookwhere.dense_protocol import load_splits
from lookwhere.dense_pilot import pilot_splits
from lookwhere.dense_conditioning import _inventory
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
    # Order by first appearance. Bootstrap complete connected components.
    n = len(memberships)
    unique = list(dict.fromkeys(memberships))
    slots = {m:i for i,m in enumerate(unique)}
    index = np.asarray([slots[m] for m in memberships])
    s = len(unique)
    assert (s,n) == (1000,2019)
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



NAMES = [f"{m}_{g}_{o}" for m in ("soft","matched") for g in ("native","gap8") for o in ("own","donor")]

def verify_series(vals, expected, diffs):
    # Component contrasts from independent linear combinations.
    matrix = {}
    for src, offset in (("soft",0),("matched",4)):
        a,b,c,d = vals[:,offset:offset+4].T
        matrix.update({src+"_native_ownership":a-b,src+"_gap8_ownership":c-d,
                       src+"_own_gain":c-a,src+"_donor_gain":d-b,
                       src+"_interaction":(c-d)-(a-b)})
    matrix["differential"]=matrix["soft_interaction"]-matrix["matched_interaction"]
    assert set(matrix)==set(expected["delta_pp"])
    for m,series in zip(NAMES,vals.T,strict=True):
        diffs.append(np.subtract(ci(series),expected["percent"][m]))
    for m,series in matrix.items():
        diffs.append(np.subtract(ci(series),expected["delta_pp"][m]))

def membership(keys, donors, scenes):
    # Build the undirected graph from scratch, using explicit scene vertices.
    import collections
    g=collections.defaultdict(set)
    for k in keys:
        for peer in (donors[k], ("scene",scenes[k])):
            g[k].add(peer)
            g[peer].add(k)
    labels={}
    n=0
    for k in keys:
        if k in labels:
            continue
        q=[k]
        while q:
            a=q.pop()
            if a not in labels:
                labels[a]=n
                q.extend(g[a])
        n+=1
    assert n==1000
    return [labels[k] for k in keys]

def loadrows(root,keys,probe):
    readings={}
    for rank,n in enumerate([507,504,504,504]):
        path=root/f"{probe}-rank{rank}.npz"
        assert _checksum(path)==path.with_suffix(".sha256").read_text().strip()
        with np.load(path,allow_pickle=False) as z:
            assert list(z["methods"])==NAMES and len(z["ids"])==n and int(z["rank"])==rank
            for k,s,c in zip(z["ids"],z["sites"],z["counts"],strict=True):
                assert k not in readings
                readings[k]=(s,c)
    assert set(readings)==set(keys)
    layout, counts = (np.stack(x) for x in zip(*(readings[k] for k in keys),strict=True))
    assert (counts.sum((0,2,3))==2*488668796).all()
    return layout,counts

def parity(timed, keys, seed, overall):
    refs={}
    for rank in range(4):
        with np.load(P/f"pr45-k72-d{seed}/hybrid-{seed}/shape-{rank}.npz",allow_pickle=False) as z:
            refs.update({k:(s,m,c) for k,s,m,c in zip(z["ids"],z["sites1"],z["stamp1"],z["counts"],strict=True)})
    assert len(refs)==2019 and set(refs)==set(keys)
    modes=[]
    for k,root in timed.items():
        seen={}
        chips=overall["runs"][k]["chips"]
        assert len({r['pci'][0] for r in chips})==4
        method_counts=np.zeros((12,3),int)
        for i in range(32):
            path=root/f"block-{i}.npz"
            assert _checksum(path)==overall[k]["blocks"][i]
            with np.load(path,allow_pickle=False) as z:
                rank=int(z["rank"])
                assert rank==i%4 and tuple(z["methods"])==tuple(METHODS)
                a={field:z[field] for field in ["sites","stamps","counts","orders"]}
                for j,key in enumerate(z["ids"]):
                    assert key not in seen
                    payload=(a["sites"][j],a["stamps"][j],a["counts"][j])
                    for x, (left,right) in enumerate(zip(payload,refs[key],strict=True)):
                        method_counts[:,x]+=(left!=right).reshape(12,-1).any(1)
                    seen[key]=(chips[rank]["pci"][0],a["orders"][j],payload)
        assert len(seen)==1024
        for i,m in enumerate(METHODS):
            values=overall[k]["timing"][m]
            assert method_counts[i].tolist()==[values[c+"_changes"] for c in ("site","mask","count")]
        modes.append(seen)
    a,b=modes
    assert set(a)==set(b)
    errors=np.zeros((12,3),int)
    for k in a:
        assert a[k][0]!=b[k][0]
        assert np.array_equal(a[k][1],b[k][1])
        for x,(left,right) in enumerate(zip(a[k][2],b[k][2],strict=True)):
            errors[:,x]+=(left!=right).reshape(12,-1).any(1)
    for i,m in enumerate(METHODS):
        assert errors[i].tolist()==[overall["repeat"][m][c] for c in ("sites","stamps","counts")]
    return dict(moved_images=len(a),moved_policy_requests=len(a)*12,differences=errors.sum(0).tolist())

def main():
    quality = json.loads(Path(sys.argv[1]).read_bytes())
    groups = json.loads(Path(sys.argv[2]).read_bytes())
    raw = json.loads(ARGS.manifest.read_bytes())
    overlap = load_overlap(ARGS.groups,audit=ARGS.audit)
    population,_,_=load_splits(ARGS.root,ARGS.audit,smoke=False,train_only=True)
    result={}
    for seed in (42,43):
        study=quality["seeds"][str(seed)]
        keys,donors,scenes=_inventory(overlap,seed,raw["seeds"][str(seed)])
        units=membership(keys,donors,scenes)
        _,records,_=pilot_splits(population,overlap,seed)
        assert [r.id for r in records]==keys
        positions={k:i for i,k in enumerate(keys)}
        pick=[positions[donors[k]] for k in keys]
        diffs=[]
        timed={}
        for role in ("score","single","same","rotate"):
            tag=groups[role+str(seed)]
            root=P/("pr46-k72-"+tag)/f"ownership-{seed}"
            assert _checksum(root/"complete.json")==study["runs"][role]["receipt"]
            if role in ("same","rotate"):
                timed[role]=root
                audit_latency(root,study[role],{})
                continue
            layouts=[]
            for probe in ("shared","dense"):
                layout, raw_counts = loadrows(root,keys,probe)
                assert np.array_equal(layout[pick,::2],layout[:,1::2])
                layouts.append(layout)
                verify_series(metric_panel(raw_counts,units),study[role][probe],diffs)
            assert np.array_equal(*layouts)
            hits,sizes=recall(records,layout)
            for thresh,scope in ((3,"eligible"),(6,"crowded")):
                selected=sizes>=thresh
                target=study[role]["components"][scope]
                assert int(sizes[selected].sum())==target["components"] and int(selected.sum())==target["images"]
                for ix,metric in enumerate(("any_hit","two_hits")):
                    counts=np.stack([hits[:,:,ix],np.broadcast_to(sizes[:,None],hits.shape[:2])],2)
                    counts[~selected]=0
                    verify_series(metric_panel(counts[:,:,:,None],units),target[metric],diffs)
            print("Reviewed",seed,role,flush=True)
        verified=parity(timed,keys,seed,study)
        max_error=float(np.abs(diffs).max())
        assert max_error<1.e-9 and len(diffs)==228
        result[str(seed)]=dict(max_error=max_error,quality_intervals=len(diffs),latency=verified)
        print(seed,result[str(seed)],flush=True)
    with Path(sys.argv[3]).open("x") as out:
        json.dump(result,out,sort_keys=True,indent=2)

if __name__=="__main__":
    main()
