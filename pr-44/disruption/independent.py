"""Independent replay check using direct raw count sums and scene multiplicities.

Run inside the SoftWhere checkout with the same authorized calibration inputs
as dense_shift_stats. No dependence on its collapse, geometry or gate helpers.
"""
from collections import Counter
from hashlib import blake2b, sha256
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
from scipy.sparse import csc_matrix

from lookwhere.dense_overlap import load_overlap
from lookwhere.dense_protocol import load_splits
from lookwhere.transfer_data import _patch_modes
from lookwhere.softwhere_experiment_utils import connected_components

P = Path("personal")
arm = ["shared", "dense"]
columns = ["native", "mild", "r4", "r8", "corrected", "rolled", "sham"]
policy = [s+"_"+c for s in ["soft","matched"] for c in columns] + ["random_d2"]


def shard(paths, ids, expected):
    table = {}
    schema = None
    for i,p in enumerate(paths):
        assert sha256(p.read_bytes()).hexdigest() == expected[i]
        with np.load(p, allow_pickle=False) as t:
            assert int(t["rank"]) == i and int(t["k"]) == 72
            names = t["methods"].tolist()
            if schema is None:
                schema = names
            assert names == schema
            for k,v,w in zip(t["ids"],t["sites"],t["counts"],strict=True):
                assert k not in table
                table[k] = (v,w)
    assert set(table)==set(ids)
    return schema, np.stack([table[x][0] for x in ids]), np.stack([table[x][1] for x in ids])


def indices(names, key):
    if key.endswith(("r4","r8")):
        return [names.index(key+a) for a in "ab"]
    if key.endswith("mild"):
        return [names.index(key+"_"+a) for a in "ab"]
    return [names.index(key)]


def check_motion(sites, names, seed_data):
    old = [names.index(s+"_native") for s in ("soft","matched")]
    for r,extent in (("r4",4),("mild",4),("r8",8)):
        observed = []
        for i,method in enumerate(["soft","matched"]):
            initial = sites[:,old[i]].astype(int)
            for index in indices(names,method+"_"+r):
                post = sites[:,index].astype(int)
                dx,dy = post%37-initial%37,post//37-initial//37
                assert np.isin(np.abs(dx)+np.abs(dy),[0,extent]).all()
                changed = (dx!=0)|(dy!=0)
                n = changed.sum(axis=1)
                for delta in (dx,dy,-dx,-dy):
                    assert np.array_equal(4*(delta==extent).sum(axis=1),n)
                dist = np.maximum(np.abs(post[:,:,None]//37-initial[:,None,:]//37),
                                  np.abs(post[:,:,None]%37-initial[:,None,:]%37))
                assert (dist.min(axis=2)[changed] >= 2).all()
                observed.append(n)
        assert np.all(np.array(observed)==observed[0])
        assert Counter(map(str,observed[0]))==seed_data["moves"][r]["counts"]


def coverage(ids, sites, masks):
    counts = np.zeros((len(ids),4,sites.shape[1],2,1),int)
    for i,k in enumerate(ids):
        with Image.open(masks[k]) as mask:
            sets = connected_components(_patch_modes(mask),3,25)
        if len(sets)<3:
            continue
        for j,row in enumerate(sites[i]):
            chosen = set(row)
            ns = [len(comp & chosen) for comp in sets]
            for m in (0,1):
                counts[i,m,j,:,0] = (sum(n>m for n in ns),len(sets))
        if len(sets)>=6:
            counts[i,2:] = counts[i,:2]
    return counts


def contrasts(x):
    out = {}
    for a in ("soft","matched"):
        orig = x[a+"_native"]
        adjusted = x[a+"_corrected"]
        for m in ("r4","mild","r8"):
            out[a+"_"+m+"_loss"] = orig - x[a+"_"+m]
        for c in ("rolled","sham"):
            out[a+"_vs_"+c] = adjusted-x[a+"_"+c]
            out[a+"_"+c+"_gain"] = x[a+"_"+c]-orig
        out[a+"_gain"] = adjusted-orig
    for m in ("r4","r8","mild"):
        out[m+"_interaction"] = (x["soft_native"]-x["matched_native"])-(x["soft_"+m]-x["matched_"+m])
    out["both_native"] = x["soft_native"]-x["matched_native"]
    out["both_corrected"] = x["soft_corrected"]-x["matched_corrected"]
    out["correction_interaction"] = out["both_corrected"]-out["both_native"]
    out["soft_vs_matched"] = x["soft_corrected"]-x["matched_native"]
    return out


def estimates(rows, membership):
    # Independent implementation. Draw scene slots, then apply a scene weight
    # to each original image instead of aggregating rows into clusters first.
    rng = np.random.default_rng(42)
    n = len(set(membership))
    assert n == 2010
    tab = csc_matrix(rows.reshape(len(rows), -1).astype(float))
    scores = []
    for batch in range(201):
        if batch==0:
            v = rows.sum(axis=0,keepdims=True)
        else:
            weights = np.array([np.bincount(g, minlength=n) for g in rng.integers(n,size=(100,n))],dtype=float)
            v = (weights[:,membership] @ tab).reshape(100,*rows.shape[1:])
        i,u = v[...,0,:], v[...,1,:]
        scores.append(np.nanmean(np.divide(100*i,u,out=np.full(i.shape,np.nan),where=u>0),axis=-1))
    x = dict(zip(policy,np.concatenate(scores).T,strict=True))
    return dict(percent=x,delta_pp=contrasts(x))


def check(seed, study, masks):
    scenes = {e["id"]:e["group_id"] for e in load_overlap(P/"ade-neighbors")["train"]
              if e["partition"] == "calibration"}
    ids = sorted(scenes,key=lambda k: (blake2b(f"{seed}:train:{k}".encode(),digest_size=16).digest(),k))
    assert len(ids)==2019
    codes = {}
    membership = [codes.setdefault(scenes[k],len(codes)) for k in ids]
    directory = P/f"pr44-shift{seed}"/f"disruption-{seed}"
    tables = []
    for j,head in enumerate(arm):
        files = [directory/f"{head}-rank{r}.npz" for r in range(4)]
        names,rows,data = shard(files,ids,study["panels"][head]["shard_sha256"])
        if not j:
            own = rows
            schema = names
            check_motion(own,schema,study)
        else:
            assert np.array_equal(own,rows) and names==schema
        ref = P/f"pr44-r{['fast','dense'][j]}{seed}"/f"pilot-{seed}"
        inputs = [ref/f"k72-rank{r}.npz" for r in range(4)]
        labels,all_sites,all_counts = shard(inputs,ids,[p.with_suffix(".sha256").read_text().strip() for p in inputs])
        for a,b in (("soft_native",f"t2{seed}_d2"),("matched_native","lookwhere_nms")):
            assert np.array_equal(own[:,names.index(a)],all_sites[:,labels.index(b)])
            assert np.array_equal(data[:,names.index(a)],all_counts[:,labels.index(b)])
        random = labels.index("random_d2")
        tables.append(np.concatenate([data,all_counts[:,random:random+1]],axis=1))
    sites = np.concatenate([own,all_sites[:,random:random+1]],axis=1)
    idx = [indices(schema+["random_d2"],k) for k in policy]
    counts = coverage(ids,sites,masks)
    tables.extend(counts.transpose(1,0,2,3,4))
    truth = [study[k] for k in arm]+[study["components"][s][h] for s in ("eligible","crowded")
                                      for h in ("any_hit","two_hits")]
    diff = []
    for raw,expect in zip(tables, truth,strict=True):
        # Sum the two repeats directly. The common factor cancels in each ratio.
        tab = np.stack([raw[:,columns].sum(1) for columns in idx],axis=1)
        for unit,signals in estimates(tab, membership).items():
            assert signals.keys()==expect[unit].keys()
            for key,series in signals.items():
                check = np.r_[series[0],np.percentile(series[1:],[2.5,97.5])]
                diff.extend(abs(check-expect[unit][key]))
    assert len(diff)==6*38*3 and max(diff)<1e-9 and np.isfinite(diff).all()
    print(seed,"verified",len(diff),"maximum absolute error",max(diff),flush=True)
    return dict(seed=seed,scenes=len(codes),draws=20000,intervals=len(diff)//3,
                values=len(diff),max_abs_error=float(max(diff)))


if __name__=="__main__":
    results = json.loads(Path(sys.argv[1]).read_bytes())
    records,_,_ = load_splits(P/"dense-data",P/"ade-audit",smoke=False,train_only=True)
    masks = {r.id:r.mask for r in records}
    checked = [check(s,results["seeds"][str(s)],masks) for s in [42,43]]
    with Path(sys.argv[2]).open("x") as f:
        json.dump(checked,f,indent=2)
        f.write("\n")
