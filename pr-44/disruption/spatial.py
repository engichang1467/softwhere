"""Post hoc diagnostic. Read verified integer site IDs and fit histograms only.

Recreate from the published quality.json and the authenticated private score
shards on the same host. Each image counts once after averaging repetitions.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

N = 37**2
XY = np.stack(np.unravel_index(np.arange(N), (37,37)), axis=1)
STATS = ("mean_first","mean_fifth","median_first","median_fifth","p95_first","p95_fifth")
SELECTIONS = ("native","mild","r4","r8","corrected","sham","rolled")


def gaps(row):
    # Euclidean grid distance. Reproduce the readout's neighbor radii,
    # independent of the ID tie break. There are no labels or pixel weights.
    out = []
    for j,sites in enumerate(row):
        coords = XY[sites]
        dist = cKDTree(coords).query(XY,k=[1,5])[0]
        if j == 0:
            naive = np.sqrt(((XY[:, None]-coords)**2).sum(-1))
            assert np.array_equal(dist,np.sort(naive,axis=1)[:,[0,4]])
        assert (dist[:,0]==0).sum()==72
        out.append(np.r_[dist.mean(0), np.median(dist,axis=0),np.quantile(dist,.95,axis=0)])
    return np.asarray(out)


def indices(names,method,cond):
    tag = method+"_"+cond
    if cond in ("r4","r8"):
        return [names.index(tag+x) for x in "ab"]
    if cond=="mild":
        return [names.index(tag+"_"+x) for x in "ab"]
    return [names.index(tag)]


def read_seed(seed,q,pool):
    path = Path("personal") / f"pr44-shift{seed}" / f"disruption-{seed}"
    sites=[]
    names=None
    for j,sha in enumerate(q["panels"]["shared"]["shard_sha256"]):
        f=path/f"shared-rank{j}.npz"
        assert sha256(f.read_bytes()).hexdigest()==sha
        with np.load(f,allow_pickle=False) as z:
            if names is None:
                names=z["methods"].tolist()
            assert names==z["methods"].tolist()
            sites.append(z["sites"])
    sites=np.concatenate(sites)
    assert sites.shape==(2019,20,72)
    dist=np.stack(list(pool.map(gaps,sites.transpose(1,0,2))),axis=1)
    result={}
    for i,s in enumerate(("soft","matched")):
        fit=np.array(q["prior"][i])
        assert fit.sum()==18176*72
        # Keep tied frequencies together. The first decile may contain
        # more than one tenth of the cells, or be empty for a large tie.
        group=((rankdata(fit,method="average")-.5)*10/N).astype(int)
        sizes=np.bincount(group,minlength=10)
        by=dict(decile_sites=sizes.tolist(),never_sites=int((fit==0).sum()),
                single_sites=int((fit==1).sum()),policies={})
        ref=dist[:,names.index(s+"_native")]
        for cond in SELECTIONS:
            cols=indices(names,s,cond)
            selected=sites[:,cols]
            saved=q["position"][s+"_"+cond]
            assert np.array_equal(np.bincount(selected.ravel(),minlength=N)/len(cols),saved["counts"])
            stats=dist[:,cols].mean(axis=1)
            freq=fit[selected]
            shares=np.bincount(group[selected].ravel(),minlength=10)*100/selected.size
            assert np.isclose(shares.sum(),100)
            by["policies"][cond]=dict(
                selection_by_fit_decile_pct=shares.tolist(),
                never_selected_pct=float(100*(freq==0).mean()),
                at_most_once_pct=float(100*(freq<=1).mean()),
                fit_frequency_median=float(np.median(freq)),
                average=dict(zip(STATS,stats.mean(0).tolist())),
                fractions_closer_pct=dict(zip(STATS,((stats<ref).mean(0)*100).tolist())))
        result[s]=by
    return result


if __name__=="__main__":
    q=json.loads(Path(sys.argv[1]).read_bytes())
    with ProcessPoolExecutor(max_workers=10) as pool:
        results={k:read_seed(k,q["seeds"][k],pool) for k in ("42","43")}
    with Path(sys.argv[2]).open("x") as f:
        json.dump(results,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("Verified descriptive post hoc geometry for both seeds")
