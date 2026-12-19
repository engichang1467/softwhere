"""Verify PR 49 from the private archives. No public image IDs or class masks.
Pass the quality JSON, the group map and a fresh output path. Assert checksum
lineage, timing order, physical rotation, bootstrap endpoints and component hits.
Rebuild small components with PIL and scipy and use explicit scene multiplicities.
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
from lookwhere.dense_audit import digest

P = Path("personal")
ARGS = SimpleNamespace(archives=P, root=P/"dense-data", groups=P/"ade-neighbors", audit=P/"ade-audit",
                       manifest=P/"readout44/release/quality.json")
METHODS = [f"{m}_{p}" for m in ("soft", "matched") for p in ("native", "gap8", "cap8")]
METHODS += ["grid", "random_d2"]
METHODS += ["soft_rank8", "soft_sham8", "matched_rank8", "matched_sham8"]
NAMES = METHODS
REQUIRED = ["matched_native", "matched_gap8", "matched_cap8", "grid", "matched_rank8"]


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
    moves = np.zeros((n,2,2,2,6), np.int64)
    for i, record in enumerate(records):
        layout = np.zeros((methods, 1369), bool)
        layout[np.arange(methods)[:, None], sites[i]] = True
        for comp in components(record):
            seen = layout[:, comp].sum(1)
            sizes[i] += 1
            hits[i] += np.stack([seen > 0, seen > 1], -1)
            flags = seen > 0
            for family, offset in enumerate((0,3)):
                native = bool(flags[offset])
                for previous in range(2):
                    old = bool(flags[offset+1+previous])
                    for pick in range(2):
                        new = bool(flags[8+2*family+pick])
                        affected = native and not old
                        moves[i,family,previous,pick] += np.asarray((
                            affected and new, affected, (not native) and (not old) and new,
                            old and not new, old, new), int)
    return hits, sizes, moves

def estimate(aggregates):
    shared = aggregates[..., 0, :]
    total = aggregates[..., 1, :]
    rate = np.divide(shared, total, out=np.zeros_like(shared, dtype=float), where=total > 0)
    return 100 * rate.sum(-1) / (total > 0).sum(-1)


def metric_panel(raw, memberships):
    # Canonical whole scenes. Preserve all empty rows.
    n = len(memberships)
    unique = sorted(set(memberships))
    slots = {m:i for i,m in enumerate(unique)}
    index = np.asarray([slots[m] for m in memberships])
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


def audit_latency(troot, seed_result, checks, FOCUS):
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
        assert bool(expected["screen"]) == bool(pooled<=.95 and wins>=25)
        if name in REQUIRED:
            checks["speed_"+name]=pooled<=.95 and wins>=25
            output[name]=dict(first16=float(np.median(ratios[:16])),last16=float(np.median(ratios[16:])),
                              by_chip=[dict(ratio=float(np.median(ratios[r::4])),wins=int((ratios[r::4]<1).sum()))
                                       for r in range(4)])
    return output



def verify_series(vals, expected, diffs):
    comparisons = {}
    for j in (8, 10):
        for k in range(12):
            if j != k:
                comparisons[NAMES[j]+"-"+NAMES[k]] = vals[:,j]-vals[:,k]
    for control,a,b in (("cap8",2,5),("sham8",9,11)):
        comparisons["interaction_"+control]=(vals[:,8]-vals[:,10])-(vals[:,a]-vals[:,b])
        name=NAMES[8]+"-"+NAMES[a]
        v=comparisons[name]
        adjusted=[v[0],*np.percentile(v[1:],[.625,99.375])]
        diffs.append(np.subtract(adjusted,expected["adjusted_pp"][name]))
    assert set(comparisons)==set(expected["delta_pp"])
    for m,series in zip(NAMES,vals.T,strict=True):
        diffs.append(np.subtract(ci(series),expected["percent"][m]))
    for m,series in comparisons.items():
        diffs.append(np.subtract(ci(series),expected["delta_pp"][m]))


def verify_caps(layout,report):
    result={}
    for name,j in (("soft",0),("matched",3)):
        old,free,cap=layout[:,j:j+3].transpose(1,0,2)
        edges=[np.sum((v<37)|(v>=1332)|(v%37==0)|(v%37==36),1) for v in (old,free,cap)]
        assert np.array_equal(edges[2],np.minimum(*edges[:2]))
        bind=edges[1]>edges[0]
        assert np.array_equal(bind,np.any(cap!=free,1))
        diff=report["geometry"]["replacements"][name]
        assert int(bind.sum())==diff["binding"]
        assert sum(diff["admitted_rings"])==sum(diff["displaced_rings"])==diff["changed_sites"]
        assert np.array_equal(np.asarray(diff["admitted_rings"])-np.asarray(diff["displaced_rings"]),
                              np.asarray(diff["capped"]["rings"])-np.asarray(diff["unrestricted"]["rings"]))
        start = 8 if j==0 else 10
        holes = [16,17,34,35,52,53,70,71] if j==0 else list(range(64,72))
        for extra in layout[:, start:start+2].transpose(1,0,2):
            assert np.array_equal(np.delete(extra,holes,1),np.delete(old,holes,1))
            assert not (extra[:,holes,None]==old[:,None,:]).any()
            border=(extra<37)|(extra>=1332)|(extra%37==0)|(extra%37==36)
            assert (border.sum(1)<=edges[0]).all()
            for block in np.array_split(extra.astype(int),64):
                y,x=divmod(block,37)
                d=np.maximum(abs(y[:,:,None]-y[:,None,:]),abs(x[:,:,None]-x[:,None,:]))
                assert (d[:,~np.eye(72,dtype=bool)]>=2).all()
        result[name]=dict(binding=int(bind.sum()),rows=len(old),violations=0)
    return result


def loadrows(root,keys,probe):
    readings={}
    for rank,n in enumerate([507,504,504,504]):
        path=root/f"{probe}-rank{rank}.npz"
        verified=json.loads((root/"scoring.json").read_bytes())["panels"][probe]["shard_sha256"][rank]
        assert _checksum(path)==path.with_suffix(".sha256").read_text().strip()==verified
        with np.load(path,allow_pickle=False) as z:
            assert list(z["methods"])==NAMES and len(z["ids"])==n and int(z["rank"])==rank
            for k,s,c in zip(z["ids"],z["sites"],z["counts"],strict=True):
                assert k not in readings
                readings[k]=(s,c)
    assert set(readings)==set(keys)
    layout, counts = (np.stack(x) for x in zip(*(readings[k] for k in keys),strict=True))
    assert (counts.sum((0,2,3))==2*488668796).all()
    return layout,counts

def parity(timed, keys, overall, single, scenes):
    refs={}
    for rank in range(4):
        assert _checksum(single/f"masks-{rank}.npz")==overall["single"]["panels"]["masks"][rank]
        assert _checksum(single/f"shared-rank{rank}.npz")==overall["single"]["panels"]["shared"]["shard_sha256"][rank]
        with np.load(single/f"masks-{rank}.npz",allow_pickle=False) as z, \
             np.load(single/f"shared-rank{rank}.npz",allow_pickle=False) as y:
            assert np.array_equal(z["ids"],y["ids"])
            refs.update({k:(s,m,c) for k,s,m,c in zip(z["ids"],y["sites"],z["stamps"],y["counts"],strict=True)})
    assert len(refs)==2019 and set(refs)==set(keys)
    modes=[]
    paired_blocks = {}
    pci = {k:tuple(row["pci"][0] for row in overall["runs"][k]["chips"]) for k in ("same","rotate")}
    assert pci["same"]==pci["rotate"]
    for k,root in timed.items():
        seen={}
        schedule=json.loads((root/"schedule.json").read_bytes())
        assert digest(schedule)==overall["runs"][k]["schedule"]
        chips=overall["runs"][k]["chips"]
        assert len({r['pci'][0] for r in chips})==4
        method_counts=np.zeros((12,3),int)
        for i in range(32):
            path=root/f"block-{i}.npz"
            assert _checksum(path)==overall[k]["blocks"][i]
            with np.load(path,allow_pickle=False) as z:
                rank=int(z["rank"])
                spec=schedule["blocks"][i]
                assert len(z["ids"])==32 and z["ids"].tolist()==spec["keys"]
                assert z["orders"].tolist()==spec["orders"] and spec["rank"]==rank
                assert rank==i%4 and tuple(z["methods"])==tuple(METHODS)
                block = (i-int(k=="rotate"))%32
                if k=="same": paired_blocks[block]=(rank,z["ids"].tolist())
                else: assert paired_blocks[block]==((rank-1)%4,z["ids"].tolist())
                a={field:z[field] for field in ["sites","stamps","counts","orders"]}
                for j,key in enumerate(z["ids"]):
                    assert key not in seen
                    payload=(a["sites"][j],a["stamps"][j],a["counts"][j])
                    for x, (left,right) in enumerate(zip(payload,refs[key],strict=True)):
                        method_counts[:,x]+=(left!=right).reshape(12,-1).any(1)
                    seen[key]=(chips[rank]["pci"][0],a["orders"][j],payload)
        assert len(seen)==len({scenes[key] for key in seen})==1024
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
    mapping=None
    first_schedule=None
    assert groups["single43"]=="u43" and "b43" not in groups.values()
    for seed in (42,43):
        study=quality["seeds"][str(seed)]
        keys,donors,scenes=_inventory(overlap,seed,raw["seeds"][str(seed)])
        units=[scenes[k] for k in keys]
        if mapping is None:mapping=dict(zip(keys,units,strict=True))
        assert dict(zip(keys,units,strict=True))==mapping
        _,records,_=pilot_splits(population,overlap,seed)
        assert [r.id for r in records]==keys
        caps={}
        chronology={}
        speed={}
        diffs=[]
        timed={}
        for role in ("score","single","same","rotate"):
            tag=groups[role+str(seed)]
            root=P/("pr49-k72-"+tag)/f"ranked-{seed}"
            assert _checksum(root/"complete.json")==study["runs"][role]["receipt"]
            assert _checksum(root/"complete.json")==(root.parent/"confirmed.sha256").read_text().split()[0]
            assert (root.with_suffix(".status")).read_text().strip()=="0"
            done=json.loads((root/"complete.json").read_bytes())
            cfg=json.loads((root/"run.json").read_bytes())
            assert digest(cfg)==done["identity"] and cfg["seed"]==seed and cfg["role"]==role
            assert digest(json.loads((root/"scoring.json").read_bytes()))==done["scoring_sha256"]
            assert json.loads((root/"metrics.json").read_bytes())["wandb_url"]==study["runs"][role]["url"]
            if role=="same":
                plan=json.loads((root/"schedule.json").read_bytes())
                if first_schedule is None:first_schedule=plan
                for k in ("blocks","warm"):
                    assert plan[k]==first_schedule[k]
            if role in ("same","rotate"):
                timed[role]=root
                cfg = json.loads((root/"run.json").read_bytes())
                assert cfg["single_sha256"]==_checksum(single/"complete.json")
                assert cfg["inference_batch"]==1
                for m in ("soft_rank8","matched_rank8"):
                    speed_checks={}
                    speed[role+"_"+m]=audit_latency(root,study[role],speed_checks,m)
                    assert all(speed_checks["parity_"+k] for k in METHODS)==bool(study[role]["exact"])
                    if m=="soft_rank8":
                        for c in REQUIRED:
                            assert speed_checks["speed_"+c]==study["checks"][role+"_"+c]
                with np.load(root/"block-0.npz") as a, np.load(root/"block-31.npz") as b:
                    chronology[role]=(int(a["begin_ns"]),int(b["end_ns"]))
                continue
            if role=="single": single=root
            layouts=[]
            for probe in ("shared","dense"):
                layout, raw_counts = loadrows(root,keys,probe)
                assert len(layout)==2019 and layout.shape[1:]==(12,72)
                layouts.append(layout)
                verify_series(metric_panel(raw_counts,units),study[role][probe],diffs)
            assert np.array_equal(*layouts)
            caps[role]=verify_caps(layout,study[role])
            hits,sizes,moves=recall(records,layout)
            for thresh,scope in ((3,"eligible"),(6,"crowded")):
                selected=sizes>=thresh
                target=study[role]["components"][scope]
                assert int(sizes[selected].sum())==target["components"] and int(selected.sum())==target["images"]
                for ix,metric in enumerate(("any_hit","two_hits")):
                    counts=np.stack([hits[:,:,ix],np.broadcast_to(sizes[:,None],hits.shape[:2])],2)
                    counts[~selected]=0
                    verify_series(metric_panel(counts[:,:,:,None],units),target[metric],diffs)
                recovery=moves.copy()
                recovery[~selected]=0
                rates=metric_panel(recovery.reshape(len(moves),8,6)[:,:,:2,None],units)
                col=0
                for fam,m in enumerate(("soft","matched")):
                    for c,ctrl in enumerate(("gap8","cap8")):
                        for k,kind in enumerate(("rank8","sham8")):
                            key=f"{m}_{kind}-{m}_{ctrl}"
                            values=recovery[:,fam,c,k].sum(axis=0)
                            item=target["recovery"][key]
                            fields=["restored","missed_native","other_gains","sacrificed","hits_before","hits_after"]
                            assert [item[f] for f in fields]==values.tolist() and item["defined_draws"]==20000
                            diffs.append(np.subtract(ci(rates[:,col]),item["recovered_pct"]))
                            col+=1
                            net=int(values[0]+values[2]-values[3])
                            assert net==int(values[5]-values[4])
                            pct=target["any_hit"]["percent"]
                            delta=pct[f"{m}_{kind}"][0]-pct[f"{m}_{ctrl}"][0]
                            assert abs(delta-100*net/target["components"])<1e-10
                            if kind=="rank8": assert abs(target["any_hit"]["delta_pp"][key][0]-delta)<1e-10
                if scope=="crowded" and role=="score":
                    assert target["recovery"]["soft_rank8-soft_gap8"]["missed_native"]=={42:308,43:315}[seed]
            print("Checked",seed,role,flush=True)
        order = ["same","rotate"] if seed==42 else ["rotate","same"]
        assert chronology[order[0]][1]<chronology[order[1]][0]
        if seed==42: last42=chronology["rotate"][1]
        else: assert last42<chronology["rotate"][0]
        verified=parity(timed,keys,study,single,scenes)
        max_error=float(np.abs(diffs).max())
        assert max_error<1.e-9 and len(diffs)==488
        result[str(seed)]=dict(max_error=max_error,quality_intervals=len(diffs),latency=verified)
        print(seed,result[str(seed)],flush=True)
        result[str(seed)].update(order=order,caps=caps,latency_sensitivity=speed)
    with Path(sys.argv[3]).open("x") as out:
        json.dump(result,out,sort_keys=True,indent=2)

if __name__=="__main__":
    main()
