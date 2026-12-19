"""Compare controls, then measure post hoc support for an eighth-slot counterfactual.

Run with the authorized replay folders and independent.py on the same host. No
model evaluations. Fix cap8's first seven picks. Compare alternatives with the
same exact border depth and nearest squared distance as its last pick. The
label-informed ceiling is evaluated separately after all candidates and choices
are fixed. It never feeds a policy or decision rule.
"""
from pathlib import Path
import hashlib
import sys
import json
import numpy as np
from lookwhere.dense_hybrid_run import confirmed
from lookwhere.dense_ranked import METHODS
P=Path("personal/score49")
RUN="22ff7bdeef985d8cdf9d87382c9f1cab04872666"
def load(tag):
    if tag=="b43": tag="u43"
    root=P.parent/("pr49-k72-"+tag)/("ranked-"+tag[1:])
    cfg,report=confirmed(root)
    assert cfg["seed"]==int(tag[1:]) and cfg["commit"]==RUN and not cfg["preflight"]
    assert (cfg["role"],cfg["inference_batch"])==(("score",8) if tag[0]=="s" else ("single",1))
    out={}
    for r in range(4):
        f=root/f"shared-rank{r}.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==report["panels"]["shared"]["shard_sha256"][r]
        with np.load(f) as a:
            assert tuple(a["methods"])==METHODS
            for key,sites in zip(a["ids"],a["sites"],strict=True):
                assert key not in out
                out[key]=sites
    assert len(out)==2019
    return out

def compare(prefix):
    left=load(prefix+'42')
    right=load(prefix+'43')
    assert set(left)==set(right)
    sameIds=(np.stack([left[k] for k in sorted(left)])==np.stack([right[k] for k in sorted(left)])).all(2)
    n=dict(zip(METHODS,(~sameIds).sum(0).tolist(),strict=True))
    return n
data={name:compare(p) for p,name in (("s","score"),("b","single"))}
print("Cross-seed differences",data)

from collections import Counter
from independent import ARGS, components, load_overlap, load_splits, pilot_splits
from lookwhere.dense_rank_fill import priorities, ring_shuffle

N=37**2
row,col=divmod(np.arange(N,dtype=np.int16),37)
dist=(row[:,None]-row)**2+(col[:,None]-col)**2
depth=np.minimum.reduce([row,col,36-row,36-col])

def choose(native, cap, maps, key, seed):
    """Enumerate the final legal distance-and-depth ties on a fixed path."""
    holes=np.array([16,17,34,35,52,53,70,71] if len(maps)==4 else list(range(64,72)))
    assert len(maps) in (1,4) and np.isfinite(maps).all()
    keep=np.delete(native,holes)
    assert np.array_equal(keep,np.delete(cap,holes))
    near=dist[keep].min(axis=0)
    near[native]=-1
    left=int(np.count_nonzero(depth[native[holes]]==0))
    if not left: near[depth==0]=-1
    shuffled=ring_shuffle(maps,near>=4,priorities(str(key),seed))
    for idx in holes:
        assert near[cap[idx]]>=4 and cap[idx]==int(near.argmax())
        if idx==71: break
        left-=int(depth[cap[idx]]==0)
        assert left>=0
        np.minimum(near,dist[cap[idx]],out=near)
        if not left: near[depth==0]=-1
    cand=np.flatnonzero((near==near[cap[-1]]) & (depth==depth[cap[-1]]))
    assert cand[0]==cap[-1] and not np.isin(cand,native).any()
    # Independently check every site at this depth against all other final sites.
    ring=np.flatnonzero(depth==depth[cap[-1]])
    actual=dist[cap[:-1]][:,ring].min(axis=0)
    assert np.array_equal(cand,ring[(actual==near[cap[-1]]) & ~np.isin(ring,native)])
    # The final slot always comes from the last originating map.
    a=maps[-1,cand]
    b=shuffled[-1,cand]
    return cand,int(a.argmax()),int(b.argmax()),bool(np.ptp(a)>0)

def component_counts(native, cap, choices, truth, sham, field):
    """Only sites in previously uncovered components can add a new hit."""
    assert choices[0]==cap[-1]
    retained=set(field[cap[:-1]].tolist())-{0}
    before=set(field[native].tolist())-{0}
    after=retained | (set([int(field[cap[-1]])])-{0})
    reach=set(field[choices].tolist())-{0}
    extra=np.array([int(x>0 and x not in retained) for x in field[choices]])
    best=int(extra.max()-extra[0])
    assert best==int(bool(reach-retained))-int(len(after)>len(retained))
    restorable=int(bool((before-after) & reach))
    return dict(restorable=restorable,free_restoration=int(restorable and not extra[0]),native_hits=len(before),cap_hits=len(after),missed_native=len(before-after),
        reachable_native=len((before-after) & reach),oracle_net_upper=best,
        real_minus_cap=int(extra[truth]-extra[0]),sham_minus_cap=int(extra[sham]-extra[0]),
        real_minus_sham=int(extra[truth]-extra[sham]))

# Test a singleton, an exchange losing one hit while restoring another, and
# a genuinely avoidable miss. Component 0 denotes background.
def fixtures():
    field=np.array([1,1,2,0,3,4])
    native=np.array([0,2,5])
    for cap, choices, a,b, ceiling,possible in [
        ([0,1],[1],0,0,0,0),([0,4],[4,2,5],1,0,0,2),([0,3],[3,2],1,0,1,1)]:
        m=component_counts(native,np.array(cap),np.array(choices),a,b,field)
        assert (m["oracle_net_upper"],m["reachable_native"],m["real_minus_cap"])==(ceiling,possible,ceiling)
fixtures()
overlap=load_overlap(ARGS.groups,audit=ARGS.audit)
population,_,_=load_splits(ARGS.root,ARGS.audit,smoke=False,train_only=True)
data["diagnostic"]=dict(analysis="post_hoc_final_slot_support",model_evaluations=0,
    decision_eligible=False,commit=RUN,path="cap8 first seven",matching="squared distance and exact depth")
data["last_slot"]={}
data["joint"]={}
labels={}
for seed in (42,43):
    _,records,_=pilot_splits(population,overlap,seed)
    assert len(records)==2019
    for rec in records:
        if rec.id in labels:continue
        small=components(rec)
        field=np.zeros(N,np.int16)
        for c,loc in enumerate(small,1):
            assert not field[loc].any()
            field[loc]=c
        labels[rec.id]=(field,len(small))
    assert len(labels)==2019
    root=P.parent/f"pr49-k72-s{seed}"/f"ranked-{seed}"
    cfg,report=confirmed(root)
    assert cfg['seed']==seed and cfg['role']=='score' and cfg['inference_batch']==8 and cfg['k']==72
    assert cfg["commit"]=="22ff7bdeef985d8cdf9d87382c9f1cab04872666"
    summary={}
    joint={"all":Counter(),"crowded":Counter()}
    keys=set()
    for rank in range(4):
        path=root/f"maps-{rank}.npz"
        src=root/f"shared-rank{rank}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==report["selection"]["map_shards"][rank]
        assert hashlib.sha256(src.read_bytes()).hexdigest()==report["panels"]["shared"]["shard_sha256"][rank]
        with np.load(path,allow_pickle=False) as z,np.load(src,allow_pickle=False) as r:
            assert np.array_equal(z['ids'],r['ids']) and tuple(r['methods'])==METHODS
            for key,sites,maps in zip(z['ids'],r['sites'],z['maps'],strict=True):
                assert key not in keys
                keys.add(key)
                opportunity=[]
                for name,native,cap,planes in [('soft',sites[0],sites[2],maps[:4]),('matched',sites[3],sites[5],maps[4:])]:
                    cand,t,s,var=choose(native,cap,planes,key,seed)
                    opportunity.append(int(len(cand)>1))
                    counts=dict(n=1,multiple=int(len(cand)>1),singleton=int(len(cand)==1),distinct=int(var),
                       true_changed=int(t!=0),sham_changed=int(s!=0),disagree=int(t!=s),candidates=len(cand))
                    out=summary.setdefault(name,dict(all=Counter(),crowded=Counter()))
                    out['all'].update(counts)
                    field,n=labels[key]
                    if n>=6:
                        out['crowded'].update(counts)
                        out['crowded'].update(components=n)
                        out['crowded'].update(component_counts(native,cap,cand,t,s,field))
                pair=("neither","matched_only","soft_only","both")[2*opportunity[0]+opportunity[1]]
                joint["all"][pair]+=1
                if n>=6: joint["crowded"][pair]+=1
    assert keys==set(labels)
    for scope,total in [("all",2019),("crowded",810)]:
        assert sum(joint[scope].values())==total
        for selector in ("matched","soft"):
            assert joint[scope]["both"]+joint[scope][selector+"_only"]==summary[selector][scope]["multiple"]
    data["joint"][str(seed)]=joint
    for name,row in summary.items():
        y=row["crowded"]
        assert row["all"]["n"]==2019 and (y["n"],y["components"])==(810,8489)
        assert y["cap_hits"]==({"soft":{42:4943,43:4913}[seed],"matched":5400}[name])
        assert 0<=y["free_restoration"]<=y["restorable"]<=y["reachable_native"]<=y["missed_native"]
        assert y["free_restoration"]<=y["oracle_net_upper"]
        assert abs(y["real_minus_cap"])<=y["true_changed"] and abs(y["sham_minus_cap"])<=y["sham_changed"]
        assert abs(y["real_minus_sham"])<=y["disagree"]
        assert 0<=y["oracle_net_upper"]<=y["multiple"]<=y["n"]
        assert y["real_minus_cap"]<=y["oracle_net_upper"] and y["sham_minus_cap"]<=y["oracle_net_upper"]
        assert y["real_minus_sham"]==y["real_minus_cap"]-y["sham_minus_cap"]
        for part in row.values():
            assert part["multiple"]+part["singleton"]==part["n"]
            assert part["true_changed"]<=part["distinct"]<=part["multiple"]
            assert max(part["disagree"],part["sham_changed"])<=part["multiple"]
        print(seed,name,y["multiple"],y["disagree"],y["reachable_native"],y["oracle_net_upper"],flush=True)
    data["last_slot"][str(seed)]=summary
with Path(sys.argv[1]).open("x") as f:
    json.dump(data,f,sort_keys=True,allow_nan=False,indent=2)
