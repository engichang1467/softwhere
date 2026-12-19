"""Paired host-only diagnostic on each B1 row, executed after all live timing."""
import json
from collections import Counter
from pathlib import Path
from time import perf_counter_ns
import numpy as np

from lookwhere.dense_hybrid_run import confirmed
from lookwhere.dense_rank_fill import fill
from lookwhere.dense_hybrid import replace
from lookwhere.dense_engine import _checksum

P=Path('personal/score49')
groups=json.loads((P/'groups.json').read_bytes())
result={}
arms=['cap8','rank8','sham8']
perms=[(0,1,2),(1,2,0),(2,0,1),(0,2,1),(2,1,0),(1,0,2)]
for seed in (42,43):
    tag=groups['single'+str(seed)]
    root=P.parent/f'pr49-k72-{tag}'/f'ranked-{seed}'
    cfg,report=confirmed(root)
    assert cfg["seed"]==seed and cfg["role"]=="single" and cfg["mode"]=="ranked" and cfg["k"]==72
    assert cfg["eval_count"]==2019 and not cfg["preflight"] and cfg["inference_batch"]==1
    assert cfg["commit"]=="22ff7bdeef985d8cdf9d87382c9f1cab04872666"
    for role in ("same","rotate"):
        session=groups[role+str(seed)]
        c,bench=confirmed(P.parent/f'pr49-k72-{session}'/f'ranked-{seed}')
        assert c["role"]==role and c["single_sha256"]==_checksum(root/"complete.json")
        assert bench["metrics"]["audit/exact"]==1 and c["seed"]==cfg["seed"] and c["commit"]==cfg["commit"]
    inputs=[]
    for r in range(4):
        src=root/f'maps-{r}.npz'
        labels=root/f'shared-rank{r}.npz'
        assert _checksum(src)==report['selection']['map_shards'][r]
        assert _checksum(labels)==labels.with_suffix('.sha256').read_text().strip()==report['panels']['shared']['shard_sha256'][r]
        with np.load(src,allow_pickle=False) as z,np.load(labels,allow_pickle=False) as y:
            assert np.array_equal(z['ids'],y['ids'])
            inputs.extend(zip(z['ids'].tolist(),z['maps'],y['sites'].astype(np.int64),strict=True))
    assert len(inputs)==2019 and len(set(i[0] for i in inputs))==2019
    order=np.random.default_rng(12049).permutation(len(inputs))
    for selector,first,planes,cols in [('soft',0,slice(0,4),[2,8,9]),('matched',3,slice(4,5),[5,10,11])]:
        out=[]
        counter=Counter()
        for i,row in enumerate(np.r_[order[:60],order]):
            key,maps,layout=inputs[row]
            scores=maps[planes]
            original=layout[first]
            times=[0]*3
            answer=[None]*3
            seq=perms[(i if seed==42 else 5-i)%6]
            if i>=60: counter[seq]+=1
            for j in seq:
                arm=arms[j]
                begin=perf_counter_ns()
                if j==0:
                    selected=replace(original,len(scores),arm,key,seed)
                else:
                    selected=fill(original,scores,arm,key,seed)
                times[j]=perf_counter_ns()-begin
                answer[j]=selected
            for j,col in enumerate(cols): assert np.array_equal(answer[j],layout[col])
            if i>=60: out.append(times)
        assert max(counter.values())-min(counter.values())==1 and len(out)==2019
        for pos in range(3):
            assert {sum(c for seq,c in counter.items() if seq[pos]==j) for j in range(3)}=={673}
        x=np.array(out)*1e-6
        def stats(y):
            return dict(mean_ms=float(y.mean()),p50_ms=float(np.median(y)),p95_ms=float(np.percentile(y,95)))
        summary={name:stats(x[:,i]) for i,name in enumerate(arms)}
        summary.update({arms[i]+'-'+arms[j]:stats(x[:,i]-x[:,j]) for i,j in [(1,0),(2,0),(2,1)]})
        result[str(seed)+'_'+selector]=dict(n=len(x),warm=60,order_counts=sorted(counter.values()),summary=summary)
        print(seed,selector,len(out),summary['rank8-cap8'],flush=True)
with (P/'host.json').open('x') as f: json.dump(result,f,allow_nan=False,sort_keys=True,indent=2)
