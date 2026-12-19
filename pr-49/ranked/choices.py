"""Complementary B8 checks. Compare choices in their own shrinking legal sets.

This measures the rank of the original score, even for the shuffled policy.
Save aggregate maps, quantiles and semantic class intersections only.
"""
from pathlib import Path
import json, hashlib, sys
import numpy as np
from lookwhere.dense_hybrid_run import confirmed
from lookwhere.dense_engine import _checksum
from lookwhere.dense_border import depth
from lookwhere.dense_ranked import METHODS

P=Path('personal/score49')
groups=json.loads((P/'groups.json').read_bytes())
y,x=divmod(np.arange(37**2,dtype=np.int16),37)
dist=(x[:,None]-x)**2+(y[:,None]-y)**2
rings=depth(np.arange(37**2))
def pct(data,pos):
    if len(data)==1: return 50.
    return 50*(2*np.count_nonzero(data<pos)+np.count_nonzero(data==pos)-1)/(len(data)-1)
def measure(layout,base,maps,slots,heat):
    near=dist[np.delete(base,slots)].min(0)
    near[base]=-1
    cap=np.count_nonzero(rings[base[slots]]==0)
    records=[]
    for j,k in enumerate(slots):
        if not cap: near[rings==0]=-1
        valid=near>=4
        chosen=layout[k]
        assert valid[chosen] and not np.any(chosen==base)
        values=maps[j//2 if len(maps)==4 else 0]
        rank=pct(values[valid],values[chosen])
        fidelity=pct(near[valid],near[chosen])
        records.append([rank,fidelity,np.sqrt(float(near[chosen])),np.sum(valid),rings[chosen],
                        float(near[chosen]==near.max())])
        heat[chosen]+=1
        if rings[chosen]==0: cap-=1
        np.minimum(near,dist[chosen],out=near)
    assert cap>=0
    return records
for s in sys.argv[1:]:
    tag=groups['score'+s]
    root=P.parent/('pr49-k72-'+tag)/('ranked-'+s)
    cfg,report=confirmed(root)
    assert cfg['methods']==list(METHODS) and cfg['role']=='score'
    assert cfg['seed']==int(s) and not cfg['preflight'] and cfg['inference_batch']==8 and cfg['k']==72
    assert cfg['commit']=='22ff7bdeef985d8cdf9d87382c9f1cab04872666' and cfg['mode']=='ranked' and cfg['eval_count']==2019
    counts=np.zeros((12,2,150),np.int64)
    rec={m:[] for m in (METHODS[i] for i in [2,8,9,5,10,11])}
    heat={m:np.zeros(37**2,int) for m in rec}
    for r in range(4):
        maps=root/f'maps-{r}.npz'
        layout=root/f'shared-rank{r}.npz'
        assert _checksum(maps)==report['selection']['map_shards'][r]
        assert _checksum(layout)==layout.with_suffix('.sha256').read_text().strip()==report['panels']['shared']['shard_sha256'][r]
        with np.load(maps,allow_pickle=False) as z, np.load(layout,allow_pickle=False) as f:
            assert np.array_equal(z['ids'],f['ids'])
            counts+=f['counts'].sum(0,dtype=np.int64)
            for sites,raw in zip(f['sites'],z['maps'],strict=True):
                for base,planes,holes,cols in [(0,raw[:4],[16,17,34,35,52,53,70,71],[2,8,9]),
                                                 (3,raw[4:],list(range(64,72)),[5,10,11])]:
                    for col in cols:
                        m=METHODS[col]
                        rec[m].append(measure(sites[col],sites[base],planes,holes,heat[m]))
    output={}
    for m,data in rec.items():
        values=np.array(data)
        assert values.shape==(2019,8,6) and np.isfinite(values).all() and int(heat[m].sum())==16152
        result={}
        for k,name in enumerate(('original_score_pctl','distance_pctl','distance','legal','ring','attains_max_distance')):
            a=values[:,:,k]
            result[name]=dict(p10_p50_p90=np.percentile(a,[10,50,90]).tolist(),
                              mean=float(a.mean()),mean_by_slot=a.mean(0).tolist())
        if m.endswith('cap8'): assert result['attains_max_distance']['mean']==1
        result['heat']=heat[m].reshape(37,37).tolist()
        output[m]=result
    obj=dict(winners=output,counts={m:c.tolist() for m,c in zip(METHODS,counts,strict=True)})
    with (P/f'choices-{s}.json').open('x') as handle:json.dump(obj,handle,allow_nan=False,sort_keys=True)
    print('Verified score and geometry percentiles',s,len(rec)*2019*8,flush=True)
