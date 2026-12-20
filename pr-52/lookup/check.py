"""Recompute the decision from public aggregate tables, without credentials or model access."""
from collections import Counter
from pathlib import Path
import csv,hashlib,json,math,re
import numpy as np
P=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions must be enabled")
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):
    with (P/(name+".csv")).open(newline="") as f:
        return list(csv.DictReader(f))
def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1.e-9,rel_tol=1.e-10),(x,y)

def audit():
    study=json.loads((P/"study.json").read_text())
    assert study["settings"]["order"]==["42A","42B","43B","43A"]
    runs=read("runs")
    names=["soft_rank72","soft_full64","soft_skip64","soft_native72","matched64","matched72","grid64","grid72"]
    assert len(runs)==len({r["run"] for r in runs})==len({r["receipt"] for r in runs})==14
    order=["42LP","43LP","42LA","42LB","43LB","43LA"]+[str(s)+"L"+str(i) for s in (42,43) for i in range(4)]
    assert [r["seed"]+r["role"] for r in runs]==order
    assert {r["commit"] for r in runs}=={study["commit"]}
    assert {r["lock"] for r in runs}=={study["sources"]["uv_lock_sha256"]}
    for name in ("packages","pack"):assert len({r[name] for r in runs})==1
    for r in runs:
        assert all(re.fullmatch("[0-9a-f]{64}",r[k]) for k in ("lock","probe","pack","reference","plan","receipt","packages"))
        assert int(r["history_rows"])>=1 and int(r["wall_s"])>0
        for key in ("reference","probe"):
            assert r[key]==runs[int(r["seed"])-42][key]
            assert runs[0][key]!=runs[1][key]
    timing=read("timing")
    blocks=read("blocks")
    draws=np.random.default_rng(42).integers(16,size=(20000,16))
    assert len(timing)==32 and len(blocks)==512
    assert [(r["session"],r["method"]) for r in timing]==[(s,m) for s in study["settings"]["order"] for m in names]
    for r in timing:
        part=[x for x in blocks if x["session"]==r["session"] and x["method"]==r["method"]]
        assert [int(x["block"]) for x in part]==list(range(1,17))
        assert [int(x["rank"]) for x in part]==list(range(4))*4
        def arr(k):return np.array([float(x[k]) for x in part])
        delta=arr("dense_ms")-arr("lookup_ms")
        wins=int(np.sum(delta>0))
        assert wins==int(r["wins"])
        assert int(r["sensitivity_wins"])==int(np.sum(arr("dense_no_first_ms")>arr("lookup_no_first_ms")))
        low,high=np.quantile(np.median(delta[draws],axis=1),[.025,.975])
        for k,x in (("block_delta_ms",np.median(delta)),("lower_ms",low),("upper_ms",high)):close(r[k],x)
        for suffix,field in (("p50","saving_pct"),("p95","tail_saving_pct")):
            a,b=(float(r[t+"_"+suffix+"_ms"]) for t in ("dense","lookup"))
            assert a>0 and b>0
            close(r[field],100*(1-b/a))
            if suffix=="p50":
                close(r["delta_ms"],a-b)
                assert int(r["met"])==int(20*b<=19*a+1e-9 and wins>=13)
    counts={m:sum(int(r["met"]) for r in timing if r["method"]==m) for m in names}
    assert study["passed_sessions"]==counts
    print("Verified 32 cells and 512 paired blocks.",sum(x==4 for x in counts.values()),"policies passed all sessions")
    controls=read("controls")
    assert len(controls)==128
    assert len({tuple(r[k] for k in ("projection","session","method","control")) for r in controls})==128
    for r in controls:
        side=r["projection"]
        assert side in ("dense","lookup") and r["method"] in names[:4] and r["control"] in names[4:]
        def get(m):
            row,=[x for x in timing if x["session"]==r["session"] and x["method"]==m]
            return float(row[side+"_p50_ms"]),np.array([float(b[side+"_ms"]) for b in blocks if b["session"]==r["session"] and b["method"]==m])
        a,b=get(r["method"])
        c,d=get(r["control"])
        close(a,r["candidate_ms"]);close(c,r["control_ms"])
        close(a/c,r["ratio"]);close(a-.95*c,r["ms_to_95pct"])
        assert int((b<d).sum())==int(r["wins"])
    profiles=read("profiles")
    assert len({r["xplane_sha256"] for r in profiles})==len({r["trace_sha256"] for r in profiles})==len(profiles)==32
    for j in runs[6:]:
        plane=[p for p in profiles if p["run"]==j["run"]]
        assert [int(p["rank"]) for p in plane]==list(range(4))
        project,run_id=j["run"].split("/runs/")
        assert j["artifact"]==project+"/artifacts/xprof-profile/xprof-"+run_id+"/v0"
        for rank,q in enumerate(plane):
            s=int(q["seed"]);i=int(q["role"][1])
            assert (q["seed"],q["role"],q["xprof_artifact"])==(j["seed"],j["role"],j["artifact"])
            assert q["method"]==names[4*(i//2)+(rank+s-42)%4] and q["variant"]==("mask","both")[(rank+s+i)%2]
            assert int(q["active"])==5 and 0<int(q["min_step_events"])<=int(q["device_events"])<=int(q["events"])<1e6
            assert int(q["xplane_bytes"])>0 and 0<float(q["duty_cycle_pct"])<=100
            assert 0<float(q["peak_hbm_gib"])<=float(q["hbm_capacity_gib"])
    assert len(study["images"])==16 and all(sha(P/key)==value for key,value in study["images"].items())
    assert all(n==2 for n in Counter((r["seed"],r["method"],r["rank"]) for r in profiles).values())
    print("Verified matched controls, trace assignments and original W&B media.")
    sums=P/"SHA256SUMS"
    if sums.is_file():
        rows=[line.split("  ") for line in sums.read_text().splitlines()]
        assert len({name for _,name in rows})==len(rows)
        assert all(re.fullmatch(r"[A-Za-z0-9_.-]+",f) and not (P/f).is_symlink() and sha(P/f)==h for h,f in rows)
        print("Verified all",len(rows),"payload checksums.")

if __name__=="__main__":
    audit()
