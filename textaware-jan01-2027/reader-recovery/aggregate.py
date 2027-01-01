"""Aggregate two reader-only fits. Run from the private study's report subdirectory."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median

root=Path("..")
out=Path(".")
def read(p):
    return json.loads(p.read_bytes())

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False)

def h(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()

def stage_seconds(job):
    lines=(root/(job+".log")).read_bytes().decode(errors="replace").splitlines()
    dates=[datetime.strptime(s,"%a %b %d %H:%M:%S UTC %Y").replace(tzinfo=timezone.utc)
           for s in lines if re.fullmatch(r'[A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ \d\d:\d\d:\d\d UTC \d{4}',s)]
    assert len(dates)==2 and dates[0]<dates[1],job
    assert int((root/(job+".exit")).read_text())==0
    return dates[0].timestamp(),(dates[1]-dates[0]).total_seconds()

checks=(1,2,32,64,96,128)
data=dict(schema="reader-only-b-v1",resolution=[154,518],K=72,grid=37,nms_distance=2,maps=4,
          training="RefCOCO fit",hardware="4 x TPU v6e",dtype="BF16 compute, FP32 masters",
          trainable_tensor_count=120, updates=128, microsteps=8192, valid_directions_per_reader=32768,
          microbatch=4,accumulation=64,clip=1,selector_updates=0,scientific_scoring=False,
          seeds={},source_revision=(root/"pinned.revision").read_text().strip(),
          source_digest=(root/"pinned.code").read_text().strip(),samples={})
telemetry=[]
with (root/"telemetry.jsonl").open() as file:
    for s in file:
        obj=json.loads(s)
        if not obj["job"].startswith("fit-"):
            continue
        m=obj["metrics"]
        timestamp=datetime.fromisoformat(obj["timestamp"]).timestamp()
        for chip in range(4):
            mem=next((r for r in m.get("hbm_usage",[]) if r["device_id"]==chip),None)
            duty=next((r for r in m.get("duty_cycle_percent",[]) if r["device_id"]==chip),{})
            util=next((r for r in m.get("tensorcore_utilization",[]) if r["core_id"]==chip),{})
            if mem:
                telemetry.append((obj["job"],timestamp,chip,mem["memory_usage"]/2**30,
                                  mem["total_memory"]/2**30,duty.get("duty_cycle_pct"),util.get("utilization")))
telemetry.sort()
seen=set()
starts={}
for seed in [42,43]:
    folder=root/"readers"/f"seed-{seed}"
    token=read(folder/"tokens.json")
    assert token["directions"]==token["suffix_checks"]==93434
    records=[read(folder/k) for k in ("smoke.json","cold-1.json","cold-128.json")]
    latest=read(folder/"latest.json")
    steps=read(folder/"journal.json")
    assert len(steps)==latest["update"]==128
    assert h(steps)==latest["journal"]
    assert all(i==v["update"] and all(isfinite(x) for x in v.values()) for i,v in enumerate(steps,1))
    assert steps[0]["projector_grad_after_clip"]==0 and all(steps[i-1]["projector_grad_after_clip"]>0 for i in checks[1:])
    assert all(v["parity"] and v["scalar_checks"]==6 and v["frozen_ok"] and
               v["selector_updates"]==0 and v["trainables"]==120 and v["workers"]==4 and
               not v["scientific_release"] for v in records)
    assert [v["reader_update"] for v in records]==[0,1,128]
    for field in ("policy","code","frozen_hash","site_commitment","initial"):
        assert len(set(v[field] for v in records))==1
    assert records[0]["gradients_ok"]
    assert records[-1]["checkpoint"]==latest["sha256"]
    assert latest["sha256"] not in seen
    seen.add(latest["sha256"])
    jobs=[f"fit-{seed}-0-1-1",f"fit-{seed}-1-128-1",f"cold-{seed}-1-1-1",f"cold-{seed}-128-128-1",
          f"smoke-{seed}-0-1-2"]
    elapsed={}
    for j in jobs:
        starts[j],elapsed[j]=stage_seconds(j)
    secs=sum(row["seconds"] for row in steps)
    loss=[r["loss"] for r in steps]
    norms=[r["grad_norm"] for r in steps]
    head=records[-1]
    measurement=dict(checkpoint=latest["sha256"],journal=latest["journal"],selector_fingerprint=head["frozen_hash"],
          site_commitment=head["site_commitment"],initial=head["initial"],policy=head["policy"],
          checks=[dict(update=v["reader_update"],valid=v["valid"],parity=v["scalar_checks"],
                       frozen=v["frozen_ok"],checkpoint=v["checkpoint"]) for v in records],
          tokens=token,first_ce=loss[0],last_ce=loss[-1],first8=mean(loss[:8]),last8=mean(loss[-8:]),
          clip_count=sum(v>1 for v in norms),median_norm=median(norms),max_norm=max(norms),
          median_step_s=median(v["seconds"] for v in steps),step_s=secs,steps_per_sec=128/secs,
          examples_per_s=32768/secs,fit_wall_s=sum(elapsed[j] for j in jobs[:2]),
          cold_wall_s=sum(elapsed[j] for j in jobs[2:4]),wall_with_smoke_s=sum(elapsed.values()),
          wall_stages=elapsed,projector_after_clip={i:steps[i-1]["projector_grad_after_clip"] for i in checks})
    data["seeds"][str(seed)]=measurement
    print(seed,{k:round(x,6) for k,x in measurement.items() if isinstance(x,(float,int))})
    print("elapsed",elapsed)
    for step in steps:
        assert not step.get("seed")
        step["seed"]=seed
    if seed==42:
        allrows=steps
    else:
        allrows.extend(steps)
    # Count full fit launches, including initialization and shutdown. Do not
    # turn a missing measurement or absent per-chip sample into a zero.
    per_chip=[]
    for chip in range(4):
        vals=[row for row in telemetry if row[0] in jobs[:2] and row[2]==chip and
              starts[row[0]]<=row[1]<=starts[row[0]]+elapsed[row[0]]+1]
        assert vals
        def stat(pos,func):
            v=[row[pos] for row in vals if row[pos] is not None]
            return func(v) if v else None
        per_chip.append(dict(chip=chip,n=len(vals),max_GiB=stat(3,max),median_GiB=stat(3,median),
                             total_GiB=stat(4,max),median_duty=stat(5,median),median_tensorcore=stat(6,median)))
    data["samples"][str(seed)]=per_chip
    print("telemetry",[[d['n'],round(d["max_GiB"],2),d["median_duty"],d["median_tensorcore"]] for d in per_chip])

with (out/"fit-metrics.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=["seed","update","loss","lr","grad_norm","projector_grad_after_clip","seconds"])
    w.writeheader()
    w.writerows(allrows)
with (out/"device-samples.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["seed","start_update","elapsed_s","chip","HBM_GiB","total_GiB","duty_pct","tensorcore_pct"])
    for job,time,chip,memory,capacity,duty,util in telemetry:
        _,seed,start,*_=job.split("-")
        if job in starts and starts[job]<=time<=starts[job]+data["seeds"][seed]["wall_stages"][job]+1:
            w.writerow([seed,start,round(time-starts[job],4),chip,round(memory,5),round(capacity,5),duty,util])
(out/"summary.json").write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")
