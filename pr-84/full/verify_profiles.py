"""Convert sealed historical #74 profiles to numeric aggregates on the CPU.

Never publish raw traces, literal captions, paths, individual generated values,
operation names, prompts, HLO strings or wall timestamps. No profiling or scoring.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from statistics import median
import re
import sys
from tempfile import TemporaryDirectory

from tools import report_refcoco_decoder_profiles as prof
from tools import report_refcoco_profiles as old
from tools import textaware_profile_figures as figs
from tracking74 import BASE, TAGS, PIN, SMOKE, INPUT, REV, digest, fp, guard, checked_json

ROOT=BASE/"xprof2"
PROGRAM="68174c40805b992f5488b7099155395846b0aa0f638f4c66fd72b8182af111c6"
CHECKPOINTS={
    "42-B":"8b24f0e5117fc93ff426f649f10ea8352312c699de26962da65b580fb3f90f09",
    "42-D":"52c180eca7fbb4ff33b9bb65372d00fb6376394bafbf3fb49255f386c5c95ab5",
    "43-D":"1639ff39699e40d8c38b3dd06f8d04714347d4213916a613f68e4f33b22485fa",
    "43-B":"cbfb0599002c71ab854eb08d503e29b5d50816ce8269d00413ac6b72871d9a23"}
LOSS=re.compile(r"max(?:imum)?(?: number of)? events|event limit|too many trace events|truncat(?:ed|ing) trace|"
                r"trace (?:was )?truncated|dropped [1-9][0-9,]* (?:trace )?events|"
                r"1,?000,?000 (?:trace )?events",re.I)


def check_capture(tag):
    guard(tag in TAGS)
    folder=ROOT/tag
    meta=checked_json(folder/"registration.json")
    ref,ref_sha=old._read(folder/"capture.json")
    guard(meta==dict(schema="donor74-scalar-profile-v1",tag=tag,condition="wrong_swapped",
                     source=INPUT,smoke=SMOKE,study=PIN,profile_code=PROGRAM,checkpoint=CHECKPOINTS[tag],
                     host_tracer_level=0,annotations_only=True,world_size=4,phase="decode",decoder="scalar",
                     max_new_tokens=24,budget=72,warmup=3,active=5,recipients_per_step=1))
    guard(all(ref[k]==v for k,v in meta.items()) and fp(meta)==ref["registration_sha256"] and
          ref["active_markers"]==20 and ref["exact_checks"]==32 and
          len(ref["ranks"])==len(ref["timing"])==4,"Wrong capture or incomplete parity")
    for i in range(4):
        owner=checked_json(folder/"turn-000000"/f"block-{i}.done")
        guard(owner==dict(plan=fp(meta),rank=i,block=i,ok=True),"Missing rank handoff")
        parity=checked_json(folder/f"rank-{i}"/"agreement.json")
        guard(parity==dict(rank=i,registration=fp(meta),exact=8),"Parity failure")
    return ref,ref_sha


def one(tag,rank):
    ref,ref_sha=check_capture(tag)
    guard(type(rank) is int and 0<=rank<4)
    source=ref["ranks"][rank]
    guard(source["rank"]==rank==ref["timing"][rank]["rank"])
    folder=ROOT/tag/f"rank-{rank}"
    name,plane=figs._read(folder,"*.xplane.pb")
    guard(name.endswith(f"_{rank}.xplane.pb") and prof.sha256(plane).hexdigest()==source["xplane_sha256"])
    with TemporaryDirectory(dir=BASE) as tmp:
        counters=prof._counters(*prof._convert(plane,name,Path(tmp)))
    del plane
    _,trace=figs._read(folder,"*.trace.json")
    guard(prof.sha256(trace).hexdigest()==source["trace_sha256"])
    annotations=prof._check_filter(trace)
    guard(annotations>=5)
    timing=old._timing(trace,tag,rank,ref["timing"][rank])
    del trace
    guard(0<timing["events"]<1000000 and len(timing["marker_duration_ps"])==5 and
          all(0<a<=b for a,b in zip(timing["tpu_event_union_ps"],timing["marker_duration_ps"],strict=True)))
    coverage=100*sum(timing["tpu_event_union_ps"])/sum(timing["marker_duration_ps"])
    stats=dict(tag=tag,rank=rank,checkpoint=CHECKPOINTS[tag],capture_sha256=ref_sha,
               xplane_sha256=source["xplane_sha256"],trace_sha256=source["trace_sha256"],
               annotations=annotations,timing=timing,event_coverage_pct=coverage,counters=counters)
    dest=BASE/"converted"
    dest.mkdir(mode=0o700,exist_ok=True)
    p=dest/f"{tag}-{rank}.json"
    b=(json.dumps(stats,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()
    if p.exists():
        guard(p.read_bytes()==b,"Changed conversion")
    else:
        with p.open("xb") as f:
            f.write(b)
    print("ACCEPTED",tag,rank,"events",timing["events"],"marker_p50_ms",round(timing["marker_p50_ms"],2),
          "coverage_pct",round(coverage,3),"memory",counters["memory_status"],"program",bool(counters["roofline"]),
          "sha256",digest(p),flush=True)


def collect():
    rc,elapsed=map(int,(BASE/"xprof2.status").read_text().split())
    guard(rc==0 and elapsed>0 and digest(BASE/"profile_crossed_l0.py")==PROGRAM,"Nonzero profile exit")
    log=(BASE/"xprof2.log").read_text(errors="replace")
    guard(not LOSS.search(log) and "PROFILE_SET_OK "+PIN in log and
          not re.search("Traceback .most recent|profiler teardown error|failed to start profiler",log,re.I),
          "Rejected log")
    failures=(BASE/"xprof1.log").read_text(errors="replace")
    excluded=bool(LOSS.search(failures))
    guard(excluded,"Unconfirmed exclusion")
    folder=BASE/"converted"
    rows=[]
    for tag in TAGS:
        ref,ref_sha=check_capture(tag)
        guard("XPROF_CHECKED "+tag+" "+ref_sha in log,"Missing seal in log")
        for rank in range(4):
            path=folder/f"{tag}-{rank}.json"
            r=checked_json(path)
            guard(r["tag"]==tag and r["rank"]==rank and r["capture_sha256"]==ref_sha and
                  r["checkpoint"]==CHECKPOINTS[tag] and r["annotations"]>=5 and
                  0<r["timing"]["events"]<1000000 and r["timing"]["marker_p50_ms"]>0)
            for label,pattern in (("xplane_sha256","*.xplane.pb"),("trace_sha256","*.trace.json")):
                f,=(ROOT/tag/f"rank-{rank}").rglob(pattern)
                guard(digest(f)==r[label]==ref["ranks"][rank][label],"Changed profile")
            rows.append(r)
    for field in ("xplane_sha256","trace_sha256"):
        guard(len({x[field] for x in rows})==16,"Duplicate capture")
    return dict(schema="refcoco-74-profile-aggregates-v1",tested_revision=REV,input_sha256=INPUT,
                frozen_registration=PIN,smoke_seal=SMOKE,profile_script_sha256=PROGRAM,
                stage="scalar generation at paired recipient sites with donor pixels and donor prefix",
                marker_definition="Unpadded generation including box decoding and synchronization. Media already prepared.",
                observational_only=True,training_updates=0,refclef_examples=0,host_tracer_level=0,
                annotations_only=True,warmup_per_rank=3,active_per_rank=5,total_active=80,
                exact_checks=128,capture_wall_s=elapsed,registry_source=digest(BASE/"xprof2.log"),
                native_event_limit_lines=0,association_warnings=len(re.findall("failed to recover relationship",log,re.I)),
                excluded_attempts=[dict(host_tracer_level=2,reason="native one-million-event warning",
                    warning_lines=len([s for s in failures.splitlines() if LOSS.search(s)]),
                    exit_code=int((BASE/"xprof1.status").read_text().split()[0]),
                    elapsed_s=int((BASE/"xprof1.status").read_text().split()[1]))],ranks=rows)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==3:
        one(sys.argv[1],int(sys.argv[2]))
    else:
        data=collect()
        output=BASE/"public"/"xprof"
        output.mkdir(mode=0o700,parents=True,exist_ok=True)
        path=output/"crossed-profiles.json"
        with path.open("x") as f:
            json.dump(data,f,sort_keys=True,allow_nan=False,indent=2)
            f.write("\n")
        print("AUDITED",data["total_active"],data["exact_checks"],data["association_warnings"],digest(path))
