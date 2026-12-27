"""Summarize verified XProf measurements. This never opens predictions or prompts."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median
import os,sys,math
from export74 import BASE, PIN, TAGS, guard, checked_json, digest
from post_public import publish

FIELDS=("marker_ms","event_coverage_pct","duty_cycle_pct","mxu_utilization_pct","roofline_efficiency_pct",
        "measured_gflops","hbm_gib_s","hbm_flop_per_byte","peak_gflops","peak_hbm_gib_s",
        "program_compute_pct","peak_hbm_gib")


def scalar(value):
    guard(value is None or type(value) in (int,float) and math.isfinite(value) and value>=0)
    return None if value is None else round(value,5)


def extract(row):
    x=row["counters"]
    d=dict(marker_ms=row["timing"]["marker_p50_ms"],event_coverage_pct=row["event_coverage_pct"],
           duty_cycle_pct=x["duty_cycle_pct"],mxu_utilization_pct=x["mxu_utilization_pct"],
           roofline_efficiency_pct=x["roofline_efficiency_pct"],
           peak_hbm_gib=(x.get("memory") or {}).get("peak_hbm_gib"))
    d.update(x["roofline"] or {})
    return [scalar(d.get(key)) for key in FIELDS]


def result():
    directory=BASE/"public"/"xprof"
    source=directory/"crossed-profiles.json"
    data=checked_json(source)
    guard(data["frozen_registration"]==PIN and data["total_active"]==80 and
          data["exact_checks"]==128 and data["native_event_limit_lines"]==0 and
          data["training_updates"]==0 and len(data["ranks"])==16)
    public=dict(study="PR84 historical K72 crossed donor scalar generation",schema="donor-profile-numeric-v1",
                active_markers=80,exact_repetitions=128,programs=4,training_updates=0,
                association_warnings=data["association_warnings"],capture_seconds=data["capture_wall_s"],
                discarded_level_2_wall_s=data["excluded_attempts"][0]["elapsed_s"],
                source_sha256=digest(source),fits={})
    metrics={"profile/active":80,"profile/parity":128,"profile/captures":16,
             "profile/excluded":1,"profile/host_association_warnings":data["association_warnings"],
             "profile/updates":0,"profile/wall_s":data["capture_wall_s"]}
    for tag in TAGS:
        subset=[r for r in data["ranks"] if r["tag"]==tag]
        guard([r["rank"] for r in subset]==list(range(4)))
        label=tag[-1]+tag[:2]
        rows=[extract(r) for r in subset]
        for x in rows:
            guard(x[0]>0 and 0<x[1]<=100)
        events=[r["timing"]["events"] for r in subset]
        guard(all(0<n<1000000 for n in events))
        combined={k:None if None in z else scalar(median(z)) for k,z in zip(FIELDS,zip(*rows),strict=True)}
        public["fits"][label]=dict(median=combined,rank_marker_ms=[v[0] for v in rows],
             rank_event_coverage_pct=[v[1] for v in rows],events=events)
        for k,v in combined.items():
            if v is not None:
                metrics["profile_"+label+"/"+k]=v
        # Emit only fixed numeric aggregates, excluding trace objects or sample text.
        print("FIT",label," ".join("NA" if combined[k] is None else str(combined[k]) for k in FIELDS),
              "range",min(r[0] for r in rows),max(r[0] for r in rows),"events",min(events),max(events))
    out=directory/"timing-summary.json"
    blob=(json.dumps(public,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if out.exists():
        guard(out.read_bytes()==blob)
    else:
        with out.open("xb") as f:f.write(blob)
    print("AGGREGATE",digest(out),digest(source),public["association_warnings"],public["capture_seconds"],
          len(metrics),flush=True)
    if sys.argv[1:]==["--publish"]:
        publish("profile","sw74xp68174c40","K72 · crossed donor XProf","frozen-profile",directory,
            [source.name,out.name],"textaware-74-crossed-generation","xprof-profile",metrics,
            "historical-unc","Reviewed numeric XProf and Kineto summaries. Raw traces remain private.",
            dict(registration=PIN,decoder="scalar",condition="wrong_swapped",budget=72,warmup=3,
                 active=5,host_level=0,annotations_only=True,workload="sequential rank capture"))


if __name__=="__main__":
    os.umask(0o077)
    guard(sys.argv[1:] in ([],["--publish"]))
    result()
