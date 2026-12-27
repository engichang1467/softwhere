"""Estimate a single four-chip #74 replay from a verified frozen timing sample.

No model or private inputs are needed. Report planning sensitivities, never a
confidence interval. All arithmetic is in seconds until the final presentation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

TAGS = ("42-B","42-D","43-D","43-B")
SOURCE = "23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd"
SCHEDULE = "f9048f526540d5c1527b9ad45c051ebf54f2ee734b66dfa2de1678bdcda53dd5"
TIMING_CODE = "adc68f2e9ee9bc4ad615e272506f0e9e7fd7a11ef01cc571364d5c39634adc55"
# Measured on the same host with a full-size synthetic archive. This portion
# excludes historical input revalidation, measured directly by check_probe.
CPU_ANALYSIS = 18.49


def require(ok, name):
    if not ok:
        raise ValueError(name)


def number(x, zero=False):
    return type(x) in (int,float) and math.isfinite(x) and (x>=0 if zero else x>0)


def weighted(batches, weights):
    return math.fsum(t*w for t,w in zip(batches,weights,strict=True))


def per_fit(fit,schedule,tag):
    rs=fit["rounds"]
    require([r["n"] for r in rs]==schedule["sample"]==[0,51,98,155,205,227,274,312,322],"Sample")
    require(schedule["weights"]==[1,51,52,52,52,52,52,5,11],"Weights")
    require([r["active"] for r in rs]==[4]*7+[3,1],"Active ranks")
    require([r["pairs"] for r in rs]==[16]*7+[12,2],"Panel exposure")
    require(number(fit["restore_s"]) and number(fit["release_s"]),"Restore/release")
    for r in rs:
        require(all(number(r[k]) for k in ("wall_s","max_score_s","max_commit_s","disk_bytes"))
                and r["wall_s"]>=r["max_commit_s"]>=r["max_score_s"],"Timing order")
    sample=[r["wall_s"] for r in rs]
    first,*rest=sample
    interior=rest[:6]
    multi,half=rest[6:]
    occupied=weighted(sample,schedule["weights"])
    tail=5*multi+11*half
    inner=occupied-first-tail
    require(math.isclose(inner,51*interior[0]+52*sum(interior[1:])),"Interior")
    # Boundary sensitivity keeps all four cold starts and both tail samples.
    return dict(restore_release_s=fit["restore_s"]+fit["release_s"],
                observed_rounds_s=sum(sample), first_s=first, interior_s=inner,
                interior_mean_s=inner/311, interior_median_s=median(interior),
                interior_min_s=min(interior),interior_max_s=max(interior),
                tail_s=tail, pass_s=occupied,
                fastest_s=first+311*min(interior)+tail,
                slowest_s=first+311*max(interior)+tail,
                # Change the unsampled boundary cost in both directions by
                # replacing the whole tail with 10.5 steady-state rounds.
                tail_alternative_s=first+inner+10.5*inner/311,
                work_mix_s={k:v*occupied for k,v in schedule["fits"][tag]["work_ratios"].items()},
                batch_bytes=sum(r["disk_bytes"] for r in rs))


def forecast(schedule,m):
    require(m["protocol"]=="frozen-timing-only-v1" and m["commit"]==SOURCE and
            m["source_sha256"]==TIMING_CODE,"Study")
    require(m["training_updates"]==0 and m["fresh_panel_scored"] is False and
            m["full_replay_launched"] is False and m["calibrated_on_historical_data_only"] is True,
            "Wrong scope")
    require(set(m["fits"])==set(TAGS)==set(schedule["fits"]),"Fits")
    require(all(number(m[k]) for k in ("elapsed_s","longest_process_s","setup_s","recheck_s",
                                         "inspection_s","cpu_rebind_s")),"Invalid duration")
    require(m["longest_process_s"]<=m["elapsed_s"]+1,"Impossible shell duration")
    cells={tag:per_fit(m["fits"][tag],schedule,tag) for tag in TAGS}
    def add(key):
        return math.fsum(cell[key] for cell in cells.values())
    # Shell elapsed already includes setup, restore, release, input revalidation,
    # final receipt scan, process initialization and shutdown. Subtract sample
    # rounds and the scan, then add their full equivalents exactly once.
    fixed=m["elapsed_s"]-add("observed_rounds_s")-m["inspection_s"]
    overhead=fixed-add("restore_release_s")-m["setup_s"]-m["recheck_s"]
    require(fixed>0 and overhead>=-2,"Clock accounting mismatch")
    ratio=schedule["full"]["directed"]/schedule["probe"]["directed"]
    seal=ratio*m["inspection_s"]
    cpu=m["cpu_rebind_s"]+CPU_ANALYSIS
    other=fixed+seal+cpu
    full=add("pass_s")+other
    # One restart on this host plus time to verify a backup. The one-hour
    # restart allowance exceeds the measured startup plus an entire cold round.
    restart=max(3600,fixed+seal+add("first_s")+max(x["first_s"] for x in cells.values()))
    backup=3600
    reserve=1.15*(full+restart)+backup
    return dict(schema="frozen-replay-duration-v1",commit=SOURCE,unit="seconds",
                status="projection_only",training_updates=0,full_run_started=False,
                observed_s=m["elapsed_s"],observed_rounds_s=add("observed_rounds_s"),
                fixed_s=fixed,fixed_residual_s=overhead,restores_and_releases_s=add("restore_release_s"),
                input_bind_s=m["setup_s"],final_recheck_s=m["recheck_s"],
                receipt_check_s=seal,receipt_scaling=ratio,
                separate_cpu_report_s=cpu,synthetic_cpu_component_s=CPU_ANALYSIS,
                estimated_receipt_bytes=round(add("batch_bytes")*ratio),
                projected_rounds_s=add("pass_s"),end_to_end_s=full,
                baseline_vm_chip_hours=4*full/3600,planning_window_chip_hours=4*reserve/3600,
                scoring_round_chip_hours=4*add("pass_s")/3600,
                fastest_interior_s=add("fastest_s")+other,slowest_interior_s=add("slowest_s")+other,
                alternate_tail_s=add("tail_alternative_s")+other,
                alternative_work_mix_s={w:other+math.fsum(c["work_mix_s"][w] for c in cells.values())
                                        for w in ("0.04","0.06","0.09")},
                contingency_fraction=.15,restart_allowance_s=restart,backup_allowance_s=backup,
                planning_window_s=reserve,stress_window_s=1.15*(add("slowest_s")+other+restart)+backup,
                fits=cells)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("schedule","measurement","output"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--measurement-sha256",required=True)
    a=p.parse_args()
    data=a.schedule.read_bytes()
    measures=a.measurement.read_bytes()
    require(hashlib.sha256(data).hexdigest()==SCHEDULE,"Workload fingerprint")
    require(hashlib.sha256(measures).hexdigest()==a.measurement_sha256,"Timing fingerprint")
    result=forecast(json.loads(data),json.loads(measures))
    result.update(schedule_sha256=SCHEDULE, measurement_sha256=a.measurement_sha256)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("Planned wall hours",round(result["end_to_end_s"]/3600,3),
          "padded window",round(result["planning_window_s"]/3600,3))


if __name__=="__main__":
    main()
