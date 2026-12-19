"""Check PR 47 using only the published summaries. Run unoptimized with Python 3.12+."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

if not __debug__:
    raise RuntimeError("Assertions required")
ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def rows(name):
    with (ROOT / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def eq(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-9,rel_tol=1e-11), (x,y)


def integrity():
    checksum = (ROOT/"SHA256SUMS").read_text().splitlines()
    sums = dict(line.split("  ", 1)[::-1] for line in checksum)
    assert len(checksum)==len(sums)
    for name, expected in sums.items():
        assert Path(name).name==name and not name.startswith(".")
        p=ROOT/name
        assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==expected, name
    assert sum(name.endswith(".png") for name in sums)==40
    assert {"quality.json","measurements.json","telemetry.json","groups.json","verify_release.py",
            "softwhere-pr47.pdf","profiles.csv","blocks.csv","intervals.csv","spatial.json"} <= sums.keys()
    print(len(checksum),"file checksums match")


def check_estimates(p):
    vals={k:v[0] for k,v in p["percent"].items()}
    assert len(vals)==8 and len(p["delta_pp"])==17
    for k,v in p["delta_pp"].items():
        if k=="interaction":
            actual=(vals["soft_cap8"]-vals["matched_cap8"])-(vals["soft_gap8"]-vals["matched_gap8"])
        else:
            a,b=k.split("-")
            actual=vals[a]-vals[b]
        eq(actual,v[0])
        assert v[1]<=v[2]


def check_quality(study,seed):
    assert study["clusters"]["units"]==2010 and study["images"]==2019
    assert sum(r["seed"]==seed for r in rows("intervals"))==300
    for role in ("score","single"):
        d=study[role]
        for probe in ("shared","dense"):
            check_estimates(d[probe])
        for scope in ("eligible","crowded"):
            c=d["components"][scope]
            assert (c["images"],c["components"])==((810,8489) if scope=="crowded" else (1356,10615))
            for measure in ("any_hit","two_hits"):
                result=c[measure]
                check_estimates(result)
                for method,change in result["turnover"].items():
                    eq(100*(change["gained"]-change["lost"])/c["components"],
                       result["delta_pp"][method+"_cap8-"+method+"_gap8"][0])
        for name,m in d["geometry"]["replacements"].items():
            assert sum(m["allowance"])==m["images"]==2019
            assert m["binding"]==m["changed_sets"]<=m["changed_sites"]<=m["changed_slots"]
            assert sum(m["admitted_rings"])==sum(m["displaced_rings"])==m["changed_sites"]
            assert m["admitted_rings"][0]==0
            for i in range(19):
                assert (m["admitted_rings"][i]-m["displaced_rings"][i] ==
                        m["capped"]["rings"][i]-m["unrestricted"]["rings"][i])
    q=study["score"]
    checks=study["checks"]
    d=q["shared"]["delta_pp"]
    assert checks["retains_gap"]==(d["soft_cap8-soft_gap8"][1]>=-.5)
    assert checks["improves_native"]==(d["soft_cap8-soft_native"][1]>0)
    assert checks["improves_random"]==(d["soft_cap8-random_d2"][1]>0)
    for m in ("matched_native","matched_gap8","matched_cap8","grid"):
        key="soft_cap8-"+m
        assert checks["quality_"+m]==(d[key][1]>.5)
        for r in ("same","rotate"):
            assert checks[r+"_"+m]==study[r]["latency"][key]["screen"]
    for scope in ("eligible","crowded"):
        recall=q["components"][scope]["any_hit"]["delta_pp"]
        assert checks[scope+"_native"]==(recall["soft_cap8-soft_native"][1]>=-.5)
        assert checks[scope+"_recovery"]==(recall["soft_cap8-soft_gap8"][1]>0)
    assert checks["all_pass"]==all(v for k,v in checks.items() if k!="all_pass")
    for name,w in read("spatial")[seed].items():
        measured=q["geometry"]["replacements"][name]
        for field,label in (("removed","removed"),("gap8","unrestricted"),("cap8","capped")):
            grid=w["heat"][field]
            assert len(grid)==37 and all(len(row)==37 for row in grid)
            ring=[0]*19
            for i,row in enumerate(grid):
                for j,value in enumerate(row):
                    ring[min(i,j,36-i,36-j)]+=value
            assert sum(ring)==2019*8 and ring==measured[label]["rings"]
        for scope,records in w["components"].items():
            totals=records["all"]
            assert totals["n"]==q["components"][scope]["components"]
            for field,x in totals.items():
                assert x==sum(records[k][field] for k in ("0","1","2","3+"))
            feas=read("feasibility")[seed][name][scope]
            tri=feas["three_way"]
            assert len(tri)==8 and sum(tri)==totals["n"]
            for bit,arm in enumerate(("native","gap8","cap8")):
                assert sum(n for i,n in enumerate(tri) if i&(1<<bit))==totals[arm]
            assert tri[4]==totals["new_gain"]
            assert tri[1]+tri[5]==feas["all_losses"]==totals["lost_from_native"]
            assert tri[5]==feas["restored"]==totals["restored"]
            assert feas["restored"]<=feas["available_on_binding"]<=feas["binding_losses"]<=feas["all_losses"]
            assert feas["available"]==sum(feas["feasible_histogram"][1:])
            assert feas["all_losses"]==sum(feas["feasible_histogram"])
            assert feas["all_losses"]==sum(feas[k] for k in ("no_alternate","blocked_d2","blocked_cap","available"))
            steps=feas["steps"]
            assert steps["unavailable"]==steps["alive"][0]==feas["all_losses"]-feas["available"]
            assert steps["open_last"]+steps["closed_early"]+steps["restored"]==feas["available"]
            assert steps["open_last_binding"]<=steps["open_last"]
            assert steps["restored"]==feas["restored"]
            assert steps["ties_among_misses"]<=feas["available"]-feas["restored"]
            assert sum(steps["alive"])==feas["all_losses"]
            assert totals["restored"]+totals["still_missing"]==totals["lost_from_native"]
            assert totals["cap8"]-totals["gap8"]==totals["cap_gained"]-totals["cap_lost"]
            for arm in ("native","gap8","cap8"):
                eq(totals[arm]*100/totals["n"],q["components"][scope]["any_hit"]["percent"][name+"_"+arm][0])


def check_timing(study,seed):
    raw=[v for v in rows("blocks") if v["seed"]==seed]
    assert len(raw)==2*32*8 and study["rotated_blocks"]==32
    blocks={}
    per_session=[]
    exact=True
    for i,mode in enumerate(("same","rotate")):
        session=study[mode]
        chips=study["runs"][mode]["chips"]
        assert len({p["pci"][0] for p in chips})==4
        for row in raw:
            if row["session"]!=mode:
                continue
            key=(int(row["block"]),row["policy"])
            assert int(row["execution_slot"])==(key[0]+i)%32
            assert int(row["rank"])==(key[0]+i)%4
            key=(mode,*key)
            assert key not in blocks
            blocks[key]=float(row["p50"]),chips[int(row["rank"])]["pci"][0]
        per_session.append(all(x["site_changes"]==x["mask_changes"]==x["count_changes"]==0
                               for x in session["timing"].values()))
        assert per_session[-1]==session["exact"]
        for key,result in session["latency"].items():
            left,right=key.split("-")
            q=[blocks[mode,j,left][0]/blocks[mode,j,right][0] for j in range(32)]
            eq(statistics.median(q),result["median_block_ratio"])
            eq(session["timing"][left]["p50_ms"]/session["timing"][right]["p50_ms"],result["pooled_median_ratio"])
            assert sum(x<1 for x in q)==result["wins"]
            assert result["screen"]==(result["pooled_median_ratio"]<=.95 and result["wins"]>=25)
    for m,v in study["repeat"].items():
        exact &= v["sites"]==v["stamps"]==v["counts"]==0
        ratios=[]
        for j in range(32):
            (a,c),(b,d)=(blocks[mode,j,m] for mode in ("same","rotate"))
            assert c!=d
            ratios.append(b/a)
        eq(statistics.median(ratios),v["median_rotated_ratio"])
    assert study["checks"]["b1_exact"]==(exact and all(per_session))


def chronology(q):
    windows={}
    for row in rows("blocks"):
        s,r,slot=row["seed"],row["session"],int(row["execution_slot"])
        assert row["block_sha256"]==q["seeds"][s][r]["blocks"][slot]
        span=(int(row["from_first_begin_ns"]),int(row["from_first_end_ns"]))
        assert 0<=span[0]<span[1]
        assert windows.setdefault((s,r,slot),span)==span
    expected=[(s,r,j) for s,r in (("42","same"),("42","rotate"),("43","rotate"),("43","same")) for j in range(32)]
    assert len(windows)==128 and windows[expected[0]][0]==0
    assert all(windows[a][1]<windows[b][0] for a,b in zip(expected,expected[1:]))


def evidence():
    q=read("quality")
    chronology(q)
    assert (q["draws"],q["rng"])==(20000,42) and set(q["seeds"])=={"42","43"}
    assert q["both_seeds_pass"]==all(d["checks"]["all_pass"] for d in q["seeds"].values())
    assert q["seeds"]["42"]["scene_order"]==q["seeds"]["43"]["scene_order"]
    assert len(rows("migration"))==152 and len(rows("turnover"))==32
    meas=read("measurements")
    tele=read("telemetry")
    assert len(meas)==12==len({x["run"] for x in meas.values()})==len({x["artifact"]["url"] for x in meas.values()})
    assert len(rows("profiles"))==48 and len(rows("runs"))==12
    for tag,v in meas.items():
        t=tele[tag]
        assert len(t["series"])==t["samples"] and t["samples"]>0
        assert all(a[0]<=b[0] for a,b in zip(t["series"],t["series"][1:]))
        assert len(v["profiles"])==len(v["trace"])==4 and v["truncation_warnings"]==0
        assert v["history_rows"]>0 and v["summary_metrics"]==len(v["metrics"])
        assert v["config"]["k"]==72 and v["config"]["updates"]==0 and v["config"]["distance"]==2
        for r,(p,audit) in enumerate(zip(v["profiles"],v["trace"],strict=True)):
            assert p["rank"]==r and audit["spans"]==5 and 0<audit["events"]<1000000
        if v["status"]=="full":
            assert v["commit"]==q["commit"]
            source=q["seeds"][str(v["seed"])]["runs"][v["role"]]
            assert source["url"]==v["run"] and source["receipt"]==v["receipt"]
            assert source["schedule"]==v["config"]["plan_sha256"]
    assert sum(x["status"]=="full" for x in meas.values())==8
    for seed,study in q["seeds"].items():
        check_quality(study,seed)
        check_timing(study,seed)
        print("Seed",seed,"matched",study["checks"])
    print("Aggregate identities and summary calculations verified. Raw inputs are required to repeat the bootstrap and hash comparisons.")


if __name__=="__main__":
    integrity()
    evidence()
