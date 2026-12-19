"""Check PR 46 using only the published summaries. Run unoptimized with Python 3.12+."""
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
    assert sum(name.endswith(".png") for name in sums)==39
    assert {"quality.json","measurements.json","telemetry.json","groups.json","verify_release.py",
            "softwhere-pr46.pdf","profiles.csv","blocks.csv","intervals.csv","shape_pixels.json"} <= sums.keys()
    print(len(checksum),"file checksums match")


def check_estimates(p):
    # Alternate algebra for the interactions, computed from the own-minus-donor contrast.
    vals={k:v[0] for k,v in p["percent"].items()}
    contrasts={}
    for source in ["soft","matched"]:
        for g in ["native","gap8"]:
            name=source+"_"+g
            contrasts[name+"_ownership"]=vals[name+"_own"]-vals[name+"_donor"]
        for origin in ["own","donor"]:
            contrasts[source+"_"+origin+"_gain"]=(vals[source+"_gap8_"+origin]-vals[source+"_native_"+origin])
        contrasts[source+"_interaction"]=(contrasts[source+"_gap8_ownership"]-contrasts[source+"_native_ownership"])
    contrasts["differential"]=contrasts["soft_interaction"]-contrasts["matched_interaction"]
    assert set(contrasts)==set(p["delta_pp"])
    for k,v in contrasts.items():
        eq(v,p["delta_pp"][k][0])
    assert all(0<=x<=100 for x in vals.values())


def check_quality(study,seed):
    flags={}
    for role,b in [("score","8"),("single","1")]:
        r=study[role]
        assert r["equal_geometry_units"]==1000
        metrics={"balanced":r["shared"],"dense_trained":r["dense"]}
        for scope,n,c in [("eligible",1356,10615),("crowded",810,8489)]:
            summary=r["components"][scope]
            assert (summary["images"],summary["components"])==(n,c)
            for h in ("any_hit","two_hits"):
                metrics[scope+"_"+h]=summary[h]
            if role=="score":
                flags[scope]=round(summary["any_hit"]["delta_pp"]["soft_own_gain"][1],12)>=-.50
        for v in metrics.values():
            check_estimates(v)
        records=[x for x in rows("intervals") if x["seed"]==seed and x["batch"]==b]
        assert len(records)==114==len({(x["measure"],x["unit"],x["comparison"]) for x in records})
        for x in records:
            v=metrics[x["measure"]][x["unit"]][x["comparison"]]
            for z,k in zip(v,["estimate","lo","hi"],strict=True):
                eq(z,x[k])
            assert all(map(math.isfinite,v)) and v[1]<=v[2]
    delta=study["score"]["shared"]["delta_pp"]
    flags.update(own_specific=round(delta["soft_interaction"][1],12)>0,
                 differential=round(delta["differential"][1],12)>0)
    for k,v in flags.items():
        assert study["checks"][k]==v
    pixels=read("shape_pixels")[seed]
    for policy,x in pixels.items():
        assert x["valid"]==488668796
        assert x["full_mask_changes"]==study["shape"][policy+"_own"]["masks"]
        eq(100*x["valid_changes"]/x["valid"],x["valid_fraction_pct"])


def check_timing(study,seed):
    raw=[v for v in rows("blocks") if v["seed"]==seed]
    assert len(raw)==2*32*12 and study["rotated_blocks"]==32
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


def evidence():
    for study in read("location").values():
        for key,row in study.items():
            array=row["counts"]
            assert len(array)==37 and all(len(r)==37 for r in array)
            total=sum(map(sum,array))
            assert total==row["total"]==2019*(64 if key.endswith("kept") else 8)
            eq(100*(total-sum(sum(r[1:-1]) for r in array[1:-1]))/total,row["border_pct"])
    q=read("quality")
    assert (q["draws"],q["rng"])==(20000,42) and set(q["seeds"])=={"42","43"}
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
