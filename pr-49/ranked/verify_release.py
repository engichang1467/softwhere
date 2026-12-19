"""Check PR 49 using only the published summaries. Run unoptimized with Python 3.12+."""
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
    assert sum(name.endswith(".png") for name in sums)==58
    assert {"quality.json","measurements.json","telemetry.json","groups.json","verify_release.py",
            "softwhere-pr49.pdf","profiles.csv","blocks.csv","intervals.csv","choices.json","latency_ns.csv","excluded.json","batches.json","migration.csv","turnover.csv","runs.csv","warmups.csv","shared.py","shared.json"} <= sums.keys()
    print(len(checksum),"file checksums match")


EXT=("matched_native","matched_gap8","matched_cap8","matched_rank8","grid")
A="soft_rank8"


def check_estimates(p):
    vals={k:v[0] for k,v in p["percent"].items()}
    assert len(vals)==12 and len(p["delta_pp"])==24 and len(p["adjusted_pp"])==2
    for k,v in p["delta_pp"].items():
        if k.startswith("interaction_"):
            policy=k.split("_")[1]
            actual=(vals[A]-vals["soft_"+policy])-(vals["matched_rank8"]-vals["matched_"+policy])
        else:
            a,b=k.split("-")
            actual=vals[a]-vals[b]
        eq(actual,v[0])
        assert v[1]<=v[2]
    assert set(p["adjusted_pp"])=={"soft_rank8-soft_cap8","soft_rank8-soft_sham8"}
    for k,v in p["adjusted_pp"].items():
        n=p["delta_pp"][k]
        eq(n[0],v[0])
        assert v[1]<=n[1]<=n[2]<=v[2]


def check_quality(study,seed):
    assert study["clusters"]==dict(units=2010,scenes=2010) and study["images"]==2019
    ci={(int(r["batch"]),r["measure"],r["unit"],r["comparison"]):r for r in rows("intervals") if r["seed"]==seed}
    assert len(ci)==456
    for role,batch in (("score",8),("single",1)):
        d=study[role]
        panels={"balanced":d["shared"],"dense_trained":d["dense"]}
        for scope in ("eligible","crowded"):
            c=d["components"][scope]
            assert (c["images"],c["components"])==((810,8489) if scope=="crowded" else (1356,10615))
            for measure in ("any_hit","two_hits"):
                panels[scope+"_"+measure]=c[measure]
            rates=c["any_hit"]["percent"]
            for k,change in c["recovery"].items():
                x,y=k.split("-")
                assert change["defined_draws"]==20000
                assert 0<=change["restored"]<=change["missed_native"]
                eq(change["recovered_pct"][0],100*change["restored"]/change["missed_native"])
                net=change["hits_after"]-change["hits_before"]
                assert net==change["restored"]+change["other_gains"]-change["sacrificed"]
                eq(rates[x][0]-rates[y][0],100*net/c["components"])
                eq(100*change["hits_before"]/c["components"],rates[y][0])
        for label,estimates in panels.items():
            check_estimates(estimates)
            for scale,blocks in estimates.items():
                for k,v in blocks.items():
                    actual=ci.pop((batch,label,scale,k))
                    for col,num in zip(("estimate","lo","hi"),v,strict=True): eq(actual[col],num)
        r=d["geometry"]["replacements"]
        for name in ("soft","matched"):
            x=r[name]
            assert sum(x["allowance"])==x["images"]==2019
            for condition in ("rank8","sham8"):
                a=r[name+"_"+condition]
                assert sum(a["rings"])==16152 and a["rings"][0]<=x["removed"]["rings"][0]
                assert all(len(h)==9 and sum(h)==2019 for h in a["overlap"].values())
            assert r[name+"_rank8"]["overlap"][name+"_sham8"]==r[name+"_sham8"]["overlap"][name+"_rank8"]
    assert not ci
    for name,data in read("choices")[seed]["winners"].items():
        heat=data["heat"]
        assert len(heat)==37 and all(len(x)==37 for x in heat)
        ring=[0]*19
        for j,row in enumerate(heat):
            for i,value in enumerate(row):
                ring[min(i,j,36-i,36-j)]+=value
        r=study["score"]["geometry"]["replacements"]
        assert ring==(r[name.split("_")[0]]["capped"] if name.endswith("cap8") else r[name])["rings"]
        for k,v in data.items():
            if k!="heat":
                eq(statistics.mean(v["mean_by_slot"]),v["mean"])
    for k,(hits,total) in read("choices")[seed]["counts"].items():
        assert len(hits)==len(total)==150 and sum(hits)+sum(total)==2*488668796
        assert all(0<=a<=b for a,b in zip(hits,total))
        eq(100*statistics.mean(a/b for a,b in zip(hits,total) if b),
           study["score"]["shared"]["percent"][k][0])
    checks=study["checks"]
    m=study["score"]["shared"]["delta_pp"]
    def lo(block,ctrl): return round(block[A+"-"+ctrl][1],12)
    for r in ("native","random","gap","cap"):
        ctrl=dict(native="soft_native",random="random_d2",gap="soft_gap8",cap="soft_cap8")[r]
        if r in ("native","random"):
            assert checks["improves_"+r]==(lo(m,ctrl)>0)
        else: assert checks["retains_"+r]==(lo(m,ctrl)>=-.5)
    for k in EXT:
        assert checks["quality_"+k]==(lo(m,k)>.5)
        for role in ("same","rotate"):
            assert checks[role+"_"+k]==study[role]["latency"][A+"-"+k]["screen"]
    for scope in ("eligible","crowded"):
        r=study["score"]["components"][scope]["any_hit"]
        for flag,control in (("cap","soft_cap8"),("sham","soft_sham8")):
            assert checks[scope+"_"+flag]==(lo(r["delta_pp"],control)>0)
        assert checks[scope+"_native"]==(lo(r["delta_pp"],"soft_native")>=-.5)
    assert checks["specific"]==(round(r["delta_pp"]["interaction_sham8"][1],12)>0)
    assert checks["mechanism"]==(checks["crowded_cap"] and checks["crowded_sham"])
    assert checks["adjusted_mechanism"]==all(round(c[1],12)>0 for c in r["adjusted_pp"].values())
    derived={"mechanism","specific","adjusted_mechanism","all_pass"}
    assert checks["all_pass"]==all(v for k,v in checks.items() if k not in derived)
    assert len(checks)==30
    for key,data in study["shape"].items():
        item=read("batches")[seed]["changes"][key]
        assert all(v==item[k] for k,v in data.items())


def check_observations(q):
    from collections import Counter,defaultdict
    time_records=rows("latency_ns")
    assert len(time_records)==4096
    groups=defaultdict(list)
    blocks=defaultdict(list)
    paired={s:{} for s in ('same','rotate')}
    evidence=read("measurements")
    names=evidence['s42']["config"]["methods"]
    expected=set(range(12))
    assert len(names)==12
    for row in time_records:
        s,role,offset=row["seed"],row["session"],int(row["offset"])
        slot,unit,rank=map(int,(row["execution_slot"],row["block"],row["rank"]))
        assert 0<=slot<32 and 0<=offset<32 and rank==slot%4
        assert slot==(unit+int(role=="rotate"))%32
        order=tuple(map(int,row["order"].split()))
        assert len(order)==12 and set(order)==expected
        key=(s,unit,offset)
        assert key not in paired[role]
        paired[role][key]=order
        for k in names:
            duration=int(row[k])/1.e6
            assert 0<duration
            groups[s,role,k].append(duration)
            blocks[s,role,unit,k].append(duration)
    schedules=paired["same"]
    assert schedules==paired["rotate"]
    assert all(schedules["42",i,j]==schedules["43",i,j] for i in range(32) for j in range(32))
    assert len(blocks)==1536 and len(groups)==48 and len(schedules)==2048
    def percentile(v,p):
        data=sorted(v)
        i=(len(data)-1)*p/100
        t=int(i)
        return data[t]+(i-t)*(data[t+1]-data[t])
    for (s,role,k),ms in groups.items():
        summary=q["seeds"][s][role]["timing"][k]
        assert len(ms)==1024
        for p in (50,90,95):eq(summary[f"p{p}_ms"],percentile(ms,p))
    for row in rows("blocks"):
        ms=blocks[row["seed"],row["session"],int(row["block"]),row["policy"]]
        assert len(ms)==32
        for p in (50,90,95):eq(row["p"+str(p)],percentile(ms,p))
        eq(row["worst_ms"],max(ms))
    for size,lo,hi in ((32,2,3),(256,21,22),(1024,85,86)):
        for s in q["seeds"]:
            for bucket in range(1024//size):
                positions=Counter()
                transitions=Counter()
                for (seed,unit,offset),seq in schedules.items():
                    if seed!=s or unit%(1024//size)!=bucket:continue
                    positions.update(enumerate(seq))
                    transitions.update(zip(seq,seq[1:]))
                assert len(positions)==144 and len(transitions)==132
                assert all(lo<=n<=hi for d in (positions,transitions) for n in d.values())
    assert len(rows("warmups"))==192
    for row in rows("warmups"):
        t=q["seeds"][row["seed"]][row["session"]]["timing"][row["policy"]]
        eq(row["first_ms"],t["first_ms"][int(row["rank"])])
        eq(row["timed_p50_ms"],t["rank_p50_ms"][int(row["rank"])])
    coverage=defaultdict(set)
    pci=evidence["s42"]["device_pci"]
    assert len(set(pci))==4
    for row in rows("profiles"):
        tag=row["tag"]
        assert evidence[tag]["device_pci"]==pci and row["pci"]==pci[int(row["rank"])]
        if row["state"]=="full":coverage[row["policy"]].add(row["pci"])
    assert set(coverage)==set(names)
    for name,group in coverage.items():
        assert len(group)==(4 if name in ("soft_rank8","soft_cap8","matched_rank8","grid") else 2)
    exclusion=read("excluded")
    assert exclusion["performance"]["launcher_status"]==15 and exclusion["source_config_match"]
    assert exclusion["rejected_attempt"]["run"] not in {v["run"] for v in evidence.values()}
    assert {v["tag"] for v in evidence.values()}==set(read("groups").values())


def check_timing(study,seed):
    raw=[v for v in rows("blocks") if v["seed"]==seed]
    assert len(raw)==2*32*12 and study["rotated_blocks"]==32
    blocks={}
    per_session=[]
    exact=True
    names=set(read("measurements")["s42"]["config"]["methods"])
    assert len(names)==12 and names==set(study["repeat"])
    for i,mode in enumerate(("same","rotate")):
        session=study[mode]
        assert names==set(session["timing"])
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


def check_support(q):
    support=read("shared")
    extra=support["diagnostic"]
    assert extra["analysis"]=="post_hoc_final_slot_support" and not extra["decision_eligible"]
    assert extra["model_evaluations"]==0 and extra["commit"]==q["commit"]
    assert set(support["last_slot"])==set(support["joint"])==set(q["seeds"])
    for seed,data in support["last_slot"].items():
        rc=q["seeds"][seed]["score"]["components"]["crowded"]
        assert set(data)=={"soft","matched"}
        for scope,total in [("all",2019),("crowded",810)]:
            pairs=support["joint"][seed][scope]
            assert sum(pairs.values())==total and min(pairs.values())>=0
            for arm,k in data.items():
                a=k[scope]
                assert a["n"]==total==a["multiple"]+a["singleton"]
                assert pairs.get("both",0)+pairs.get(arm+"_only",0)==a["multiple"]
                assert 0<=a["true_changed"]<=a["distinct"]<=a["multiple"]<=total
                assert 0<=a["disagree"]<=a["multiple"] and 0<=a["sham_changed"]<=a["multiple"]
        for arm,k in data.items():
            a=k["crowded"]
            prior=rc["recovery"][arm+"_rank8-"+arm+"_cap8"]
            assert a["components"]==8489 and a["cap_hits"]==prior["hits_before"]
            assert a["missed_native"]==prior["missed_native"]
            eq(100*a["native_hits"]/8489,rc["any_hit"]["percent"][arm+"_native"][0])
            assert 0<=a["free_restoration"]<=a["restorable"]<=a["reachable_native"]<=a["missed_native"]
            assert a["free_restoration"]<=a["oracle_net_upper"]<=a["multiple"]
            assert a["real_minus_sham"]==a["real_minus_cap"]-a["sham_minus_cap"]
            assert abs(a["real_minus_sham"])<=a["disagree"]
            assert abs(a["real_minus_cap"])<=a["true_changed"]
            assert abs(a["sham_minus_cap"])<=a["sham_changed"]
            assert max(a["real_minus_cap"],a["sham_minus_cap"])<=a["oracle_net_upper"]


def evidence():
    q=read("quality")
    chronology(q)
    check_support(q)
    assert (q["draws"],q["rng"])==(20000,42) and set(q["seeds"])=={"42","43"}
    assert q["both_seeds_pass"]==all(d["checks"]["all_pass"] for d in q["seeds"].values())
    assert q["seeds"]["42"]["scene_order"]==q["seeds"]["43"]["scene_order"]
    assert len(rows("migration"))==152 and len(rows("turnover"))==64
    check_observations(q)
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

