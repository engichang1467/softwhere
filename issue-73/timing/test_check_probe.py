"""Synthetic checks for the timing-only inbox. No real reader or examples."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import check_probe as c
from tools.verify_refcoco_decoder import Invalid
from tools.time_refcoco_donor_probe import rounds


def fake_plan():
    return [[[(rank,i)]*min(4,count-i) for i in range(0,count,4)]
            for rank,count in enumerate((1267,1290,1263,1248))]


def test_sampling_rule():
    chosen,inside=rounds(fake_plan())
    assert chosen==[0,51,98,155,205,227,274,312,322]
    assert inside==[51]+[52]*5
    with pytest.raises(Invalid):
        rounds([[1]*200]*4)


@pytest.mark.parametrize("tag,i,j,expected", [
    ("42-B",0,0,(26,0,0)), ("42-D",31,0,(26,0,6)),
    ("43-D",32,0,(20,6,0)), ("43-D",0,1,(20,6,0)),
    ("43-B",5,0,(26,0,0))])
def test_distinguish_reused_and_regenerated(monkeypatch,tag,i,j,expected):
    panel=NS(history={(tag,i,j,k):([0],{} if tag.endswith("D") else None) for k in (0,1)})
    def target(panel,i,j,k):
        t={"box":[0,0,25,25]}
        foil={"box":[30,0,40,10]}
        extra=foil if k==0 else {"box":[60,0,80,10]}
        return {"size":[100,100]},t,foil,extra
    monkeypatch.setattr(c.audit,"target_info",target)
    r=c.counts(panel,tag,[(i,j)])
    assert (r["fresh"],r["reused"],r["regenerated"])==expected
    assert r["directed"]==2 and r["likelihoods"]==13*5


def test_barrier_cost():
    work=[[dict(fresh=x,likelihoods=y) for x,y in shard]
          for shard in (((19,1),(2,3)),((4,2),(1,6)),((12,20),))]
    assert c.mix_ratio(work,[0,1],[1,1],.5)==1.
    assert c.mix_ratio(work,[0],[2],.5)==(22+4)/44


def write(path,data):
    path.write_text(json.dumps(data,sort_keys=True))
    path.chmod(0o600)


def records(tmp_path,monkeypatch):
    # The runner's own tests cover prediction-level checks. Here simulate
    # its output only to exercise independent timing and file integrity.
    work=fake_plan()
    chosen,widths=rounds(work)
    schedule=json.loads(Path(__file__).with_name("schedule.json").read_bytes())
    root=tmp_path/"probe"
    root.mkdir(mode=0o700)
    authority={"smoke_sha256":c.SMOKE}
    reg=dict(schema="timing-probe-v1",study_fingerprint=c._fp(authority),
             code_sha256=c.PROBE_CODE,sample=chosen,weights=widths,seeds=[42,43],
             version={"synthetic":"0"},smoke=c.SMOKE,width=4,
             shards=[list(map(len,tasks)) for tasks in work])
    write(root/"registration.json",reg)
    root.with_suffix(".status").write_text("0 700")
    root.with_suffix(".start").write_text("1710976000")
    monkeypatch.setattr(c.runner, "registration",lambda *a:authority)
    monkeypatch.setattr(c.audit, "check_overlap",lambda *a:None)
    def load_batch(path,key,panel,tag,tasks,*_):
        assert path.read_text()==json.dumps(key)
        return [0]*(2*len(tasks))
    monkeypatch.setattr(c.audit,"load_batch",load_batch)
    totals=[]
    digests={}
    for rank,shard in enumerate(work):
        times=dict(rank=rank,registration=c._fp(reg),setup=4,total=697,fits={})
        for tag in c.audit.TAGS:
            folder=root/tag/f"rank-{rank}"
            folder.mkdir(mode=0o700,parents=True)
            fit=dict(restore=11,release=1,rounds=[])
            for n in chosen:
                tasks=shard[n] if n<len(shard) else []
                size=0
                if tasks:
                    path,key=c.audit.paths(root,reg,tag,rank,n,tasks)
                    write(path,key)
                    size=path.stat().st_size
                    digests[f"{tag}-{rank}-{n}"]=hashlib.sha256(path.read_bytes()).hexdigest()
                fit["rounds"].append(dict(n=n,wall=12+rank*.01,pairs=len(tasks),score=10 if tasks else 0,
                                          commit=11 if tasks else 0,disk=size))
            write(folder/"timing.json",fit)
            times["fits"][tag]=fit
        totals.append(times)
    totals[0].update(checked=1008,recheck=6,inspect=.4,replay_digest=c._fp(digests))
    for rank,r in enumerate(totals):
        write(root/f"rank-{rank}-times.json",r)
    return NS(probe=root),NS(),work,schedule,1.0


def test_aggregate_only_slowest_rank(tmp_path,monkeypatch):
    result=c.verify(*records(tmp_path,monkeypatch))
    assert result["fits"]["42-D"]["rounds"][0]["wall_s"]==12.03
    assert result["fits"]["43-B"]["rounds"][-1]["active"]==1
    assert result["training_updates"]==0 and not result["full_replay_launched"]
    assert all(n not in json.dumps(result) for n in ('"prediction"','"photos"','"text"','"rows"'))


@pytest.mark.parametrize("failure",["timeout","extra","failed","missing","wrong_rank","different_times",
                                    "bad_receipt_hash","miscounts","complete"])
def test_incomplete_or_contaminated_probe_stops(tmp_path,monkeypatch,failure):
    args=records(tmp_path,monkeypatch)
    root=args[0].probe
    folder=root/"42-B/rank-2"
    path=root/"rank-0-times.json"
    r=json.loads(path.read_bytes())
    if failure=="timeout":
        root.with_suffix(".status").write_text("124 10800")
    if failure=="extra":
        write(folder/"batch-012345.json",{})
    if failure=="failed":
        write(folder/"conflict-batch-000000.json",{})
    if failure=="missing":
        (folder/"batch-000000.json").unlink()
    if failure=="wrong_rank":
        r["rank"]=2
    if failure=="different_times":
        r["fits"]["42-B"]["rounds"][0]["wall"]=13
    if failure=="bad_receipt_hash":
        r["replay_digest"]="0"*64
    if failure=="miscounts":
        r["checked"]-=1
    if failure=="complete":
        write(root/"complete.json",{})
    write(path,r)
    with pytest.raises((Invalid,FileNotFoundError)):
        c.verify(*args)
