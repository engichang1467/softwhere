"""Synthetic PR58 publication tests. No images, scene IDs, jobs or network required."""

import csv
import gzip
import json
import re
import sys

import numpy as np
from PIL import Image
import pytest

from lookwhere import dense_tile_contract as contract
from lookwhere import dense_tile_stats as stats
from lookwhere.dense_credit_public import _sha
from tools import tile_figures as tf


COMMIT = "a"*40
SHA = "b"*64


def _record(best=6030, low=3.68, high=7.1):
    row = dict(images=2019, scenes=2010, crowded_images=810, targets=8489, center_hits=3304,
               reachable=7000, maximum=best, matched_hits=5559, inaccessible=1489, competition=7000-best,
               ceiling_pct=100*best/8489, center_pct=330400/8489, matched_pct=555900/8489,
               delta=100*(best-5559)/8489, low=low, high=high)
    row["pass"] = best-5559 >= 43 and low > 0
    geometry = {"by_seed": {s: row.copy() for s in tf.SEEDS}, "pass": row["pass"]}
    return dict(commit=COMMIT, draws=20_000, bootstrap_seed=42, predecessor_sha256=SHA, geometry=geometry)


def _gallery(data, target, monkeypatch, expected, pages):
    src = target/"study.json.gz"
    src.write_bytes(gzip.compress(json.dumps(data, sort_keys=True).encode()))
    cli, api = target/"cli", target/"api"
    monkeypatch.setattr(sys, "argv", ["tile_figures.py", str(src), str(cli)])
    tf.main()
    tf.render(data, api)
    files = {"tile-placement.pdf", *(k+".csv" for k in expected),
             *(f"{i:02d}-{fn.__name__}.png" for i, fn in enumerate(pages, 1))}
    assert {p.name for p in cli.iterdir()} == files == {p.name for p in api.iterdir()}
    for name in files:
        raw = (cli/name).read_bytes()
        assert b"private_marker" not in raw
        assert raw == (api/name).read_bytes(), name
        if name.endswith(".png"):
            with Image.open(cli/name) as img:
                assert img.size == (2100, 1260)
                img.verify()
        if name.endswith(".pdf"):
            assert len(re.findall(rb"/Type /Page\b", raw)) == len(pages)
    tables = {}
    for k, n in expected.items():
        with (cli/f"{k}.csv").open(newline="") as stream:
            tables[k] = list(csv.DictReader(stream))
            assert len(tables[k]) == n
    with pytest.raises(ValueError, match="fresh"):
        tf.render(data, api)
    return tables


def test_geometry_gallery(tmp_path, monkeypatch):
    rec = _record(5120, -6.1, -4.29)
    rec["geometry"]["by_seed"]["42"]["sites"] = ["/private_marker"]
    t = _gallery(rec, tmp_path, monkeypatch, {"geometry": 2}, tf.GEOMETRY_PAGES)
    assert {r["verdict"] for r in t["geometry"]} == {"shortfall"}
    assert {r["native_source"] for r in t["geometry"]} == {"registered"}


@pytest.mark.parametrize("best,low,high,verdict", [
    (5601, .01, .9, "insufficient"),   # 42 additional hits miss 0.5 pp
    (5602, .00001, .9, "pass"),
    (5602, 0., .9, "insufficient"),
    (5510, -.9, 0., "insufficient"),
    (5510, -.9, -.00001, "shortfall"),
])
def test_geometry_boundaries(best, low, high, verdict):
    rec = _record(best, low, high)
    for s, n in (("42", 5136), ("43", 5123)):
        rec["geometry"]["by_seed"][s]["native_hits"] = n
    rows = tf.tables(rec)["geometry"]
    assert all(r["verdict"] == verdict and r["native_source"] == "verified" for r in rows)
    assert all(r["inaccessible"]+r["competition"]+r["maximum"] == 8489 for r in rows)


@pytest.mark.parametrize("change", [
    lambda r: r.update(bootstrap_seed=43),
    lambda r: r.update(predecessor_sha256="/private_marker"),
    lambda r: r["geometry"].update({"pass": False}),
    lambda r: r["geometry"]["by_seed"]["42"].update(low=3.8),
    lambda r: r["geometry"]["by_seed"]["43"].update(maximum=8010),
    lambda r: r["geometry"]["by_seed"]["42"].update(competition=0),
    lambda r: r["geometry"]["by_seed"]["42"].update(center_hits=3333),
    lambda r: r["geometry"]["by_seed"]["43"].update(native_hits=5136),
    lambda r: r["geometry"]["by_seed"]["43"].update(delta=float("nan")),
    lambda r: r.update(study={}),
    lambda r: r.update(gate={}),
])
def test_reject_wrong_geometry(change, tmp_path):
    rec = _record()
    change(rec)
    with pytest.raises(ValueError):
        tf.render(rec, tmp_path/"out")
    assert not list(tmp_path.iterdir())


def test_geometry_uses_the_real_paired_scene_summary():
    """Reverse the synthetic calibration order while keeping scene membership fixed."""
    def counts(base, extra):
        x = np.zeros(2019, np.int64)
        x[:810] = base
        x[:extra] += 1
        return x

    sites = np.tile(stats._CENTERS, (2019, 1))
    sites[:810, :4] += 1
    fields = dict(sites=sites, targets=counts(10, 389), center_hits=counts(4, 64),
                  reachable=counts(8, 520), maximum=counts(7, 360))
    matched = counts(6, 699)
    scenes = [f"synthetic-{i % 2010}" for i in range(2019)]
    rec = _record()
    for seed, step in (("42", 1), ("43", -1)):
        result = stats.geometry({k: v[::step] for k, v in fields.items()}, matched[::step],
                                scenes[::step], draws=rec["draws"])
        rec["geometry"]["by_seed"][seed] = result
    a, b = tf.tables(rec)["geometry"]
    assert a["maximum"] == b["maximum"] == 6030
    assert a["low"] == b["low"] > 0
    assert a["verdict"] == b["verdict"] == "pass"


def _job(seed, arm, scores):
    pins = {k: COMMIT if k == "commit" else SHA for k in contract.PINS}
    pins["capacity_sha256"] = _sha(_record())
    cfg = contract.config(seed, arm, pins)
    serial = seed*100 + ("smoke", *tf.METHODS).index(arm)
    run = f"{serial:08d}"
    identity = dict(seed=seed, arm=arm, role=cfg["role"])
    methods = contract.order(seed, arm)
    smoke = arm == "smoke"
    count = 8 if smoke else 2019
    times = []
    for i, a in enumerate(methods):
        duration = 2. if smoke else 80.+tf.METHODS.index(a)*5.25
        values = {"eval/images": count, **{f"eval/{k}_pct": v for k, v in scores[a].items()}}
        times.append(contract.score_row(i, a, values, duration))
    elapsed = sum(r["seconds"] for r in times)
    n = count*len(methods)
    metrics = {"eval/images": n, "audit/requests": n, "audit/exact": 1, "eval/wall_s": elapsed,
               "eval/images_s": n/elapsed}
    if not smoke:
        metrics.update({f"eval/{k}_pct": v for k, v in scores[arm].items()})
    history = dict(score=times)
    contract.verify_scope(cfg, metrics, history)
    ranks, receipts, planes = [], [], {}
    for i in range(4):
        label = f"{arm}_r{i}"
        hashes = dict(xplane_sha256=f"{10*serial+i:064x}", trace_sha256=f"{10*serial+i+100000:064x}")
        row = dict.fromkeys(tf.RANK.split(), 0)
        row.update(rank=i, active=5, min_step_events=2, tpu_events=10, events=25, duty_cycle_pct=40+i,
                   bound_by="HBM", hbm_capacity_gib=16., peak_hbm_gib=7+i, compute_efficiency_pct=18+i,
                   roofline_efficiency_pct=45+i, hbm_bandwidth_pct=35+i, include_infeed_outfeed=True,
                   mxu_utilization_pct=None, **hashes)
        ranks.append(row)
        receipts.append(dict(rank=i, method=label, active=5, **hashes))
        planes[f"{label}/plugins/profile/capture/rank-{i}.xplane.pb"] = hashes["xplane_sha256"]
    capture = dict(**identity, ranks=ranks, max_peak_hbm_gib=10., median_duty_cycle_pct=41.5,
                   median_roofline_efficiency_pct=46.5, monitor=None)
    evidence = {"config.json": _sha(cfg), "metrics.json": _sha(dict(config=cfg, metrics=metrics)),
                "history.json": _sha(history), "profiles.json": _sha(receipts)}
    root = "https://wandb.ai/cataluna84/softwhere"
    names = [f"credit-{seed}-{arm}-{run}", f"xprof-{run}"]
    links = {}
    for kind, name, hashes in zip(("pr58-evidence", "xprof-profile"), names, (evidence, planes), strict=True):
        links[kind] = dict(name=name+":v0", url=f"{root}/artifacts/{kind}/{name}/v0", sha256=hashes, files=4)
    common = dict(run_id=run, url=f"{root}/runs/{run}", history_sha256=evidence["history.json"],
                  metrics_sha256=evidence["metrics.json"], profiles_sha256=evidence["profiles.json"])
    done = dict(**common, config=cfg, metrics=metrics, evaluation_sha256=SHA, artifacts=names)
    audit = dict(**identity, **common, commit=COMMIT, complete_sha256=_sha(done), artifacts=links)
    return dict(done=done, wandb=audit, xprof=capture, trial_s=400, packages_sha256=SHA)


def _panel(seed):
    scores = {}
    for i, (a, miou, hits) in enumerate(zip(
        tf.METHODS, (35., 34.12, 34.50, 35.50, 34.40, 34.72, 34.35),
        (3304, tf.HITS[str(seed)], 5559, 5560, 5100, 5340, 5360), strict=True,
    )):
        scores[a] = dict(miou=miou+.125*(seed-42), pixel_accuracy=72+i/10, small_recall=(hits+1000+10*i)*100/10615,
                         crowded_recall=100*hits/8489)
    pairs = {}
    for name in tf.PAIRS:
        a, b = name.split("-")
        pairs[name] = {}
        for k in tf.METRICS:
            x, y = scores[a][k], scores[b][k]
            d = x-y
            pairs[name][k] = dict(a=x, b=y, delta=d, low=d-.2, high=d+.2, adj_low=d-.3, adj_high=d+.3)
    offsets = {a: dict(cells=2019*72, moved=81200+9000*j, shift_same=66000-18000*j)
               for j, a in enumerate(tf.CANDIDATES)}
    return dict(score=scores, contrasts=pairs, offsets=offsets, order=list(contract.order(seed, "smoke")),
                jobs={a: _job(seed, a, scores) for a in ("smoke", *tf.METHODS)})


def _gate(study):
    return stats.decision({int(s): p["contrasts"] for s, p in study.items()})


@pytest.fixture
def full():
    study = {s: _panel(int(s)) for s in tf.SEEDS}
    return dict(**_record(), study=study, gate=_gate(study))


def test_full_gallery(full, tmp_path, monkeypatch):
    p = full["study"]["42"]
    p["score"]["soft"]["path"] = "/private_marker"
    p["jobs"]["smoke"]["xprof"]["figures"] = ["private_marker"]
    p["offsets"]["teacher"]["image"] = "private_marker"
    expected = dict(geometry=2, scores=14, paired=168, gates=24, decision=2,
                    offsets=4, runs=16, performance=16, profiles=64)
    t = _gallery(full, tmp_path, monkeypatch, expected, tf.PAGES)
    assert sum(r["primary"] == "True" for r in t["paired"]) == 4
    assert [r["pass"] for r in t["decision"]] == ["True", "False"]
    assert {r["arm"] for r in t["decision"]} == {"soft", "teacher"}
    assert len({r["xplane_sha256"] for r in t["profiles"]}) == 64
    assert sum(r["role"] == "score" for r in t["profiles"]) == 56
    assert [r["arm"] for r in t["runs"][-7:]] == list(reversed(tf.METHODS))
    assert all("/pr58-evidence/" in r["evidence"] and "/xprof-profile/" in r["xprof"] for r in t["runs"])
    for r in t["performance"]:
        assert float(r["peak_hbm_gib"]) == 8.5 and float(r["max_peak_hbm_gib"]) == 10.
        assert float(r["duty_cycle_pct"]) == 41.5
        n = 56 if r["role"] == "smoke" else 2019
        assert float(r["images_s"])*float(r["eval_s"]) == pytest.approx(n)
        if r["role"] == "smoke":
            assert r["profile_method"] == "soft"
    assert all(int(r["center"])+int(r["moved"]) == 145368 for r in t["offsets"])
    assert len(tf._performance(tf.tables(full))) == 14
    assert len({r["capacity_sha256"] for r in t["runs"]}) == 1
    assert t["runs"][0]["capacity_sha256"] == _sha(_record())


def test_geometry_failure_excludes_full_report(full):
    full.update(_record(5300, -4.2, -1.5))
    with pytest.raises(ValueError, match="passing geometry"):
        tf.tables(full)


def test_same_gate_different_screen_rejected(full):
    full["geometry"]["by_seed"]["42"]["high"] = 7.2
    full["geometry"]["by_seed"]["43"]["high"] = 7.2
    with pytest.raises(ValueError, match="Substituted geometry"):
        tf.tables(full)


def test_decision_edges_and_policy_identity(full):
    cs = full["study"]["43"]["contrasts"]
    cs["soft-matched"]["crowded_recall"].update(low=-.50, adj_low=-.6)
    assert cs["soft-grid"]["miou"]["delta"] == .5
    assert tf.tables(full)["decision"][0]["pass"]
    cs["soft-soft_shift"]["crowded_recall"]["adj_low"] = 0.
    with pytest.raises(ValueError, match="joint decision"):
        tf.tables(full)
    full["gate"] = _gate(full["study"])
    row = tf.tables(full)["decision"][0]
    assert not row["primary"] and row["secondary"] and not row["pass"]
    cs["soft-soft_shift"]["crowded_recall"]["adj_low"] = .000001
    cs["soft-matched"]["crowded_recall"]["low"] = -.50000001
    full["gate"] = _gate(full["study"])
    row = tf.tables(full)["decision"][0]
    assert row["primary"] and not row["secondary"] and not row["pass"]
    cs["soft-matched"]["crowded_recall"]["low"] = -.5
    cs["soft-grid"]["miou"].update(low=0., adj_low=-.01)
    full["gate"] = _gate(full["study"])
    assert not tf.tables(full)["decision"][0]["pass"]


def test_different_winners_do_not_pool():
    rows = {s: _panel(int(s)) for s in tf.SEEDS}
    # Split the wins between policies. Neither earns a timing recommendation.
    rows["43"]["contrasts"]["soft-soft_shift"]["crowded_recall"]["adj_low"] = 0.
    for ref in ("grid", "matched"):
        rows["43"]["contrasts"]["teacher-"+ref]["miou"].update(delta=.5, low=.1)
    rows["43"]["contrasts"]["teacher-matched"]["crowded_recall"]["low"] = -.5
    rows["43"]["contrasts"]["teacher-teacher_shift"]["crowded_recall"]["adj_low"] = .1
    expected = _gate(rows)
    assert expected["by_seed"][42]["soft"]["pass"] and expected["by_seed"][43]["teacher"]["pass"]
    assert not expected["pass"]
    t = dict(decision=[], gates=[], offsets=[], scores=[
        dict(arm=a, seed=s, small_hits=5, crowded_hits=4)
        for a in ("grid", "matched", "teacher", "teacher_shift") for s in tf.SEEDS])
    tf._joint(t, {s: tf._checks(rows[s], s, t) for s in tf.SEEDS}, expected)
    assert not any(r["pass"] for r in t["decision"])


@pytest.mark.parametrize("change", [
    lambda p: p["order"].reverse(),
    lambda p: p["contrasts"].pop("teacher-soft"),
    lambda p: p["contrasts"]["soft-grid"]["miou"].update(delta=.6),
    lambda p: p["contrasts"]["soft-soft_shift"]["crowded_recall"].update(adj_low=90.),
    lambda p: p["score"]["soft_shift"].update(crowded_recall=100.),
    lambda p: p["score"]["matched"].update(crowded_recall=513600/8489),
    lambda p: p["score"]["native"].update(crowded_recall=512300/8489),
    lambda p: p["score"]["soft"].update(small_recall=500000/10615),
    lambda p: p["score"]["teacher"].update(small_recall=100.),
    lambda p: p["score"]["grid"].update(pixel_accuracy=float("inf")),
    lambda p: p["offsets"]["teacher"].update(moved=90000),
    lambda p: p["offsets"]["soft"].update(shift_same=11111),
    lambda p: p["offsets"]["soft"].update(moved=1),
    lambda p: p["offsets"]["soft"].update(cells=8489),
    lambda p: p["jobs"].pop("teacher_shift"),
    lambda p: p["jobs"]["smoke"]["done"]["config"].update(profile_method="teacher"),
    lambda p: p["jobs"]["grid"]["done"]["metrics"].update({"eval/images_s": 123.}),
    lambda p: p["jobs"]["smoke"]["done"]["metrics"].update({"eval/images": 8}),
    lambda p: p["jobs"]["native"]["done"]["metrics"].update({"eval/miou_pct": 32.}),
    lambda p: p["jobs"]["smoke"]["wandb"].update(commit="1"*40),
    lambda p: p["jobs"]["matched"]["wandb"].update(complete_sha256="8"*64),
    lambda p: p["jobs"]["grid"]["wandb"]["artifacts"]["xprof-profile"].update(url="file:///private_marker"),
    lambda p: p["jobs"]["teacher"]["wandb"]["artifacts"]["pr58-evidence"]["sha256"].pop("history.json"),
    lambda p: p["jobs"]["soft"]["xprof"].update(arm="teacher"),
    lambda p: p["jobs"]["soft"]["xprof"].update(median_duty_cycle_pct=42.),
    lambda p: p["jobs"]["soft"]["xprof"]["ranks"][1].update(bound_by="/private_marker"),
    lambda p: p["jobs"]["grid"]["xprof"]["ranks"].pop(),
    lambda p: p["jobs"]["smoke"]["xprof"]["ranks"][1].update(trace_sha256="7"*64),
    lambda p: p["jobs"]["teacher"]["xprof"]["ranks"][3].update(xplane_sha256="8"*64),
    lambda p: p["jobs"]["grid"].update(packages_sha256="d"*64),
])
def test_invalid_full_leaves_no_files(full, change, tmp_path):
    change(full["study"]["42"])
    with pytest.raises(ValueError):
        tf.render(full, tmp_path/"out")
    assert not list(tmp_path.iterdir())
