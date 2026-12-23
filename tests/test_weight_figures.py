"""End-to-end tests of the offline PR56 gallery, with synthetic aggregates only."""

import csv
import gzip
import json
import math
import re
import sys

from PIL import Image
import pytest

from lookwhere import dense_weight_stats as stats
from tools import weight_figures as wf


COMMIT = "a"*40
SHA = "f"*64


def _job(s, arm):
    serial = int(s)*100 + wf.JOBS.index(arm)
    run = f"{serial:08d}"
    role = arm if arm in ("smoke", "targets") else "train"
    ident = dict(seed=int(s), arm=arm, role=role)
    root = "https://wandb.ai/cataluna84/softwhere"
    artifacts = {k: dict(name=f"{name}:v0", url=f"{root}/artifacts/{k}/{name}/v0")
                 for k, name in (("pr56-evidence", f"credit-{s}-{arm}-{run}"), ("xprof-profile", f"xprof-{run}"))}
    common = dict(run_id=run, url=f"{root}/runs/{run}", metrics_sha256=SHA, history_sha256=SHA, profiles_sha256=SHA)
    config = dict(**ident, cadence=int(arm in wf.FIT[1:]), batch=32, steps=10 if role == "smoke" else 568,
                  study="pr56", commit=COMMIT, initial_sha256=SHA, readout_sha256=SHA,
                  train_order=SHA, lock_sha256=SHA, registration_sha256=SHA)
    audit = dict(**ident, **common, commit=COMMIT, complete_sha256=SHA, artifacts=artifacts)
    prefix = "prep/" if role == "targets" else "train/"
    metrics = {prefix+"wall_s": 200, prefix+"images_s": 18176/200, prefix+"warm_images_s": 17920/140,
               prefix+"ray_wait_s": 1.4, "eval/wall_s": 30}
    done = dict(**common, config=config, metrics=metrics, labels_sha256=SHA, selector_sha256=SHA,
                final_sha256=SHA, evaluation_sha256=SHA)
    ranks = []
    for i in range(4):
        rank = dict.fromkeys(wf.RANK.split(), 0)
        rank.update(rank=i, active=5, peak_hbm_gib=12+i, duty_cycle_pct=48+i, compute_efficiency_pct=17.2,
                    hbm_bandwidth_pct=23, roofline_efficiency_pct=39, include_infeed_outfeed=True, bound_by="HBM",
                    xplane_sha256=f"{serial*10+i:064x}", trace_sha256=f"{serial*10+i+100000:064x}")
        ranks.append(rank)
    artifacts["xprof-profile"]["sha256"] = {
        f"{arm}_r{i}/plugins/profile/capture/rank-{i}.xplane.pb": r["xplane_sha256"]
        for i, r in enumerate(ranks)
    }
    artifacts["pr56-evidence"]["sha256"] = dict.fromkeys(
        ("config.json", "history.json", "profiles.json", "metrics.json"), SHA)
    phases = {}
    for label, steps in (("warm", 560), ("full", 568)):
        w = dict(steps=steps, elapsed_s=steps*.25+2, step_s=steps*.25, between_step_s=2, samples=155,
                 steps_with_samples=132, between_step_samples=3, max_gap_s=2, gaps_over_5s=0)
        for k in ("duty_pct", "hbm_pct", "tensorcore_pct"):
            w[k] = dict(median=40, pooled_median=40, spread_pp=2, slots=[39, 40, 40, 41])
        phases[label] = w
    return dict(done=done, wandb=audit, xprof=dict(**ident, ranks=ranks), packages_sha256=SHA,
                monitor={role: phases})


def _history(arm, n, d):
    j = wf.FIT.index(arm)
    for i, (a, f) in enumerate(zip(n, d)):
        active = a if j else 0
        mass = f if j > 2 else active
        raw = .72 if active else 0
        yield dict(index=i, task_ce=1.35+.03*math.sin(i), active=active, weight_accepted=a, weight_flips=f,
                   weight_mass=mass, weight_raw=raw, pair_loss=raw*mass/max(1, a),
                   weight_displacement=.005*(1+.1*math.cos(i*.047)+j/30), grad_norm=1.22 if i%2 else .4,
                   step_matches=7 if i else 32, pixels=10000, seconds=.25, wait=.002)


def _panel(s):
    scores = {}
    for i, (a, miou) in enumerate(zip((*wf.REFS, *wf.FIT), (35, 36, 37, 35.1, 35.2, 35.3, 35.3, 35.4, 35.2, 35.9))):
        scores[a] = dict(miou=miou, pixel_accuracy=70+i*.03, small_recall=51+i*.12, crowded_recall=40+i*.1)
    pairs = {}
    for name in (*wf.PAIRS, "interaction"):
        pairs[name] = {}
        for k in wf.METRICS:
            if name == "interaction":
                x, y = pairs[wf.FLIP][k]["delta"], pairs[wf.UNIFORM][k]["delta"]
            else:
                x, y = (scores[a][k] for a in name.split("-"))
            v = x-y
            pairs[name][k] = dict(a=x, b=y, delta=v, low=v-.2, high=v+.2, adj_low=v-.3, adj_high=v+.3)
    confirmed = 147 if s == "42" else 157
    diag = dict(confirmed=confirmed, images=2019, arms={}, contrasts={})
    for a in wf.FIT:
        diag["arms"][a] = dict(agreed=75, agreement_pct=7500/confirmed, signed_margin=-.0012, margin_ties=1)
    for _, ex, rp, _ in wf.SCHEMES:
        sites = dict(changed_sets=124, changed_sets_pct=12400/2019, changed_orders=150, order_only=26,
                     mean_changed_sites=.62, mean_changed_slots=1.3)
        diag["contrasts"][rp+"_vs_"+ex] = dict(
            agreement_pp=dict(delta=0, low=-1, high=1), signed_margin=dict(delta=0, low=-.02, high=.02),
            sites=sites, sites_confirmed=dict(sites, changed_sets_pct=12400/confirmed, denominator=confirmed))
    n, d = [4, 0, 4, 3]*142, [1, 0, 0, 3]*142
    full = dict.fromkeys(wf.COUNTS.split(), 0)
    full.update(attempts=18176, accepted=sum(n), excluded=18176-sum(n), legal=sum(n), scored=sum(n),
                conflict=18176-sum(n), reversed=sum(d), exchange_only=sum(d)//2, replay_only=sum(d)//2)
    return dict(order=list(wf.FIT if s == "42" else wf.FIT[::-1]), score=scores, contrasts=pairs,
                labels=dict(full=full), active=dict(full=n), flips=dict(full=d), diagnostics=diag,
                history={a: list(_history(a, n, d)) for a in wf.FIT}, jobs={a: _job(s, a) for a in wf.JOBS})


@pytest.fixture
def study():
    data = {s: _panel(s) for s in wf.SEEDS}
    gate = stats.decision({int(s): v["contrasts"] for s, v in data.items()})
    return dict(commit=COMMIT, study=data, gate=gate, draws=20000, bootstrap_seed=42)


def test_public_gallery(study, tmp_path, monkeypatch):
    p = study["study"]["42"]
    p["history"]["uniform_exchange"][0].update(unix=123, root="/private_marker")
    p["jobs"]["smoke"]["done"]["config"]["private"] = "private_marker"
    p["jobs"]["control"]["monitor"]["train"]["warm"]["duty_pct"] = dict(
        median=None, spread_pp=None, pooled_median=None, slots=[None]*4)
    src, out = tmp_path/"study.json.gz", tmp_path/"gallery"
    src.write_bytes(gzip.compress(json.dumps(study).encode()))
    monkeypatch.setattr(sys, "argv", ["weight_figures.py", str(src), str(out)])
    wf.main()
    assert len(list(out.glob("*.png"))) == len(wf.PAGES) == 8
    for j, draw in enumerate(wf.PAGES, 1):
        with Image.open(out/f"{j:02d}-{draw.__name__}.png") as img:
            assert img.size == (2100, 1260)
            img.verify()
    assert len(re.findall(rb"/Type /Page\b", (out/"weight-study.pdf").read_bytes())) == 8
    for path in out.iterdir():
        assert b"private_marker" not in path.read_bytes()
    files = {}
    for path in out.glob("*.csv"):
        with path.open(newline="") as fp:
            files[path.stem] = list(csv.DictReader(fp))
    assert {k: len(v) for k, v in files.items()} == dict(
        scores=20, paired=344, gates=14, support=2, dose=14, learning=7952, margins=14,
        layouts=6, performance=16, monitor=96, runs=18, profiles=72)
    assert "unix" not in files["learning"][0]
    assert sum(r["primary_miou"] == "True" for r in files["paired"]) == 4
    assert all("/pr56-evidence/" in r["evidence"] and "/xprof-profile/" in r["xprof"] for r in files["runs"])
    assert [r["arm"] for r in files["runs"][-7:]] == list(reversed(wf.FIT))
    assert len({r["xplane_sha256"] for r in files["profiles"]}) == 72
    assert sum(r["median"] == "" for r in files["monitor"]) == 1
    with pytest.raises(ValueError, match="fresh"):
        wf.render(study, out)


def test_independent_dose_and_weight_match(study):
    from lookwhere.dense_weight_audit import diagnostics

    p = study["study"]["42"]
    checked = diagnostics(p["history"], p["active"]["full"], p["flips"]["full"])
    t = wf.tables(study)
    result = {r["arm"]: r for r in t["dose"] if r["seed"] == "42"}
    for arm, row in result.items():
        assert checked[arm].keys() <= row.keys()
        for k in checked[arm]:
            assert row[k] == pytest.approx(checked[arm][k])
    # N=4 and D=1. Both reduced arms use dose 1/4, with mass on reversals 1/16 and 1/4.
    rows = {r["arm"]: r for r in t["learning"] if r["seed"] == "42" and r["index"] == 0}
    u, f = rows["uniform_replay"], rows["flip_replay"]
    assert u["dose"] == f["dose"] == .25
    assert (u["flip_dose"], f["flip_dose"]) == (.0625, .25)
    assert (u["positive_weight_pairs"], f["positive_weight_pairs"]) == (4, 1)
    assert u["active"] == f["active"] == 4
    assert result["control"]["active"] == result["control"]["dose_sum"] == 0
    assert result["control"]["displacement_sum"] > 0
    assert result["control"]["clipped_steps"] == 284
    assert result["uniform_replay"]["clipped_pct"] == 50
    assert all(r["clip_scale"] == 1 for r in rows.values())
    assert result["uniform_replay"]["zero_flip_steps"] == 284
    assert result["uniform_replay"]["dose_sum"] == result["flip_replay"]["dose_sum"] == 177.5
    assert result["replay1"]["dose_sum"] == 426
    assert result["flip_replay"]["flip_dose_sum"] == 177.5
    assert result["uniform_replay"]["flip_dose_sum"] == 150.875


def test_gate_boundaries_and_primary_interval(study):
    p = study["study"]["43"]
    contrasts = p["contrasts"]
    contrasts[wf.FLIP]["crowded_recall"].update(low=-.5, adj_low=-.6)
    t = wf.tables(study)
    assert all(r["passed"] for r in t["gates"])
    contrasts["interaction"]["miou"]["adj_low"] = 0
    with pytest.raises(ValueError, match="Decision"):
        wf.tables(study)
    study["gate"] = stats.decision({int(s): item["contrasts"] for s, item in study["study"].items()})
    t = wf.tables(study)
    assert [(r["seed"], r["check"]) for r in t["gates"] if not r["passed"]] == [("43", "interaction_adj_low")]
    fig = wf.decision(t)
    try:
        assert any("falls short" in tx.get_text() for tx in fig.texts)
    finally:
        wf.plt.close(fig)


@pytest.mark.parametrize("arm,index,key,value", [
    ("uniform_exchange", 0, "active", 1),  # D rather than N
    ("uniform_replay", 0, "pair_loss", .72),  # ignore D/N
    ("flip_exchange", 2, "pair_loss", .1),  # D = 0
    ("flip_replay", 0, "weight_mass", 4),
    ("flip_replay", 1, "weight_raw", 1),  # N = 0
    ("control", 0, "active", 4),
    ("exchange1", 0, "weight_flips", 0),
    ("replay1", 0, "weight_displacement", float("inf")),
])
def test_reject_wrong_weighting(study, arm, index, key, value):
    study["study"]["42"]["history"][arm][index][key] = value
    with pytest.raises(ValueError):
        wf.tables(study)


@pytest.mark.parametrize("change", [
    lambda p: p["order"].reverse(),
    lambda p: p["contrasts"].pop("flip_replay-grid"),
    lambda p: p["contrasts"]["interaction"]["miou"].update(b=.44),
    lambda p: p["jobs"]["flip_replay"]["xprof"].update(arm="flip_exchange"),
    lambda p: p["jobs"]["uniform_exchange"]["done"]["config"].update(cadence=8),
    lambda p: p["jobs"]["uniform_replay"]["wandb"]["artifacts"]["xprof-profile"].update(sha256={}),
    lambda p: p["jobs"]["replay1"]["wandb"]["artifacts"]["pr56-evidence"]["sha256"].update({"history.json": "d"*64}),
    lambda p: p["jobs"]["exchange1"].update(packages_sha256="b"*64),
    lambda p: p["jobs"]["control"]["xprof"]["ranks"].pop(),
    lambda p: p["jobs"]["uniform_replay"]["xprof"]["ranks"][0].update(
        xplane_sha256=p["jobs"]["targets"]["xprof"]["ranks"][0]["xplane_sha256"]),
    lambda p: p["jobs"]["smoke"]["wandb"].update(commit="8"*40),
    lambda p: p["jobs"]["uniform_exchange"]["wandb"].update(history_sha256="b"*64),
    lambda p: p["jobs"]["replay1"]["done"]["config"].update(study="pr55"),
    lambda p: p["jobs"]["targets"]["wandb"]["artifacts"]["pr56-evidence"].update(url="file:///private"),
    lambda p: p["jobs"]["flip_replay"]["wandb"]["artifacts"].update(
        {"xprof-profile": p["jobs"]["flip_exchange"]["wandb"]["artifacts"]["xprof-profile"]}),
    lambda p: p["jobs"]["exchange1"]["done"].update(labels_sha256="c"*64),
    lambda p: p["jobs"]["targets"]["done"]["metrics"].update({"prep/warm_images_s": 1}),
])
def test_incomplete_or_mixed_study_leaves_no_output(study, tmp_path, change):
    change(study["study"]["42"])
    with pytest.raises(ValueError):
        wf.render(study, tmp_path/"partial")
    assert not list(tmp_path.iterdir())
