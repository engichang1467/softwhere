"""End-to-end tests of the offline PR57 gallery, with synthetic aggregates only."""

import csv
import gzip
import json
import math
import re
import sys

from PIL import Image
import pytest

from lookwhere import dense_retention_stats as stats
from lookwhere.dense_credit_public import _sha
from tools import retention_figures as wf


COMMIT = "a"*40
SHA = "f"*64


def _job(s, arm, scores):
    serial = int(s)*100 + wf.JOBS.index(arm)
    run = f"{serial:08d}"
    role = arm if arm in ("smoke", "targets") else "train"
    ident = dict(seed=int(s), arm=arm, role=role)
    root = "https://wandb.ai/cataluna84/softwhere"
    artifacts = {k: dict(name=f"{name}:v0", url=f"{root}/artifacts/{k}/{name}/v0")
                 for k, name in (("pr57-evidence", f"credit-{s}-{arm}-{run}"), ("xprof-profile", f"xprof-{run}"))}
    common = dict(run_id=run, url=f"{root}/runs/{run}", metrics_sha256=SHA, history_sha256=SHA, profiles_sha256=SHA)
    config = dict(**ident, study="pr57", commit=COMMIT, initial_sha256=SHA, readout_sha256=SHA,
                  steps=10 if role == "smoke" else 568, batch=32, world_size=4, loader="ray-cached",
                  cadence=int(arm in wf.FIT[1:]), backend="tpu", maps=4, grid=37, resolution=518,
                  patch_budget=72, distance=2, inference_batch=1, iou_coefficient=1., retention_coefficient=.1,
                  retention_temperature=.25, retention_band=6, retention_threshold=6,
                  train_order=SHA, calibration_order=SHA, inputs_sha256=SHA, lock_sha256=SHA, registration_sha256=SHA)
    audit = dict(**ident, **common, commit=COMMIT, complete_sha256=SHA, artifacts=artifacts)
    prefix = "prep/" if role == "targets" else "train/"
    metrics = {prefix+"wall_s": 200, prefix+"images_s": 18176/200, prefix+"warm_images_s": 17920/140,
               prefix+"ray_wait_s": 1.4, "eval/wall_s": 30}
    if role == "train":
        metrics["train/active"] = 3408 if arm in ("combined", "protect", "shuffled") else 0
        metrics["train/ray_wait_s"] = 568*.0005
        metrics.update({f"eval/{k}_pct": value for k, value in scores[arm].items()})
    done = dict(**common, config=config, metrics=metrics, labels_sha256=SHA, selector_sha256=SHA,
                final_sha256=SHA, evaluation_sha256=SHA)
    ranks = []
    for i in range(4):
        rank = dict.fromkeys(wf.RANK.split(), 0)
        rank.update(rank=i, active=5, peak_hbm_gib=12+i, hbm_capacity_gib=16, min_step_events=10,
                    events=80, tpu_events=60, duty_cycle_pct=48+i, compute_efficiency_pct=17.2,
                    hbm_bandwidth_pct=23, roofline_efficiency_pct=39, include_infeed_outfeed=True, bound_by="HBM",
                    xplane_sha256=f"{serial*10+i:064x}", trace_sha256=f"{serial*10+i+100000:064x}")
        ranks.append(rank)
    artifacts["xprof-profile"]["sha256"] = {
        f"{arm}_r{i}/plugins/profile/capture/rank-{i}.xplane.pb": r["xplane_sha256"]
        for i, r in enumerate(ranks)}
    receipts = [dict(rank=i, method=f"{arm}_r{i}", active=5, trace_sha256=r["trace_sha256"],
                     xplane_sha256=r["xplane_sha256"]) for i, r in enumerate(ranks)]
    done.update(metrics_sha256=_sha(dict(config=config, metrics=metrics)), profiles_sha256=_sha(receipts))
    audit.update(complete_sha256=_sha(done), metrics_sha256=done["metrics_sha256"], profiles_sha256=_sha(receipts))
    artifacts["pr57-evidence"]["sha256"] = {
        "config.json": _sha(config), "metrics.json": done["metrics_sha256"], "history.json": SHA,
        "profiles.json": done["profiles_sha256"]}
    phases = {}
    for label, steps in (("warm", 560), ("full", 568)):
        w = dict(steps=steps, elapsed_s=steps*.25+2, step_s=steps*.25, between_step_s=2, samples=155,
                 steps_with_samples=132, between_step_samples=3, max_gap_s=2, gaps_over_5s=0)
        for k in ("duty_pct", "hbm_pct", "tensorcore_pct"):
            w[k] = dict(median=40, pooled_median=40, spread_pp=2, slots=[39, 40, 40, 41])
        phases[label] = w
    return dict(done=done, trial_s=400, wandb=audit, xprof=dict(**ident, ranks=ranks), packages_sha256=SHA,
                monitor={role: phases})


def _history(arm, seed):
    j = wf.FIT.index(arm)
    for i in range(568):
        n = 4*(i % 4)
        x = i/568
        wave = math.sin(x*13+j+int(seed))
        active = n if arm in ("protect", "combined", "shuffled") else 0
        ce = 1.25-.2*x+.015*wave+.008*j
        cost = (.2+.1*j)*x+.01*(1+wave) if active else 0.
        soft = .75+.006*wave-.055*x+.004*j if arm in ("combined", "metric", "shuffled") else 0.
        yield dict(index=i, active=active, step_matches=10, pixels=1000+i, seconds=.25, wait=.0005,
                   task_ce=ce, grad_norm=.55+wave*.18+.04*j, protected=n, pair_loss=cost,
                   soft_loss=soft, anchor_cost=cost, task_total=ce+soft+.1*cost)


def _panel(s):
    order = list(wf.FIT) if s == "42" else list(reversed(wf.FIT))
    anchors = dict(images=18176, positive_images=1800, components=3408, hits=5200, overlap_hits=2530,
                   unchanged_hits=1400, unchanged_positive_images=137, bands=218112, positive_bands=3500,
                   unchanged_bands=215012, unchanged_positive_bands=400, mass=3408., shuffled_mass=3408.,
                   moved_mass=1800., overlap_mass=1608., unchanged_mass=875.)
    scores, transitions, pairs = {}, {}, {}
    for j, (arm, miou, lost, gained) in enumerate(zip(
        wf.ALL, (35., 35.84, 36.22, 35.38, 35.64, 35.16, 35.5, 35.43),
        (0, 680, 940, 570, 610, 205, 300, 500), (0, 910, 840, 320, 415, 120, 300, 510), strict=True,
    )):
        kept = 4000-lost
        transitions[arm] = dict(initially_covered=4000, retained=kept, lost=lost, newly_acquired=gained,
                                covered=kept+gained, retention=100*kept/4000)
        scores[arm] = dict(miou=miou+(int(s)-42)*.16, pixel_accuracy=70+j/10,
                           small_recall=45+j/20, crowded_recall=100*(kept+gained)/8489)
    for name in wf.PAIR_NAMES:
        pairs[name] = {}
        for k in wf.ENDPOINTS:
            values = transitions if k == "retention" else scores
            a, b = (values[arm][k] for arm in name.split("-"))
            d = a-b
            pairs[name][k] = dict(a=a, b=b, delta=d, low=d-.2, high=d+.2, adj_low=d-.3, adj_high=d+.3)
    return dict(order=order, score=scores, transitions=transitions, anchors=anchors, contrasts=pairs,
                jobs={a: _job(s, a, scores) for a in wf.JOBS}, history={a: list(_history(a, s)) for a in wf.FIT})


def _gate(data):
    return stats.decision({int(s): p["contrasts"] for s, p in data.items()})


@pytest.fixture
def study():
    data = {s: _panel(s) for s in wf.SEEDS}
    return dict(study=data, gate=_gate(data), commit=COMMIT, draws=20_000, bootstrap_seed=42)


def test_public_gallery(study, tmp_path, monkeypatch):
    p = study["study"]["42"]
    p["history"]["combined"][0].update(unix=123, root="/private_marker")
    p["jobs"]["smoke"]["xprof"]["private"] = "private_marker"
    warm = p["jobs"]["control"]["monitor"]["train"]["warm"]
    warm.update(steps_with_samples=0, samples=0)
    for k in ("duty_pct", "hbm_pct", "tensorcore_pct"):
        warm[k] = dict(median=None, spread_pp=None, pooled_median=None, slots=[None]*4)
    src, out = tmp_path/"study.json.gz", tmp_path/"gallery"
    src.write_bytes(gzip.compress(json.dumps(study).encode()))
    monkeypatch.setattr(sys, "argv", ["retention_figures.py", str(src), str(out)])
    wf.main()
    assert len(list(out.glob("*.png"))) == len(wf.PAGES) == 9
    for j, draw in enumerate(wf.PAGES, 1):
        with Image.open(out/f"{j:02d}-{draw.__name__}.png") as img:
            assert img.size == (2100, 1260)
            img.verify()
    assert len(re.findall(rb"/Type /Page\b", (out/"component-retention.pdf").read_bytes())) == 9
    for path in out.iterdir():
        assert b"private_marker" not in path.read_bytes()
    files = {}
    for path in out.glob("*.csv"):
        with path.open(newline="") as fp:
            files[path.stem] = list(csv.DictReader(fp))
    assert {k: len(v) for k, v in files.items()} == dict(
        scores=16, paired=250, gates=10, transitions=16, anchors=2, training=10, learning=5680,
        performance=12, monitor=72, runs=14, profiles=56)
    assert "unix" not in files["learning"][0]
    assert len({r["complete_sha256"] for r in files["runs"]}) == 14
    assert len({r["config_sha256"] for r in files["runs"]}) == 14
    assert len({r["profiles_sha256"] for r in files["runs"]}) == 14
    assert sum(r["primary"] == "True" for r in files["paired"]) == 4
    assert all("/pr57-evidence/" in r["evidence"] and "/xprof-profile/" in r["xprof"] for r in files["runs"])
    assert [r["arm"] for r in files["runs"][-5:]] == list(reversed(wf.FIT))
    assert len({r["xplane_sha256"] for r in files["profiles"]}) == 56
    assert sum(r["median"] == "" for r in files["monitor"]) == 3
    with pytest.raises(ValueError, match="fresh"):
        wf.render(study, out)


def test_transitions_and_frontiers_use_different_denominators(study):
    t = wf.tables(study)
    score = {r["method"]: r for r in t["scores"] if r["seed"] == "42"}
    same, more = score["combined"], score["shuffled"]
    assert same["retention"] == 100*3700/4000
    assert same["crowded_recall"] == score["frozen"]["crowded_recall"] == 100*4000/8489
    assert more["retention"] < same["retention"] and more["crowded_recall"] > same["crowded_recall"]
    assert same["frontier_retention"] and not same["frontier_crowded_recall"]
    assert score["frozen"]["frontier_retention"]
    assert not more["frontier_retention"]
    assert next(r["net"] for r in t["transitions"] if r["method"] == "shuffled") == 10


def test_training_means_and_support(study):
    from lookwhere.dense_retention_audit import check_rows

    history = study["study"]["42"]["history"]
    t = wf.tables(study)
    counts = [r["protected"] for r in history["combined"]]
    for a, rows in history.items():
        check_rows(a, rows, counts)
        row = next(r for r in t["training"] if r["seed"] == "42" and r["arm"] == a)
        assert row["pixel_ce"] == pytest.approx(sum(v["task_ce"]*v["pixels"] for v in rows)
                                                / sum(v["pixels"] for v in rows))
        assert row["mean_task_total"] == pytest.approx(row["mean_ce"]+row["mean_soft_loss"]+row["mean_weighted_anchor"])
        if a in ("control", "metric"):
            assert not row["active_components"] and row["cost_per_component"] is None
        else:
            assert row["active_components"] == t["anchors"][0]["components"] == 3408
            assert row["active_steps"] == 426
            assert row["cost_per_component"] == pytest.approx(sum(v["active"]*v["anchor_cost"] for v in rows)/3408)
            assert row["mean_weighted_anchor"] == pytest.approx(.1*sum(v["anchor_cost"] for v in rows)/568)


@pytest.mark.parametrize("pair,metric,field,check", [
    (wf.FROZEN, "miou", "adj_low", "miou_adj_low"),
    (wf.SHUFFLED, "retention", "adj_low", "retention_adj_low"),
    (wf.FROZEN, "crowded_recall", "low", "crowded_vs_frozen"),
])
def test_gate_boundaries_and_stale_decision(study, pair, metric, field, check):
    contrasts = study["study"]["43"]["contrasts"]
    assert contrasts[wf.FROZEN]["miou"]["delta"] == .50
    contrasts[wf.FROZEN]["crowded_recall"].update(low=-.50, adj_low=-.7)
    assert all(r["passed"] for r in wf.tables(study)["gates"])
    contrasts[pair][metric][field] = -.50000001 if field == "low" else 0.
    with pytest.raises(ValueError, match="joint decision"):
        wf.tables(study)
    study["gate"] = _gate(study["study"])
    t = wf.tables(study)
    assert [(r["seed"], r["check"]) for r in t["gates"] if not r["passed"]] == [("43", check)]
    fig = wf.decision(t)
    try:
        assert any("falls short" in tx.get_text() for tx in fig.texts)
    finally:
        wf.plt.close(fig)


@pytest.mark.parametrize("arm,index,key,value", [
    ("metric", 0, "protected", 1),
    ("control", 1, "active", 4),
    ("metric", 1, "anchor_cost", .4),
    ("protect", 2, "soft_loss", .2),
    ("shuffled", 1, "pair_loss", .2),
    ("combined", 1, "task_total", .5),
    ("combined", 1, "grad_norm", float("nan")),
])
def test_wrong_objective_or_support(study, arm, index, key, value):
    study["study"]["42"]["history"][arm][index][key] = value
    with pytest.raises(ValueError):
        wf.tables(study)


@pytest.mark.parametrize("change", [
    lambda p: p["order"].reverse(),
    lambda p: p["jobs"]["combined"]["monitor"]["train"]["warm"]["hbm_pct"].update(median=75),
    lambda p: p["jobs"]["combined"]["monitor"]["train"]["warm"].update(samples=1),
    lambda p: p["jobs"]["smoke"]["xprof"]["ranks"][2].update(min_step_events=0),
    lambda p: p["history"]["protect"][0].update(seconds=.28),
    lambda p: p["history"]["metric"][3].update(wait=.009),
    lambda p: p["jobs"]["shuffled"]["xprof"]["ranks"][1].update(trace_sha256="2"*64),
    lambda p: p["jobs"]["metric"]["wandb"].update(complete_sha256="3"*64),
    lambda p: p["jobs"]["smoke"]["wandb"]["artifacts"]["pr57-evidence"]["sha256"].pop("config.json"),
    lambda p: p["jobs"]["combined"]["done"]["metrics"].update({"eval/miou_pct": 35.6}),
    lambda p: p["jobs"]["targets"]["monitor"]["targets"]["warm"].update(step_s=1000),
    lambda p: p["transitions"]["grid"].update(lost=1),
    lambda p: p["transitions"]["combined"].update(retention=3700/8489*100),
    lambda p: p["anchors"].update(moved_mass=0),
    lambda p: p["anchors"].update(unchanged_bands=218112),
    lambda p: p["jobs"]["combined"]["done"]["config"].update(retention_band=8),
    lambda p: p["jobs"]["metric"]["wandb"]["artifacts"]["pr57-evidence"]["sha256"].update({"metrics.json": "1"*64}),
    lambda p: p["contrasts"].pop("combined-grid"),
    lambda p: p["contrasts"]["combined-frozen"]["miou"].update(b=.44),
    lambda p: p["jobs"]["combined"]["xprof"].update(arm="shuffled"),
    lambda p: p["jobs"]["control"]["xprof"]["ranks"].pop(),
    lambda p: p["jobs"]["protect"]["xprof"]["ranks"][0].update(
        xplane_sha256=p["jobs"]["targets"]["xprof"]["ranks"][0]["xplane_sha256"]),
    lambda p: p["jobs"]["smoke"]["wandb"].update(commit="8"*40),
    lambda p: p["jobs"]["metric"]["wandb"].update(history_sha256="b"*64),
    lambda p: p["jobs"]["combined"]["done"]["config"].update(study="pr55"),
    lambda p: p["jobs"]["targets"]["wandb"]["artifacts"]["pr57-evidence"].update(url="file:///private"),
    lambda p: p["jobs"]["combined"]["wandb"]["artifacts"].update(
        {"xprof-profile": p["jobs"]["shuffled"]["wandb"]["artifacts"]["xprof-profile"]}),
    lambda p: p["jobs"]["metric"]["done"].update(labels_sha256="c"*64),
    lambda p: p["jobs"]["targets"]["done"]["metrics"].update({"prep/warm_images_s": 1}),
])
def test_incomplete_or_mixed_study_leaves_no_output(study, tmp_path, change):
    change(study["study"]["42"])
    with pytest.raises(ValueError):
        wf.render(study, tmp_path/"partial")
    assert not list(tmp_path.iterdir())
