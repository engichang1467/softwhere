"""Synthetic aggregate-only tests for the PR55 public report."""

import csv
import gzip
import json
import math
import re
import sys

from PIL import Image
import pytest

from tools import live_figures as charts


def zeros(fields):
    return dict.fromkeys(fields.split(), 0)


def job(seed, arm):
    serial = int(seed)*100 + charts.JOBS.index(arm)
    run = f"{serial:08d}"
    url = "https://wandb.ai/cataluna84/softwhere"
    sha = "a"*64
    artifacts = {kind: {"name": f"{name}-{run}:v0", "url": f"{url}/artifacts/{kind}/{name}-{run}/v0"}
                 for kind, name in (("pr55-evidence", f"credit-{seed}-{arm}"), ("xprof-profile", "xprof"))}
    role = arm if arm in ("smoke", "targets") else "train"
    ident = dict(seed=int(seed), arm=arm, role=role)
    cfg = dict(**ident, study="pr55", commit=charts.PR55_MEASURED, initial_sha256=sha,
               readout_sha256=sha, train_order=sha, lock_sha256=sha, registration_sha256=sha)
    scale = 1.8 if arm in charts.LIVE else 1.
    prefix = "prep/" if arm == "targets" else "train/"
    metrics = {prefix+"wall_s": 200*scale, prefix+"images_s": 18176/(200*scale),
               prefix+"warm_images_s": 17920/(180*scale), prefix+"ray_wait_s": 1.3}
    if arm != "targets":
        metrics["eval/wall_s"] = 31.5
    done = dict(config=cfg, metrics=metrics, run_id=run, url=url+"/runs/"+run)
    for name in ("labels", "selector", "final", "evaluation", "metrics", "history", "profiles"):
        done[name+"_sha256"] = sha
    ranks = []
    for i in range(4):
        rank = zeros(charts.RANK)
        rank.update(rank=i, active=5, peak_hbm_gib=12.4, profiled_p50_ms=150.1, duty_cycle_pct=63.7,
                    mxu_utilization_pct=None, hbm_bandwidth_pct=16, compute_efficiency_pct=27.3,
                    roofline_efficiency_pct=44.1, include_infeed_outfeed=True, bound_by="HBM",
                    xplane_sha256=f"{serial*10+i:064x}", trace_sha256=f"{serial*10+i+1_000_000:064x}")
        ranks.append(rank)
    phases = {}
    for key, steps in (("warm", 560), ("full", 568)):
        w = dict(steps=steps, elapsed_s=184*scale, step_s=180*scale, between_step_s=4*scale,
                 max_between_step_s=.06, samples=260, steps_with_samples=213,
                 between_step_samples=4, max_gap_s=1, gaps_over_5s=0)
        for name in ("duty_pct", "tensorcore_pct", "hbm_pct"):
            w[name] = dict(median=51, spread_pp=2, pooled_median=51, slots=[50, 51, 51, 52])
        phases[key] = w
    readback = dict(**ident, artifacts=artifacts, run_id=run, url=done["url"], commit=cfg["commit"],
                    complete_sha256=sha, metrics_sha256=sha, history_sha256=sha, profiles_sha256=sha)
    return dict(done=done, wandb=readback, packages_sha256=sha, xprof=dict(**ident, ranks=ranks),
                monitor={"targets" if arm == "targets" else "train": phases})


def shadow(i):
    row = dict(index=i, update=i, task_pixels=10000, diagnostic_pixels=10000, task_ce=1.2,
               task_norm=.8, state_unchanged=1, seconds=2.3, wall_s=2.4, diagnostic_before_ce=1.21,
               diagnostic_control_ce=1.2, diagnostic_live_exchange_ce=1.199, diagnostic_live_replay_ce=1.19903)
    for s in ("frozen", "live"):
        row[s+"_accepted"], row[s+"_reversals"] = 21, 3
        for branch in ("exchange", "replay", "difference"):
            k = s+"_"+branch
            row[k+"_norm"] = .3+i/(2500 if s == "frozen" else 1200)
            row[k+"_cosine_valid"] = int(i != 136)
            row[k+"_cosine"] = .3-math.sin(i)/4 if i != 136 else 0.
            row[k+"_dot"] = .22
            row[k+"_loss"] = .7
    return row


def panel(seed):
    scores = {}
    for i, (a, miou) in enumerate(zip(charts.ALL, (36.2, 37.01, 37.12, 36.7, 36.5, 36.6, 36.4, 37.05))):
        scores[a] = dict(miou=miou+(.1 if seed == "43" else 0), pixel_accuracy=73+i/7,
                         small_recall=52+i/9, crowded_recall=48+i/10)
    contrasts = {}
    for pair in charts.PAIRS:
        a, b = pair.split("-")
        contrasts[pair] = {k: dict(a=scores[a][k], b=scores[b][k]) for k in charts.METRICS}
    for pair in (*contrasts, "interaction"):
        if pair == "interaction":
            contrasts[pair] = {k: dict(a=contrasts[charts.GAP][k]["delta"], b=contrasts[charts.OLD][k]["delta"])
                               for k in charts.METRICS}
        for r in contrasts[pair].values():
            d = r["a"] - r["b"]
            r.update(delta=d, low=d-.21, high=d+.21, adj_low=d-.32, adj_high=d+.32)

    primary = zeros(charts.COUNTS)
    primary.update(attempts=2272, accepted=1420, excluded=852, conflict=852, legal=1420, scored=1420,
                   changed=418, changed_order=418, exchange_only=83, replay_only=64, reversed=147, robust=138)
    live = {}
    for j, a in enumerate(charts.LIVE):
        r = {**primary, **zeros(charts.AUDIT)}
        r.update(flips=r.pop("reversed"), both=600, neither=673, frozen_accepted=1420, fresh_accepted=1234,
                 changed_sites=490, changed_slots=562,
                 original_same_slot=220, original_same_map=263, original_anywhere=358,
                 alternative_same_slot=83, alternative_same_map=113, alternative_anywhere=173,
                 original_eligible=1050, alternative_eligible=972, both_eligible=897,
                 same_pair=91, same_pair_accepted=60, exchange_flips=7, replay_flips=2+j,
                 repriced_legal=750, repriced_conflict=147, repriced_accepted=750,
                 repriced_exchange_flips=93, repriced_replay_flips=119, price_s=46.5, audit_s=52.3)
        live[a] = r
    history = {}
    for i, arm in enumerate(charts.FIT):
        history[arm] = [dict(index=t, task_ce=1.3-.01*i+.08*math.sin(t*.022), pair_loss=.7-.033*i if t%8 == 0 else 0.,
                             grad_norm=.17*i+.43+.15*math.sin(t*.1), active=20 if i and t%8 == 0 else 0,
                             step_matches=32 if t == 0 else 7, pixels=1024, seconds=.2+(arm in charts.LIVE and t%8 == 0)*.3,
                             wait=.001) for t in range(568)]
    n = 147 if seed == "42" else 157
    d = dict(images=2019, confirmed=n, contrasts={}, arms={
        a: dict(agreed=72, agreement_pct=7200/n, signed_margin=-.002, margin_ties=1) for a in charts.FIT
    })
    for name in ("replay_vs_exchange", "live_replay_vs_live_exchange"):
        d["contrasts"][name] = dict(
            agreement_pp=dict(delta=0, low=-1.5, high=1.2), signed_margin=dict(delta=0, low=-.1, high=.2),
            sites_confirmed=dict(denominator=n, changed_sets=118, changed_sets_pct=11800/n,
                                 changed_orders=119, order_only=1, mean_changed_sites=2., mean_changed_slots=5.),
            sites=dict(changed_sets=1201, changed_sets_pct=59.48, changed_orders=1234, order_only=33,
                       mean_changed_sites=2.3, mean_changed_slots=5.4))
    return dict(score=scores, contrasts=contrasts, diagnostics=d,
                order=list(charts.FIT if seed == "42" else charts.FIT[::-1]),
                labels=dict(primary=primary), live=live, history=history, shadow=[shadow(i) for i in charts.STEPS],
                jobs={arm: job(seed, arm) for arm in charts.JOBS})


@pytest.fixture
def study():
    data = {s: panel(s) for s in charts.SEEDS}
    gate = {"by_seed": {s: charts._flags(p) for s, p in data.items()}, "pass": True}
    return dict(commit=charts.PR55_MEASURED, draws=20000, bootstrap_seed=42, gate=gate, study=data)


def test_all_pages_and_tables(study, tmp_path, monkeypatch):
    panel42 = study["study"]["42"]
    panel42["history"]["live_exchange"][0].update(unix=123, path="/nonpublic_marker")
    panel42["jobs"]["smoke"]["done"]["config"]["private"] = "nonpublic_marker"
    job42 = panel42["jobs"]["live_replay"]
    job42["monitor"]["train"]["warm"]["tensorcore_pct"] = dict(
        median=None, spread_pp=None, pooled_median=None, slots=[None]*4)
    source, out = tmp_path/"study.json.gz", tmp_path/"gallery"
    source.write_bytes(gzip.compress(json.dumps(study).encode()))
    monkeypatch.setattr(sys, "argv", ["live_figures.py", str(source), str(out)])
    charts.main()
    pages = [f"{i:02d}-{draw.__name__}.png" for i, draw in enumerate(charts.PAGES, 1)]
    assert sorted(p.name for p in out.glob("*.png")) == pages
    assert len(re.findall(rb"/Type /Page\b", (out/"live-replay.pdf").read_bytes())) == len(pages)
    for name in pages:
        with Image.open(out/name) as im:
            assert im.size == (2100, 1260)
            im.verify()
    for path in out.iterdir():
        assert b"nonpublic_marker" not in path.read_bytes()

    def rows(path):
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    csvs = {p.stem: rows(p) for p in out.glob("*.csv")}
    assert {name: len(data) for name, data in csvs.items()} == dict(
        scores=16, gates=2, paired=128, probes=6, survival=4, shadow=10, learning=5680, margins=10,
        layouts=4, performance=12, monitor=72, runs=14, profiles=56)
    assert "unix" not in csvs["learning"][0]
    assert [r["confirmed"] for r in csvs["layouts"]] == ["147", "147", "157", "157"]
    assert csvs["layouts"][0]["confirmed_changed_sets"] == "118"
    assert csvs["layouts"][0]["signed_margin_low"] == "-0.1"
    assert csvs["shadow"][1]["live_difference_cosine"] == ""
    assert csvs["shadow"][0]["live_difference_cosine"] == "0.3"
    assert csvs["monitor"][34]["slot_0"] == csvs["monitor"][34]["median"] == ""
    assert len({r["xplane_sha256"] for r in csvs["profiles"]}) == 56
    assert all("/pr55-evidence/" in r["evidence"] for r in csvs["runs"])
    with pytest.raises(ValueError, match="fresh"):
        charts.render(study, out)


@pytest.mark.parametrize("key,comparison,metric,stat,limit,inclusive", [
    (name, pair, metric, field, threshold, op == "≥")
    for name, _, pair, metric, field, op, threshold in charts.RULES
])
def test_strict_and_inclusive_bounds(study, key, comparison, metric, stat, limit, inclusive):
    row = study["study"]["43"]
    assert charts._flags(row)["pass"]
    values = row["contrasts"][comparison][metric]
    for x, ok in ((limit, inclusive), (limit-1e-8, False), (limit+1e-8, True)):
        values[stat] = x
        assert charts._flags(row)[key] is ok
        assert charts._flags(row)["pass"] is ok


@pytest.mark.parametrize("change", [
    lambda p: p["history"]["exchange"].pop(),
    lambda p: p["order"].reverse(),
    lambda p: p["diagnostics"].update(confirmed=157),
    lambda p: p["contrasts"].pop("replay-grid"),
    lambda p: p["contrasts"]["interaction"]["miou"].update(a=1.23),
    lambda p: p["contrasts"][charts.GAP]["miou"].update(adj_low=100),
    lambda p: p["shadow"][1].update(index=128, update=128),
    lambda p: p["jobs"].pop("smoke"),
    lambda p: p["jobs"]["smoke"]["wandb"].update(commit="1"*40),
    lambda p: p["jobs"]["control"]["wandb"].update(history_sha256="c"*64),
    lambda p: p["jobs"]["live_exchange"]["xprof"].update(arm="live_replay"),
    lambda p: p["live"]["live_replay"].update(same_pair_accepted=1000),
    lambda p: p["shadow"][3].update(state_unchanged=0),
    lambda p: p["jobs"]["live_exchange"]["xprof"]["ranks"].pop(),
    lambda p: p["jobs"]["targets"]["done"]["metrics"].update({"prep/warm_images_s": 0}),
])
def test_no_partial_gallery_on_mismatched_cells(study, tmp_path, change):
    change(study["study"]["42"])
    with pytest.raises(ValueError):
        charts.render(study, tmp_path/"partial")
    assert not list(tmp_path.iterdir())


def test_seed_keys_and_decisions(study):
    assert charts.PR55_MEASURED == "c583ad3669ad604064f18c21d9131d4600e02cee"
    for row, key in ((study, "study"), (study["gate"], "by_seed")):
        row[key] = {int(seed): p for seed, p in row[key].items()}
    assert set(charts._validate(study)) == {"42", "43"}
    study["gate"]["by_seed"][43]["pass"] = False
    with pytest.raises(ValueError, match="Decision"):
        charts._validate(study)
    study["commit"] = "0"*40
    with pytest.raises(ValueError, match="Wrong PR55"):
        charts._validate(study)


def test_weights_conditional_rates_and_timings(study):
    data = study["study"]
    rows = [dict(task_ce=1, pixels=1, pair_loss=50, active=0), dict(task_ce=3, pixels=3, pair_loss=7, active=2)]
    assert list(charts._blocks(rows, "task_ce")) == [(2, 2.5)]
    assert list(charts._blocks(rows, "pair_loss")) == [(2, 7)]
    assert math.isnan(next(charts._blocks(rows[:1], "pair_loss"))[1])
    assert charts._pct(0, 0) == "—" and charts._pct(0, 3) == "0.0%"
    data["42"]["history"]["live_exchange"][0]["seconds"] = 1234
    timings = {r["arm"]: r for r in charts._timings(data) if r["seed"] == "42"}
    assert timings["control"]["shadow_s"] == 12
    assert timings["targets"]["scheduled_ms"] is None
    live = timings["live_exchange"]
    assert (live["price_s"], live["audit_s"]) == (46.5, 52.3)
    assert (live["scheduled_ms"], live["ordinary_ms"]) == (500, 200)
    assert live["warm_images_s"] == pytest.approx(17920/(180*1.8))


@pytest.mark.parametrize("from_,to", [
    ("credit-42-live_replay", "credit-43-live_replay"),
    ("credit-42-live_replay", "credit-42-replay"),
    ("wandb.ai", "wandb.ai.invalid"),
    ("/v0", "/v0?key=secret"),
    ("pr55-evidence", "pr54-evidence"),
    ("/v0", "/v1"),
])
def test_artifacts_match_arm_and_public_identity(study, from_, to):
    data = study["study"]
    artifact = data["42"]["jobs"]["live_replay"]["wandb"]["artifacts"]["pr55-evidence"]
    artifact["url"] = artifact["url"].replace(from_, to)
    with pytest.raises(ValueError, match="Unexpected evidence"):
        charts._jobs(data)
