"""Synthetic credit receipts only. No host archives, model imports or W&B."""

import hashlib
import json

import pytest

from lookwhere.dense_credit_protocol import WEIGHT
from lookwhere.dense_credit_public import PINS, public_job


def sha(value):
    return hashlib.sha256((json.dumps(value, sort_keys=True, indent=2) + "\n").encode()).hexdigest()


def metrics(role):
    result = {}
    timing = "wall_s images_s first_s warm_s warm_images_s ray_wait_s"

    def add(group, names):
        result.update({group + "/" + name: 1 for name in names.split()})

    if role != "train":
        add("prep", timing)
        for part in ("primary", "full"):
            add(part, "attempts accepted excluded changed changed_order conflict exchange_only "
                "fallback legal no_neighbor replay_only reversed robust scored tie void "
                "mean_delta_ex mean_delta_rp mean_delta_ex_accepted mean_delta_rp_accepted "
                "mean_abs_delta_ex_reversed mean_abs_delta_rp_reversed")
    if role != "targets":
        add("train", timing + " updates exposures active pixels task_ce pair_loss matched_slots grad_mean grad_max")
        add("eval", "images scenes oracle_checks miou_pct pixel_accuracy_pct changed_orders "
            "changed_sets mean_changed_sites confirmed agreed margin_ties wall_s")
        for key in ("small", "crowded"):
            for suffix in ("images", "targets", "hits", "recall_pct"):
                result[f"eval/{key}_{suffix}"] = 1
        if role == "smoke":
            result["eval/confirmed"] = 0
            result["eval/crowded_targets"] = 0
            del result["eval/crowded_recall_pct"]
        else:
            result.update({"eval/signed_margin": -0.01, "eval/replay_agreement_pct": 50.0})
    return result


def job(seed=43, arm="replay", monitor=True, legacy=False, protocol=None):
    role = arm if arm in ("targets", "smoke") else "train"
    identity = dict(seed=seed, role=role, arm=arm)
    stored = "a" * 64
    cfg = dict(identity, commit="43f6baddc0320886433aa0f9ada10c8a696e19c3", world_size=4,
               steps=10 if role == "smoke" else 568, backend="tpu", batch=32,
               train_order=stored, calibration_order=stored, initial_sha256=stored,
               readout_sha256=stored, inputs_sha256=stored, lock_sha256=stored,
               registration_sha256=stored, grid=37, resolution=518, maps=4, distance=2,
               patch_budget=72, loader="ray-cached", input_dtype="float32", extractor_amp="bfloat16",
               task="valid_pixel_ce", deadband=1e-6, gate_temperature=0.25, inference_batch=1,
               optimizer="AdamW", learning_rate=3e-5, weight_decay=0.01, clip=1.0,
               cadence=0 if role != "train" or arm == "control" else 1 if arm.endswith("1") else 8)
    if protocol is not None:
        cfg.update(study=protocol.series, commit=PINS[protocol.series], cadence=protocol.period(arm))
    if role == "train":
        cfg["labels_sha256"] = stored
    stem = f"credit-{seed}-{role}-{arm}"
    capture = dict(identity, figures=[stem + "-xprof.png"], ranks=[], max_peak_hbm_gib=5.,
                   median_duty_cycle_pct=25., median_roofline_efficiency_pct=45., monitor=None)
    if monitor:
        capture["figures"].append(stem + "-monitor.png")
        capture["monitor"] = dict(samples=3, span_s=1., gaps_over_5s=0, slots=[
            dict(slot=i, max_duty_pct=40., median_duty_pct=12., max_tensorcore_pct=50.,
                 median_tensorcore_pct=9., max_hbm_pct=34., median_hbm_pct=7.) for i in range(4)])
    proof, planes = [], {}
    for rank in range(4):
        label = f"{arm}_r{rank}"
        receipt = dict(rank=rank, active=5, trace_sha256=sha(rank), xplane_sha256=sha(label))
        proof.append(dict(receipt, method=label))
        planes[f"{label}/plugins/profile/capture/rank-{rank}.xplane.pb"] = sha(label)
        capture["ranks"].append(dict(
            receipt, duty_cycle_pct=25., mxu_utilization_pct=None, peak_hbm_gib=5.,
            hbm_capacity_gib=32., peak_hbm_pct=15.625, timeline_samples=0,
            largest_snapshot_allocation_bytes=None, events=250, tpu_events=180,
            min_step_events=8, profiled_p50_ms=31., include_infeed_outfeed=True,
            bound_by="HBM", peak_gflops=500., peak_hbm_gib_s=45., hbm_ridge_flop_byte=12.,
            hbm_intensity_flop_byte=8., measured_gflops=10., hbm_gib_s=5.,
            hbm_bandwidth_pct=10., roofline_efficiency_pct=45., compute_efficiency_pct=2.))
    base = "https://wandb.ai" if legacy else "https://forge.coreweave.com/wandb"
    base += "/cataluna84/softwhere"
    run_id = "test1234"
    names = [f"credit-{seed}-{arm}-{run_id}", f"xprof-{run_id}"]
    m = metrics(role)
    url = f"{base}/runs/{run_id}"
    hashes = dict(metrics_sha256=sha(dict(config=cfg, metrics=m)), profiles_sha256=sha(proof),
                  history_sha256=stored)
    done = dict(hashes, config=cfg, metrics=m, run_id=run_id, url=url, artifacts=names,
                bindings_sha256=stored, labels_sha256=stored)
    if role != "targets":
        done.update(evaluation_sha256=stored, selector_sha256=stored, final_sha256=stored)
    audit = dict(identity, **hashes, run_id=run_id, url=url, commit=cfg["commit"], artifacts={},
                 complete_sha256=sha(done), summary_metrics=len(m), history_rows=20 if role == "smoke" else 568,
                 media=dict(roofline=stored, dashboard=sha("dashboard")))
    files = {k.removesuffix("_sha256") + ".json": v for k, v in hashes.items()}
    files["config.json"] = sha(cfg)
    for kind, name, members in zip((cfg.get("study", "pr54") + "-evidence", "xprof-profile"), names, (files, planes), strict=True):
        audit["artifacts"][kind] = dict(name=name + ":v2", url=f"{base}/artifacts/{kind}/{name}/v2",
                                        files=4, bytes=812, sha256=members)
    return done, audit, capture


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("arm", ["smoke", "targets", "control", "exchange", "replay", "exchange1", "replay1"])
def test_public_job_lossless(seed, arm):
    rows = job(seed, arm, monitor=seed == 42, legacy=seed == 43)
    result = public_job(*rows)
    assert type(result) is tuple and result == rows
    assert json.dumps(result, allow_nan=False) == json.dumps(rows)
    result[2]["ranks"][0]["duty_cycle_pct"] = 9
    assert rows[2]["ranks"][0]["duty_cycle_pct"] == 25


@pytest.mark.parametrize("path,value", [
    ((0, "config", "loader"), "/private/value"),
    ((0, "config", "inputs_sha256"), "G"*64),
    ((0, "config", "labels_sha256"), "b"*64),
    ((0, "config", "cadence"), 1),
    ((0, "metrics", "eval/signed_margin"), "/private/value"),
    ((0, "metrics", "eval/confirmed"), True),
    ((0, "metrics", "eval/miou_pct"), float("nan")),
    ((0, "artifacts", 1), "xprof-wrong"),
    ((0, "url"), "https://wandb.ai/cataluna84/softwhere/runs/test1234?private=value"),
    ((1, "media", "dashboard"), "f"*64 + "\n"),
    ((1, "history_rows"), 567),
    ((1, "complete_sha256"), "0"*64),
    ((1, "artifacts", "pr54-evidence", "name"), "credit-43-replay-test1234:latest"),
    ((1, "artifacts", "xprof-profile", "bytes"), -1),
    ((1, "artifacts", "xprof-profile", "files"), 3),
    ((1, "artifacts", "pr54-evidence", "sha256", "history.json"), "b"*64),
    ((2, "figures", 0), "../private.png"),
    ((2, "monitor", "slots", 1, "slot"), 0),
    ((2, "monitor", "slots", 0, "max_duty_pct"), float("inf")),
    ((2, "ranks", 0, "active"), 4),
    ((2, "ranks", 1, "bound_by"), "/private/value"),
    ((2, "ranks", 2, "xplane_sha256"), "f"*64),
    ((2, "ranks", 3, "trace_sha256"), "f"*64),
    ((2, "ranks", 0, "mxu_utilization_pct"), "hidden"),
    ((2, "ranks", 3, "rank"), 2),
    ((2, "median_duty_cycle_pct"), 5.),
])
def test_reject_malformed_fields(path, value):
    rows = job()
    target = rows
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    with pytest.raises(ValueError) as caught:
        public_job(*rows)
    assert "private" not in str(caught.value)


def test_no_unexpected_fields_at_any_depth():
    rows = job()

    def check(item):
        if isinstance(item, dict):
            item["/private/unexpected"] = "secret"
            with pytest.raises(ValueError):
                public_job(*rows)
            del item["/private/unexpected"]
            for child in item.values():
                check(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check(child)

    check(rows)


@pytest.mark.parametrize("attack", ["base", "version", "domain", "extra", "path", "media"])
def test_identity_and_membership(attack):
    done, audit, capture = job()
    art = audit["artifacts"]["xprof-profile"]
    if attack == "base":
        art["url"] = art["url"].replace("/softwhere/", "/other/")
    elif attack == "version":
        art["url"] = art["url"].replace("/v2", "/v3")
    elif attack == "domain":
        done["url"] = audit["url"] = done["url"].replace(".com/", ".com.example/")
        audit["complete_sha256"] = sha(done)
    elif attack == "extra":
        audit["artifacts"]["pr54-evidence"]["sha256"]["selector.pt"] = "d"*64
    elif attack == "path":
        key = next(iter(art["sha256"]))
        art["sha256"]["../" + key] = art["sha256"].pop(key)
    else:
        audit["media"].clear()
    with pytest.raises(ValueError):
        public_job(done, audit, capture)


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("arm", WEIGHT.cells)
def test_weight_receipts_are_study_specific(seed, arm):
    rows = job(seed, arm, protocol=WEIGHT)
    assert public_job(*rows) == rows
    rows[1]["artifacts"]["pr55-evidence"] = rows[1]["artifacts"].pop("pr56-evidence")
    with pytest.raises(ValueError):
        public_job(*rows)


def test_weight_receipts_reject_live_cadence_even_when_rehashed():
    class Counterfeit:
        series = WEIGHT.series

        @staticmethod
        def period(arm):
            return 8

    rows = job(43, "flip_replay", protocol=Counterfeit)
    with pytest.raises(ValueError):
        public_job(*rows)
