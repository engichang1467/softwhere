"""Closed, offline publication schema for the frozen and live credit studies.

Only reproduce the JSON that the measured writer and profile tools emit.
The caller authenticates the private files and the W&B readback independently.
"""

import hashlib
import json
import math
import re
from statistics import median

from .dense_credit_protocol import FROZEN, STUDIES


_COMMIT = "43f6baddc0320886433aa0f9ada10c8a696e19c3"
LIVE_MEASURED = "c583ad3669ad604064f18c21d9131d4600e02cee"
WEIGHT_MEASURED = "9712b2948645827f6688494cd4dac96ade2289b6"
PINS = {"pr54": _COMMIT, "pr55": LIVE_MEASURED, "pr56": WEIGHT_MEASURED,
        "pr57": "b33e9d521ded7521fde754315bff1251884293b4",
        "pr58": "669658d5ae1e3b0432f1f32894e94a830d10aff8"}
_BASES = ("https://forge.coreweave.com/wandb/cataluna84/softwhere",
          "https://wandb.ai/cataluna84/softwhere")
_CONFIG = dict(commit=_COMMIT, world_size=4, backend="tpu", batch=32, grid=37, resolution=518,
               maps=4, distance=2, patch_budget=72, loader="ray-cached", input_dtype="float32",
               extractor_amp="bfloat16", task="valid_pixel_ce", deadband=1e-6, gate_temperature=0.25,
               inference_batch=1, optimizer="AdamW", learning_rate=3e-5, weight_decay=0.01, clip=1.0)
_CONFIG_HASHES = {"train_order", "calibration_order", "initial_sha256", "readout_sha256",
                  "inputs_sha256", "lock_sha256", "registration_sha256"}
_TIMES = "first_s images_s ray_wait_s wall_s warm_images_s warm_s"
_COUNTS = ("accepted attempts changed changed_order conflict exchange_only excluded fallback legal "
           "no_neighbor replay_only reversed robust scored tie void")
_DELTAS = ("mean_abs_delta_ex_reversed mean_abs_delta_rp_reversed mean_delta_ex "
           "mean_delta_ex_accepted mean_delta_rp mean_delta_rp_accepted")


def _require(ok, reason):
    if not ok:
        # Never echo unexpected keys, paths, URLs or receipt values.
        raise ValueError(reason)


def _keys(obj, keys):
    _require(type(obj) is dict and all(type(k) is str for k in obj) and set(obj) == set(keys),
             "Unexpected or missing public fields")


def _fixed(obj, expected):
    for k, value in expected.items():
        _require(type(obj[k]) is type(value) and obj[k] == value, "Mismatched public metadata")


def _integer(value, minimum=0):
    _require(type(value) is int and minimum <= value <= 2**63 - 1, "Invalid public count")


def _number(value, minimum=0, maximum=math.inf):
    _require(type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum,
             "Invalid public number")


def _hashes(obj, keys):
    for key in keys:
        _require(type(obj[key]) is str and re.fullmatch("[0-9a-f]{64}", obj[key]), "Invalid SHA-256")


def _sha(obj):
    # Byte encoding of dense_audit.write_json, including its trailing newline.
    raw = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def _metrics(m, role):
    counts, numbers = set(), set()

    def fields(group, prefix, names):
        group.update(prefix + "/" + k for k in names.split())

    if role != "train":
        for part in ("primary", "full"):
            fields(counts, part, _COUNTS)
            fields(numbers, part, _DELTAS)
        fields(numbers, "prep", _TIMES)
    if role != "targets":
        fields(counts, "train", "active exposures pixels updates")
        fields(numbers, "train", _TIMES + " grad_max grad_mean matched_slots pair_loss task_ce")
        fields(counts, "eval", "agreed changed_orders changed_sets confirmed images margin_ties "
               "oracle_checks scenes crowded_hits crowded_images crowded_targets small_hits small_images small_targets")
        fields(numbers, "eval", "mean_changed_sites miou_pct pixel_accuracy_pct wall_s")
        if m["eval/confirmed"]:
            fields(numbers, "eval", "signed_margin replay_agreement_pct")
        for group in ("small", "crowded"):
            if m[f"eval/{group}_targets"]:
                numbers.add(f"eval/{group}_recall_pct")
    _keys(m, counts | numbers)
    for key in counts:
        _integer(m[key])
    for key in numbers:
        signed = "/mean_delta_" in key or key == "eval/signed_margin"
        _number(m[key], -math.inf if signed else 0, 100 if key.endswith("_pct") else math.inf)


def _monitor(monitor):
    _keys(monitor, ("samples", "span_s", "slots", "gaps_over_5s"))
    _integer(monitor["samples"], 1)
    _integer(monitor["gaps_over_5s"])
    _number(monitor["span_s"])
    slots = monitor["slots"]
    _require(type(slots) is list and len(slots) == 4, "Invalid monitor slots")
    fields = {s + "_" + k for s in ("median", "max") for k in ("hbm_pct", "tensorcore_pct", "duty_pct")}
    for index, slot in enumerate(slots):
        _keys(slot, fields | {"slot"})
        _fixed(slot, {"slot": index})
        for key in fields:
            _number(slot[key], 0, 100)


def _capture(capture, identity):
    fields = {"max_peak_hbm_gib", "median_duty_cycle_pct", "median_roofline_efficiency_pct"}
    _keys(capture, fields | set(identity) | {"figures", "monitor", "ranks"})
    _fixed(capture, identity)
    stem = "credit-{seed}-{role}-{arm}".format(**identity)
    figures = [stem + "-xprof.png"]
    if capture["monitor"] is not None:
        _monitor(capture["monitor"])
        figures.append(stem + "-monitor.png")
    _fixed(capture, {"figures": figures})
    ranks = capture["ranks"]
    _require(type(ranks) is list and len(ranks) == 4, "Expected four XProf ranks")
    counts = {"events", "min_step_events", "timeline_samples", "tpu_events"}
    numbers = set(("peak_hbm_gib hbm_capacity_gib peak_hbm_pct duty_cycle_pct profiled_p50_ms "
                   "peak_gflops peak_hbm_gib_s hbm_ridge_flop_byte hbm_intensity_flop_byte "
                   "measured_gflops hbm_gib_s hbm_bandwidth_pct roofline_efficiency_pct "
                   "compute_efficiency_pct").split())
    other = {"rank", "active", "include_infeed_outfeed", "bound_by", "largest_snapshot_allocation_bytes",
             "mxu_utilization_pct", "trace_sha256", "xplane_sha256"}
    profiles, files = [], {}
    for i, rank in enumerate(ranks):
        _keys(rank, counts | numbers | other)
        _fixed(rank, dict(rank=i, active=5, include_infeed_outfeed=True))
        _require(rank["bound_by"] in (None, "HBM", "Compute", "VMEM", "VMEM Read", "VMEM Write",
                                      "CMEM", "CMEM Read", "CMEM Write"), "Unknown roofline class")
        for key in counts:
            _integer(rank[key], 0 if key == "timeline_samples" else 1)
        for key in numbers:
            _number(rank[key])
        if rank["mxu_utilization_pct"] is not None:
            _number(rank["mxu_utilization_pct"], 0, 100)
        if rank["largest_snapshot_allocation_bytes"] is not None:
            _integer(rank["largest_snapshot_allocation_bytes"])
        _hashes(rank, ("xplane_sha256", "trace_sha256"))
        label = f"{identity['arm']}_r{i}"
        profiles.append(dict(rank=i, method=label, active=5, trace_sha256=rank["trace_sha256"],
                             xplane_sha256=rank["xplane_sha256"]))
        files[f"{label}/plugins/profile/capture/rank-{i}.xplane.pb"] = rank["xplane_sha256"]
    for key in fields:
        _number(capture[key])
        op, source = key.split("_", 1)
        _require(capture[key] == (max if op == "max" else median)(r[source] for r in ranks),
                 "Incorrect profile aggregate")
    return _sha(profiles), files


def _artifact(row, base, kind, name, files):
    _keys(row, ("name", "url", "files", "bytes", "sha256"))
    _integer(row["bytes"], 1)
    _require(type(row["name"]) is str and re.fullmatch(re.escape(name) + r":v(?:0|[1-9][0-9]*)", row["name"]),
             "Invalid artifact name or version")
    version = row["name"].split(":")[1]
    _fixed(row, dict(files=4, url=f"{base}/artifacts/{kind}/{name}/{version}"))
    _keys(row["sha256"], files)
    _fixed(row["sha256"], files)


def _validate(done, audit, capture):
    cfg = done["config"]
    seed, arm, role = cfg["seed"], cfg["arm"], cfg["role"]
    study = next((p for p in STUDIES if p.series == cfg.get("study", "pr54")), None)
    _require(type(seed) is int and seed in (42, 43) and study and arm in study.cells, "Invalid job identity")
    _require(role == (arm if arm in ("smoke", "targets") else "train"), "Invalid role")
    identity = dict(seed=seed, arm=arm, role=role)
    fixed = dict(_CONFIG, **identity, steps=10 if role == "smoke" else 568, cadence=study.period(arm))
    if study != FROZEN:
        fixed.update(study=study.series, commit=PINS[study.series])
    if study.series == "pr57":
        from .dense_retention_audit import CONFIG

        fixed.update(CONFIG)
    hashes = _CONFIG_HASHES | ({"labels_sha256"} if role == "train" else set())
    _keys(cfg, set(fixed) | hashes)
    _fixed(cfg, fixed)
    _hashes(cfg, hashes)
    if role == "train":
        _require(cfg["labels_sha256"] == done["labels_sha256"], "Different training labels")

    pins = {"metrics_sha256", "profiles_sha256", "history_sha256", "labels_sha256", "bindings_sha256"}
    if role != "targets":
        pins.update(("evaluation_sha256", "final_sha256", "selector_sha256"))
    _keys(done, pins | {"config", "artifacts", "metrics", "run_id", "url"})
    _hashes(done, pins)
    _metrics(done["metrics"], role)
    verify_evidence(done, audit, capture, identity, study, 20 if role == "smoke" else 568)


def verify_evidence(done, audit, capture, identity, study, steps):
    """Verify the common external links and capture hashes after study-specific checks."""
    cfg = done["config"]
    seed, arm = identity["seed"], identity["arm"]
    run_id = done["run_id"]
    _require(type(run_id) is str and re.fullmatch("[a-z0-9]{8}", run_id), "Invalid run ID")
    _require(done["url"] in [base + "/runs/" + run_id for base in _BASES], "Invalid run URL")
    base = done["url"].rsplit("/runs/", 1)[0]
    names = [f"credit-{seed}-{arm}-{run_id}", f"xprof-{run_id}"]
    _fixed(done, {"artifacts": names})
    profile_sha, planes = _capture(capture, identity)
    evidence = {"metrics.json": _sha(dict(config=cfg, metrics=done["metrics"])),
                "config.json": _sha(cfg), "profiles.json": profile_sha,
                "history.json": done["history_sha256"]}
    _fixed(done, dict(metrics_sha256=evidence["metrics.json"], profiles_sha256=profile_sha))

    expected = dict(identity, commit=cfg["commit"], run_id=run_id, url=done["url"],
                    summary_metrics=len(done["metrics"]), history_rows=steps,
                    complete_sha256=_sha(done), metrics_sha256=done["metrics_sha256"],
                    profiles_sha256=profile_sha, history_sha256=done["history_sha256"])
    _keys(audit, set(expected) | {"artifacts", "media"})
    _fixed(audit, expected)
    _keys(audit["media"], ("dashboard", "roofline"))
    _hashes(audit["media"], audit["media"])
    kinds = (f"{study.series}-evidence", "xprof-profile")
    _keys(audit["artifacts"], kinds)
    for kind, name, files in zip(kinds, names, (evidence, planes), strict=True):
        _artifact(audit["artifacts"][kind], base, kind, name, files)


def public_job(done: dict, audit: dict, capture: dict) -> tuple[dict, dict, dict]:
    """Return independent, schema-checked copies. Reject unknown fields at every level."""
    try:
        _validate(done, audit, capture)
        return tuple(json.loads(json.dumps(row, allow_nan=False)) for row in (done, audit, capture))
    except (KeyError, TypeError, OverflowError, RecursionError, AttributeError):
        raise ValueError("Malformed public credit job") from None
