"""The preflight may inspect the split. The smoke path cannot score validation."""

import hashlib
import json
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from lookwhere import dense_audit, dense_protocol, dense_replay
from lookwhere.dense_operating_point import BUDGETS, lock_operating_point


def _release(tmp_path, monkeypatch):
    for count, split in ((6, "training"), (2, "validation")):
        for name in ("images", "annotations"):
            (tmp_path / name / split).mkdir(parents=True)
        for i in range(count):
            key = f"ADE_{'train' if split == 'training' else 'val'}_{i:08d}"
            Image.new("RGB", (8, 8), (i * 30,) * 3).save(tmp_path / "images" / split / (key + ".jpg"))
            Image.new("L", (8, 8), i).save(tmp_path / "annotations" / split / (key + ".png"))
    monkeypatch.setitem(dense_audit.RELEASE_SIZES, "ade", (6, 2))
    monkeypatch.setattr(dense_audit, "verify_inputs", lambda root: json.loads(dense_protocol.PINS.read_bytes()))
    summary = dense_audit.run_audit(tmp_path, "ade", tmp_path / "audit", assets=tmp_path)
    monkeypatch.setattr(dense_protocol, "ADE_SHA256", summary["manifest_sha256"])
    return summary


def test_private_output_and_smoke_never_open_val(tmp_path, monkeypatch):
    summary = _release(tmp_path, monkeypatch)
    assert summary["overlap_count"] == 2
    assert not (tmp_path / "audit/manifest.json").stat().st_mode & 0o077
    with pytest.raises(FileExistsError):
        dense_audit.run_audit(tmp_path, "ade", tmp_path / "audit")
    (tmp_path / "images/validation").rename(tmp_path / "hidden")
    fitting_pool, held_out, _ = dense_protocol.load_splits(
        tmp_path, tmp_path / "audit", smoke=False, train_only=True)
    assert len(fitting_pool) == 6 and not held_out
    train, evaluation, hashes = dense_protocol.load_splits(tmp_path, tmp_path / "audit", smoke=True)
    assert len(train) == len(evaluation) == 2
    assert {r.id for r in train + evaluation} == {f"ADE_train_{i:08d}" for i in range(2, 6)}
    assert len({hashes[r.id] for r in train + evaluation}) == 4
    data = json.loads((tmp_path / "audit/manifest.json").read_bytes())
    dense_protocol.verify_local_files(train + evaluation, data, 0, 1)
    train[0].mask.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mask bytes"):
        dense_protocol.verify_local_files(train + evaluation, data, 0, 1)
    data["val"].pop()
    (tmp_path / "audit/manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="audit"):
        dense_protocol.load_splits(tmp_path, tmp_path / "audit", smoke=True)


def test_reject_partial_release_before_loading_assets(tmp_path, monkeypatch):
    _release(tmp_path, monkeypatch)
    monkeypatch.setitem(dense_audit.RELEASE_SIZES, "ade", (10, 2))
    with pytest.raises(ValueError, match="complete"):
        dense_audit.run_audit(tmp_path, "ade", tmp_path / "partial")
    assert not (tmp_path / "partial").exists()


def _register(root):
    pilot = [dict(split="train_development", arm=arm, seed=seed, k=k, miou_pct=40, median_ms=10)
             for arm in ("lookthere_native", "lookwhere", "lookwhere_d2", "softwhere")
             for seed in (42, 43) for k in ((219,) if arm == "lookthere_native" else BUDGETS)]
    (root / "pilot.json").write_text(json.dumps(pilot))
    groups = {"train": [dict(id=f"t{i}", partition=part) for i, part in enumerate(("fit", "calibration"))]}
    point = lock_operating_point(root / "pilot.json")
    evidence = {}
    for item, data in {
        "scene_manifest": dict(fit=["t0"], calibration=["t1"], pilot_sha256=point["input_sha256"]),
        "eligibility": dict(route="exploratory_only", reviewer="fixture", decision_date="2026-12-19"),
        "timing": dict(blocks=32, requests_per_block=32, batch=1),
        "offsets": dict(primary="native"), "checkpoint_rule": dict(selection="final"),
    }.items():
        path = root / f"{item}.json"
        path.write_text(json.dumps(data))
        evidence[item] = hashlib.sha256(path.read_bytes()).hexdigest()
    seal = dict(commit="a" * 40, ade_sha256=dense_protocol.ADE_SHA256, seeds=[42, 43], native_draws=3,
                precision="fp32-selector-bf16-extractor-fp32-readout", study_a_k=72,
                route="exploratory_only", groups_sha256=dense_audit.digest(groups), evidence=evidence, point=point)
    path = root / "registration.json"
    path.write_text(json.dumps(seal))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), seal["commit"], groups


def test_registrations_bind_external_digest_selection_and_evidence(tmp_path):
    path, digest, commit, groups = _register(tmp_path)
    seal = dense_protocol.verify_registration(path, digest, commit, groups)
    assert seal["route"] == "exploratory_only"
    with pytest.raises(ValueError, match="published"):
        dense_protocol.verify_registration(path, "0" * 64, commit, groups)
    with pytest.raises(ValueError, match="protocol"):
        dense_protocol.verify_registration(path, digest, "b" * 40, groups)
    with pytest.raises(ValueError, match="Split groups"):
        dense_protocol.verify_registration(path, digest, commit, {})
    (tmp_path / "timing.json").write_text('{"altered": true}')
    with pytest.raises(ValueError, match="timing"):
        dense_protocol.verify_registration(path, digest, commit, groups)
    _register(tmp_path)
    (tmp_path / "pilot.json").write_bytes((tmp_path / "pilot.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="Operating point"):
        dense_protocol.verify_registration(path, digest, commit, groups)


def test_exclude_linked_scenes_from_final_probe():
    train = [SimpleNamespace(id=f"t{i}") for i in range(3)]
    val = [SimpleNamespace(id="v")]
    groups = dict(train=[dict(id=f"t{i}", group_id=i, flags=[], partition=part)
                         for i, part in enumerate(("fit", "calibration", "excluded"))],
                  val=[dict(id="v", group_id=2, flags=["train_val_sha256"])])
    subset, donors = dense_protocol.group_splits(train, val, groups)
    assert subset == train[:2] and "t2" not in donors
    groups["train"][2]["partition"] = "fit"
    with pytest.raises(ValueError, match="leakage"):
        dense_protocol.group_splits(train, val, groups)


def test_fail_before_data_or_model_access_on_wrong_backend(monkeypatch):
    monkeypatch.setattr(dense_replay, "git_revision", lambda **kw: "c" * 40)
    ctx = SimpleNamespace(device=torch.device("cpu"), world_size=4)
    with pytest.raises(ValueError, match="four TorchTPU"):
        dense_replay._prepare(SimpleNamespace(mode="study-a"), ctx)


@pytest.mark.parametrize("opts", [["--budgets", "16", "16"], ["--chunk", "0"],
                                  ["--workers", "-1"], ["--profile"], ["--common", "--budgets", "128"]])
def test_invalid_cli_cannot_launch(opts):
    with pytest.raises(SystemExit):
        dense_replay.main(["smoke", "--output", "unused", *opts])


@pytest.mark.parametrize("mode,options", [
    ("study-a", ["--limit-fit", "32", "--limit-eval", "32"]),
    ("smoke", ["--registration", "unused"]),
    ("pilot", ["--registration-sha256", "fake"]),
    ("pilot", ["--limit-fit", "32"]),
    ("pilot", ["--limit-fit", "32", "--limit-eval", "1"]),
    ("pilot", ["--limit-fit", "32", "--limit-eval", "32", "--profile"]),
])
def test_limits_cannot_bypass_study_registration(mode, options):
    with pytest.raises(SystemExit):
        dense_replay.main([mode, "--output", "unused", *options])


@pytest.mark.parametrize("fails_here,fails_elsewhere", [(False, False), (True, False), (False, True)])
def test_distributed_audit_fails_together(monkeypatch, fails_here, fails_elsewhere):
    ctx = SimpleNamespace(enabled=True, rank=0, world_size=4, device=torch.device("cpu"))
    reduced = []

    def check(rows, source, rank, world):
        assert (rank, world) == (0, 4)
        if fails_here:
            raise ValueError("bad mask")

    def reduce(flag):
        reduced.append(flag.item())
        flag.add_(float(fails_elsewhere))

    monkeypatch.setattr(dense_replay, "verify_local_files", check)
    monkeypatch.setattr(dense_replay.dist, "all_reduce", reduce)
    if fails_here or fails_elsewhere:
        with pytest.raises(ValueError, match="bad mask" if fails_here else "Another rank"):
            dense_replay._verify_shared_files([], {}, ctx)
    else:
        dense_replay._verify_shared_files([], {}, ctx)
    assert reduced == [float(fails_here)]


@pytest.mark.parametrize("options", [
    [],
    ["--common", "--budgets", "72"],
    ["--budgets", "16", "72", "128", "136", "219"],
    ["--common", "--budgets", "72", "16", "128", "136", "219"],
])
def test_study_a_rejects_partial_or_reordered_matrix_before_init(monkeypatch, options):
    monkeypatch.setattr(dense_replay, "init_distributed", lambda: pytest.fail("Unexpected device init"))
    with pytest.raises(SystemExit):
        dense_replay.main(["study-a", "--output", "unused", *options])


def test_study_a_accepts_registered_matrix(monkeypatch):
    class InitReached(Exception):
        pass

    def abort():
        raise InitReached

    monkeypatch.setattr(dense_replay, "init_distributed", abort)
    with pytest.raises(InitReached):
        dense_replay.main(["study-a", "--output", "unused", "--common", "--profile",
                           "--budgets", "16", "72", "128", "136", "219"])


def test_calibration_figure_uses_image_bootstrap_metadata():
    from tools.dense_figures import interval_label

    report = {"bootstrap": {"unit": "image", "draws": 20_000, "nominal_ci": .95},
              "analysis": {"images": 2019, "scene_sensitivity": {"units": 2010},
                           "diagnostics": {"bootstrap": {"units": 1000}}}}
    label = interval_label(report)
    assert "20,000" in label and "2,019 images" in label
    assert "1,000" not in label and "2,010" not in label
    report["bootstrap"]["unit"] = "linked_scenes_and_donors"
    with pytest.raises(ValueError, match="paired image"):
        interval_label(report)


def _registered_panels(root, route):
    path, sha, commit, groups = _register(root)
    seal = json.loads(path.read_text())
    private = root / "confirmation.json"
    timed = [[i * 32 + j for j in range(32)] for i in range(32)]
    ids = ["first", "second", "third"]
    manifest = dict(route=route, accuracy=dict(ids=ids, scene_ids=["a", "b", "b"]),
                    latency=dict(ids=timed, scene_ids=timed))
    private.write_text(json.dumps(manifest))
    approval = dict(registration=path, expected_sha=sha, commit=commit, groups=groups,
                    manifest_path=private, inference_ids={})
    if route == "exploratory_only":
        return {}, {}, approval
    eligible = root / "eligibility.json"
    eligible.write_text(json.dumps(dict(
        route=route, reviewer="fixture", decision_date="2026-12-19", rights_verified=True,
        independence_verified=True, joint_power=0.82,
        sealed_manifest_sha256=hashlib.sha256(private.read_bytes()).hexdigest())))
    seal["route"] = route
    seal["evidence"]["eligibility"] = hashlib.sha256(eligible.read_bytes()).hexdigest()
    path.write_text(json.dumps(seal))
    approval["expected_sha"] = hashlib.sha256(path.read_bytes()).hexdigest()
    classes = 150 if route == "unseen_ade150" else 171
    accuracy, latency = {}, {}
    for seed in (42, 43):
        accuracy[seed], latency[seed], approval["inference_ids"][seed] = {}, {}, {}
        for arm, k in seal["point"]["locked_k"].items():
            key = approval["inference_ids"][seed][arm] = f"{seed}-{arm}"
            common = dict(inference_id=key, k=k)
            win = arm == "softwhere"
            counts = [[1] * classes, [1] * classes] if win else [[0] * classes, [2] * classes]
            if arm == "lookthere_native":
                counts = [counts] * 3
            accuracy[seed][arm] = dict(**common, **manifest["accuracy"], counts=[counts] * len(ids))
            if arm not in {"softwhere_d2", "single_exchange"}:
                latency[seed][arm] = dict(**common, **manifest["latency"], ms=[[1 if win else 2] * 32] * 32)
    return accuracy, latency, approval


@pytest.mark.parametrize("route", ["unseen_ade150", "coco_stuff_transfer"])
def test_registered_panels_require_the_full_sealed_samples(tmp_path, route):
    from lookwhere.dense_decision import decide_registered_confirmation

    a, t, approved = _registered_panels(tmp_path, route)
    result = decide_registered_confirmation(a, t, **approved)
    assert result["scope"] == "registered_panels" and result["passed"]
    assert result["registration_sha256"] == approved["expected_sha"]
    assert "first" not in json.dumps(result)
    # Even an identical truncation of every arm, in both seeds, must fail.
    for records in a.values():
        for row in records.values():
            for key in ("ids", "scene_ids", "counts"):
                row[key] = row[key][:2]
    with pytest.raises(ValueError, match="accuracy panel"):
        decide_registered_confirmation(a, t, **approved)


def test_registry_denies_swapped_timing_changed_manifest_and_exploratory_route(tmp_path):
    from lookwhere.dense_decision import decide_registered_confirmation

    a, t, approved = _registered_panels(tmp_path, "unseen_ade150")
    for records in t.values():
        for row in records.values():
            row["ids"] = row["ids"][::-1]
            row["scene_ids"] = row["scene_ids"][::-1]
    with pytest.raises(ValueError, match="latency panel"):
        decide_registered_confirmation(a, t, **approved)
    approved["manifest_path"].write_text("{}")
    with pytest.raises(ValueError, match="Digest differs"):
        decide_registered_confirmation(a, t, **approved)
    a, t, approved = _registered_panels(tmp_path, "exploratory_only")
    with pytest.raises(ValueError, match="Exploratory"):
        decide_registered_confirmation(a, t, **approved)
