"""The supplemental pass checks parity. It contributes no ordinary latency rows."""

from contextlib import nullcontext
from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_physical_audit as audit, wandb_xprof
from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_physical import METHODS, feature_hash
from lookwhere.dense_physical_audit import check_prediction, configuration, grid_report


def base(seed):
    return dict(role="A", preflight=False, reference_sha256="sha", seed=seed)


def test_two_jobs_cover_all_arms_once_and_pair_physical_widths_on_each_chip():
    seen = {}
    for seed in (42, 43):
        a, b = [configuration(base(seed), role, "rev") for role in ("C", "D")]
        names, other = a["profile_by_rank"], b["profile_by_rank"]
        assert sorted(names + other) == sorted(METHODS)
        assert a["grid_method"] == "grid64" and b["grid_method"] == "grid72"
        assert not a["timed_scenes"] and not b["timed_scenes"]
        for rank, (one, two) in enumerate(zip(names, other, strict=True)):
            assert one.split("_")[0][:4] == two.split("_")[0][:4]
            assert {one[-2:], two[-2:]} == {"64", "72"}
            for method in (one, two):
                assert seen.get(method) != rank
                seen[method] = rank
    for changed in (dict(preflight=True), dict(role="B"), dict(reference_sha256=None)):
        with pytest.raises(ValueError):
            configuration({**base(42), **changed}, "C", "rev")


def test_cache_check_rejects_mode_token_or_mask_changes():
    ids = np.arange(64)
    feats = torch.ones(1, 64, 8)
    fast = torch.zeros(1, 518, 518, dtype=torch.uint8)
    live = fast.long()
    ref = (ids, feature_hash(feats), sha256(fast.numpy()).hexdigest())
    check_prediction(ids, feats, fast, live, ref)
    for args in ((ids[::-1], feats, fast, live), (ids, feats * 0, fast, live),
                 (ids, feats, fast, live + 1), (ids, feats, fast + 1, live + 1)):
        with pytest.raises(ValueError, match="changed"):
            check_prediction(*args, ref)


def test_grid_digests_match_every_rank_and_image(tmp_path):
    cfg = configuration(base(42), "C", "rev")
    values = np.arange(2019 * 8).reshape(2019, 8).astype(str)
    sites = np.zeros((2019, 8, 72), dtype=np.int64)
    truth = {"masks": values, "features": values, "sites": sites}
    for rank in range(4):
        rows = values[rank::4, METHODS.index("grid64")].tolist()
        stamp = digest([(rank + i * 4, [0] * 64, v, v, v) for i, v in enumerate(rows)])
        write_json(tmp_path / f"grid-{rank}.json",
                   dict(rank=rank, rows=len(rows), identity=digest(cfg), grid="grid64",
                        observed=stamp, interval=[1, 10]))
    check = grid_report(tmp_path, cfg, truth, {})
    assert check["metrics"]["audit/verified_masks"] == 2019
    assert check["metrics"]["audit/timed"] == 0
    values[-1, -2] = "swapped"
    with pytest.raises(ValueError, match="full pass"):
        grid_report(tmp_path, cfg, truth, {})


def test_launch_records_only_the_known_verification_mode(monkeypatch):
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_physical_replay.sh")
    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    for role in ("C", "D"):
        monkeypatch.setattr(sys, "argv", ["dense_physical_run.py", "--seed", "43",
                                          "--audit", role, "--source", "private"])
        meta = wandb_xprof._launch_metadata()
        assert meta["launch_command"] == "./tpu/run_physical_replay.sh 43 " + role
        assert "private" not in meta["script_command"]


@pytest.mark.parametrize(("flags", "role"), [
    (["--preflight"], None), (["--reference"], None), (["--source", "ref"], None),
    (["--rotate", "--source", "ref"], None), (["--audit", "C", "--source", "ref"], "C"),
    (["--audit", "D", "--source", "ref"], "D"),
])
def test_audit_role_does_not_overwrite_dataset_path(monkeypatch, tmp_path, flags, role):
    from lookwhere import dense_physical_run as engine

    args = []
    monkeypatch.setattr(engine, "init_distributed", lambda: None)
    monkeypatch.setattr(engine, "cleanup_distributed", lambda: None)
    monkeypatch.setattr(engine.os, "umask", lambda _: None)
    monkeypatch.setattr(engine, "execute", lambda cfg, _: args.append(cfg))
    monkeypatch.setattr(sys, "argv", ["dense_physical_run.py", "--seed", "42", "--archives",
                                      str(tmp_path), "--output", str(tmp_path / "out"), *flags])
    engine.main()
    assert args[0].audit == tmp_path / "ade-audit"
    assert args[0].audit_role == role


@pytest.mark.parametrize("flags", [["--preflight"], ["--reference"], ["--rotate", "--source", "ref"]])
def test_audit_does_not_accept_primary_modes(monkeypatch, tmp_path, flags):
    from lookwhere import dense_physical_run as engine

    monkeypatch.setattr(engine, "init_distributed", lambda: pytest.fail("accepted invalid launch"))
    monkeypatch.setattr(sys, "argv", ["dense_physical_run.py", "--seed", "43", "--audit", "C",
                                      "--output", str(tmp_path / "out"), *flags])
    with pytest.raises(SystemExit, match="2"):
        engine.main()


@pytest.mark.parametrize("mutation", ["omit", "duplicate", "swap", "live", "clock"])
def test_grid_report_detects_partial_or_reordered_observations(mutation, tmp_path):
    cfg = configuration(base(42), "C", "rev")
    sites = np.zeros((2019, 8, 72), dtype=np.int64)
    truth = {"sites": sites, "features": np.full((2019, 8), "hash"),
             "masks": np.full((2019, 8), "mask")}
    observed = [(i, [0] * 64, "hash", "mask", "mask") for i in range(0, 2019, 4)]
    if mutation == "omit":
        observed.pop()
    if mutation == "duplicate":
        observed[-1] = observed[0]
    if mutation == "swap":
        observed[1], observed[2] = observed[2], observed[1]
    if mutation == "live":
        observed[0] = (*observed[0][:-1], "different")
    write_json(tmp_path / "grid-0.json", dict(rank=0, rows=505, identity=digest(cfg), grid="grid64",
               observed=digest(observed), interval=[1, 1] if mutation == "clock" else [1, 2]))
    with pytest.raises(ValueError, match="full pass"):
        grid_report(tmp_path, cfg, truth, {})


def test_profile_matches_actual_masks_and_sites_in_warm_order(tmp_path):
    cfg = configuration(base(42), "D", "rev")
    keys = list(range(8))
    plan = {"warm": keys[::-1]}
    sites = np.arange(8 * 8 * 72).reshape(8, 8, 72)
    masks = np.arange(8 * 8).reshape(8, 8).astype(str)
    truth = {"sites": sites, "masks": masks}
    grid = {"grid_windows_ns": [[10, 11]] * 4}
    for rank, name in enumerate(cfg["profile_by_rank"]):
        observed = [(sites[i, METHODS.index(name), :int(name[-2:])].tolist(),
                     masks[i, METHODS.index(name)]) for i in plan["warm"]]
        write_json(tmp_path / f"capture-{rank}.json",
                   dict(rank=rank, method=name, interval=[20 + 2 * rank, 21 + 2 * rank],
                        identity=digest(cfg), precision="highest", observed=digest(observed)))
    rec = audit.profile_checks(tmp_path, plan, cfg, truth, keys, grid)
    assert len(set(rec["capture_receipts"])) == 4
    for changed in ({"masks": masks[::-1]}, {"sites": sites + 1}):
        with pytest.raises(ValueError, match="isolated profile"):
            audit.profile_checks(tmp_path, plan, cfg, {**truth, **changed}, keys, grid)


@pytest.mark.parametrize("invalid", [None, "warm_shape", "active_dtype", "device"])
def test_isolated_profile_forces_highest_and_restores_caller_precision(monkeypatch, tmp_path, invalid):
    seen = []
    ctx = SimpleNamespace(is_main=True, rank=0, device="cpu", enabled=False)
    records = [SimpleNamespace(id=i) for i in range(8)]
    cfg = configuration(base(42), "C", "rev")

    class Capture:
        def step_context(self, i, label):
            assert 3 <= i < 8
            return nullcontext()

        def log_to_wandb(self, *args, **kwargs):
            pass

    def request(rgb, key, target):
        seen.append((key, torch.get_float32_matmul_precision()))
        mask = torch.full((1, 518, 518), key, dtype=torch.uint8)
        if invalid == "warm_shape" and key == 0:
            mask = mask.flatten()
        if invalid == "active_dtype" and key == 7:
            mask = mask.view(torch.int8)
        if invalid == "device" and key == 5:
            mask = mask.to("meta")
        return np.arange(64), mask

    monkeypatch.setattr(wandb_xprof, "XProfCapture", lambda *a, **k: nullcontext(Capture()))
    monkeypatch.setattr(audit, "_rgb", lambda r: r.id)
    monkeypatch.setattr(audit, "synchronize", lambda _: None)
    monkeypatch.setattr(audit, "_barrier", lambda _: None)
    monkeypatch.setattr(audit, "owner_turn", lambda _, i, rank, sig: nullcontext(i == rank))
    prior = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("medium")
        check = pytest.raises(ValueError, match="CPU uint8") if invalid else nullcontext()
        with check:
            audit.isolated_profiles(ctx, tmp_path, None, request, records, {"warm": list(range(8))}, cfg)
        assert (tmp_path / "capture-0.json").exists() == (invalid is None)
        assert torch.get_float32_matmul_precision() == "medium"
        assert seen == [(i, "highest") for i in range(8)]
    finally:
        torch.set_float32_matmul_precision(prior)
