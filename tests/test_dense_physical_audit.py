"""The supplemental pass checks parity. It contributes no ordinary latency rows."""

from hashlib import sha256
import sys

import numpy as np
import pytest
import torch

from lookwhere import wandb_xprof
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
    truth = {"masks": values, "features": values}
    for rank in range(4):
        rows = values[rank::4, METHODS.index("grid64")]
        stamp = digest(rows.tolist())
        write_json(tmp_path / f"grid-{rank}.json",
                   dict(rank=rank, rows=len(rows), identity=digest(cfg), grid="grid64",
                        masks=stamp, features=stamp))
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
