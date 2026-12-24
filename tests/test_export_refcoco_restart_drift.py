"""Synthetic four-update comparison receipts. Never execute a model or an update."""
import json
import math

import pytest
import torch

pytest.importorskip("transformers")

from test_check_refcoco_precision import _get, _opt, _write, build  # noqa: F401
from tools import check_refcoco_precision as precision
from tools import compare_refcoco_restarts as compare
from tools import export_refcoco_restart_drift as drift
from tools import textaware_recovery_audit as rec


@pytest.fixture
def make_pair(tmp_path, monkeypatch, build):
    _, template, _ = build(arm="C")
    root = tmp_path / "PRIVATE_SENTINEL"
    monkeypatch.setattr(precision, "_history", lambda *args: {"metrics_sha256": "b"*64})

    def pair(start=2):
        contexts = []
        for side in drift.SIDES:
            run = root / side / "seed-42" / "seed-42-C"
            run.mkdir(parents=True)
            for u in range(1, 5):
                ck = _get(template)
                ck.update(step=u, grad_acc_steps=1)
                schedule = ck["schedule"]
                schedule.update(grad_acc_steps=1, updates=128, batch_size=8, engineering=True)
                weight = ck["resampler"]["project.linear_1.weight"]
                weight.fill_(u)
                opt, clock = _opt(ck["resampler"].values(), 128, u)
                ck.update(optimizer=opt.state_dict(), lr_scheduler=clock.state_dict())
                if side == "resumed" and u >= start:
                    weight.view(-1)[0] += 1e-5
                    m = ck["optimizer"]["state"][0]
                    m["exp_avg"].view(-1)[0] += .01
                    m["exp_avg_sq"].view(-1)[:2] += .001
                torch.save(ck, run / f"checkpoint_{u}.pt")
            p = dict(schedule, llm_revision=rec.QWEN3_REVISION, max_steps=128,
                     cross_attn_every_n_layers=4, xattn_heads=8, xattn_head_dim=64)
            contexts.append((run, p, "C", precision._head(schedule), schedule, None, "fp32"))
        points = [compare._point(contexts, u) for u in range(1, 5)]
        evidence = dict(seed=42, arm="C", engineering=True, world_size=4, master_version=1, horizon=128,
                        pause=1, pause_verified=True, updates=4, microbatches=4, pause_microbatches=1,
                        global_batch=8, effective_batch=8, effective_samples=32, per_rank_samples=8,
                        samples_before_pause=8, samples_after_pause=24, schedule_sha256=rec._sha(schedule),
                        selector_sha256=schedule["head"], manifest_sha256=schedule["audit"],
                        history_sha256=["a"*64]*2, history_differences=0,
                        state_exact=all(p["exact"] for p in points), checkpoints=points)
        _write(root / "state.json", evidence)
        return root
    return pair


def test_blind_export(make_pair, capsys):
    root = make_pair()
    assert drift.main(["--root", str(root)]) == 0
    raw = capsys.readouterr().out
    assert all(k not in raw for k in ("PRIVATE", "seed-", "resumed", "linear_1", "uninterrupted", "sha256", "a"*64))
    result = json.loads(raw)
    assert not result["checkpoints_exact"] and result["histories_exact"]
    assert result["all_bf16_cast_weights_exact"]
    first, *later = result["steps"]
    assert first["state_exact"] and first["relative_weight_l2"] is None
    assert first["fp32"]["overall"]["changed"] == 0
    for u, step in enumerate(later, 2):
        assert step["update"] == u and not step["state_exact"]
        stored = step["fp32"]
        assert [stored[k]["changed"] for k in drift.PARTS] == [1, 1, 2]
        assert stored["overall"]["changed"] == stored["overall"]["bit_changes"] == 4
        assert stored["overall"]["changed_tensors"] == 3
        assert stored["overall"]["elements"] == 3*stored["weights"]["elements"]
        assert stored["overall"]["max_abs"] == pytest.approx(.01, abs=1e-7)
        assert stored["overall"]["l2"] == pytest.approx(math.sqrt(1e-10 + .01**2 + 2*.001**2), abs=1e-7)
        assert step["max_weight_movement_l2"] == pytest.approx(math.sqrt(12)*(u-1), abs=1e-5)
        assert step["relative_weight_l2"] == stored["weights"]["l2"]/step["max_weight_movement_l2"]
        assert step["bf16_cast"]["weights"]["changed"] == 0
        assert step["bf16_cast"]["overall"]["changed"] == 3


def test_clean_match_and_history_only_difference(make_pair):
    root = make_pair(start=5)
    assert drift.export(root)["checkpoints_exact"]
    data = rec._json(root / "state.json")
    data.update(history_differences=1, history_sha256=["c"*64, "d"*64], state_exact=False)
    _write(root / "state.json", data)
    report = drift.export(root)
    assert report["checkpoints_exact"] and not report["histories_exact"]


def test_signed_zero_and_rounding():
    lhs = torch.tensor([0., 1., 3.])
    rhs = torch.tensor([-0., 1.0001, 3.])
    raw = drift._difference([lhs], [rhs], torch.float32)
    low = drift._difference([lhs], [rhs], torch.bfloat16)
    assert (raw["changed"], raw["bit_changes"]) == (1, 2)
    assert (low["changed"], low["bit_changes"]) == (0, 1)


@pytest.mark.parametrize("fault", ["pause", "moved", "history", "counts", "ordering", "changed", "missing",
                                    "hash", "aliased", "moment", "clock", "unverified", "nonfinite",
                                    "drift_ref", "history_digest", "bool_clock"])
def test_reject_invalid_evidence(make_pair, fault, capsys):
    root = make_pair(start=1 if fault == "moved" else 2)
    data = rec._json(root / "state.json")
    points = data["checkpoints"]
    path = root / "resumed" / "seed-42" / "seed-42-C" / "checkpoint_2.pt"
    if fault == "pause":
        data["pause"] = True
    elif fault == "history":
        data["history_differences"] = 1
    elif fault == "history_digest":
        data["history_sha256"] = ["", ""]
    elif fault == "bool_clock":
        points[0]["updates"] = True
    elif fault == "drift_ref":
        points[2]["drift"]["checkpoint_sha256"] = points[0]["uninterrupted"]["checkpoint_sha256"]
    elif fault == "counts":
        points[-1]["drift"]["exp_avg"]["changed"] = 0
    elif fault == "ordering":
        points.reverse()
    elif fault == "changed":
        points[1]["weights_exact"] = True
    elif fault == "missing":
        path.unlink()
    elif fault == "hash":
        points[1]["resumed"]["optimizer_sha256"] = "0"*64
    elif fault == "aliased":
        first = path.with_name("checkpoint_1.pt")
        first.unlink()
        first.hardlink_to(root / "uninterrupted" / "seed-42" / "seed-42-C" / first.name)
    elif fault in ("clock", "moment", "nonfinite"):
        state = _get(path)
        m = state["optimizer"]["state"][0]
        if fault == "clock":
            m["step"].fill_(1.)
        else:
            m["exp_avg"].fill_(math.nan if fault == "nonfinite" else 0.)
        torch.save(state, path)
    elif fault == "unverified":
        data["pause_verified"] = False
    _write(root / "state.json", data)
    assert drift.main(["--root", str(root)]) == 1
    assert json.loads(capsys.readouterr().out) == {"error": "invalid or incomplete restart evidence"}
