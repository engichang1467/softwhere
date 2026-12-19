"""CPU checks for H5 recovery and compatibility with the original version-1 protocol."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from threading import Barrier

import pytest
import torch

from lookwhere import imagenet_recovery as recovery
from lookwhere.device_utils import DistributedContext
from tpu.rank_checkpoint import state_digest


LEGACY = dict(seed=42, batch_per_rank=16)
H5 = dict(seed=42, recipe="h5-b128", batch_per_rank=32)
WARM, FINAL = 150_150, 350_350


def _ctx(rank=0, world=1):
    return DistributedContext(world > 1, rank, rank, world, None, torch.device("cpu"))


def _fit(seed=7):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
    model.temperature = 1.
    return model, tuple(torch.optim.AdamW(layer.parameters(), lr=.01, foreach=False) for layer in model)


def _update(model, opts):
    model.zero_grad(set_to_none=True)
    model(torch.ones(3, 2)).square().mean().backward()
    for opt in opts:
        opt.step()
    return state_digest(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts]))


def test_legacy_protocol_unchanged():
    # Captured from the pre-H5 implementation for this synthetic layout.
    assert recovery._protocol(*_fit(), LEGACY, _ctx()) == (
        "09179d23fd9e1b6440a1f4dbace58f6c457840d5fa22d55a5bf05546581be4e7")


def test_h5_milestones_and_next_update(tmp_path):
    model, opts = _fit()
    root = tmp_path / "recovery"
    assert recovery.restore(tmp_path, model, opts, H5, _ctx()) == 0
    model[0].requires_grad_(False)
    for step in (WARM - 1, WARM):
        _update(model, opts)
        recovery.save(tmp_path, model, opts, step, H5, _ctx())
        assert (root / "warmup.pt").exists() == (step == WARM)
    warm = sha256((root / "warmup.pt").read_bytes()).hexdigest()
    restored = _fit(seed=11)
    assert recovery.restore(tmp_path, *restored, H5, _ctx()) == WARM
    assert not restored[1][0].state and restored[1][1].state
    model[0].requires_grad_(True)
    assert _update(model, opts) == _update(*restored)

    # The original warmup update must not replace the H5 milestone.
    for step in (WARM + 1, 300_285, FINAL - 1, FINAL):
        model.temperature = .3
        _update(model, opts)
        recovery.save(tmp_path, model, opts, step, H5, _ctx())
        assert (root / "final.pt").exists() == (step == FINAL)
    index = json.loads((root / "latest.json").read_bytes())
    assert index["milestones"]["warmup"] == dict(sha256=warm, temperature=1.)
    assert sha256((root / "warmup.pt").read_bytes()).hexdigest() == warm
    final = torch.load(root / "final.pt", map_location="cpu", weights_only=True)
    assert state_digest(final) == state_digest(model.state_dict())
    assert {torch.load(p, map_location="cpu", weights_only=True)["completed"]
            for p in root.glob("checkpoint-*.pt")} == {FINAL - 1, FINAL}
    assert recovery.restore(tmp_path, *restored, H5, _ctx()) == FINAL
    assert restored[0].temperature == .3


@pytest.mark.parametrize("config", [
    {"recipe": "h5-b128"}, dict(H5, batch_per_rank=16), dict(H5, batch_per_rank=32.0),
    dict(H5, global_batch=64), dict(LEGACY, batch_per_rank=32),
])
def test_bad_batch_rejected_even_on_fresh_start(tmp_path, config):
    fit = _fit()
    with pytest.raises(ValueError, match="batch"):
        recovery.save(tmp_path, *fit, 1, config, _ctx())
    with pytest.raises(ValueError, match="batch"):
        recovery.restore(tmp_path, *fit, config, _ctx())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("saved,other", [(LEGACY, H5), (H5, LEGACY)])
def test_incompatible_restore_and_append(tmp_path, saved, other, monkeypatch):
    fit = _fit()
    recovery.save(tmp_path, *fit, 1, saved, _ctx())
    monkeypatch.setattr(recovery, "load_state_dict_cpu", lambda *a, **kw: pytest.fail("Loaded wrong recipe"))
    with pytest.raises(ValueError, match="protocol"):
        recovery.restore(tmp_path, *fit, other, _ctx())
    with pytest.raises(ValueError, match="protocol"):
        recovery.save(tmp_path, *fit, 2, other, _ctx())


def test_same_recipe_with_changed_schedule_cannot_resume(tmp_path, monkeypatch):
    fit = _fit()
    recovery.save(tmp_path, *fit, 1, H5, _ctx())
    changed = recovery.workload(32)
    changed["rl"]["stages"][0]["stop_update"] += 1
    monkeypatch.setattr(recovery, "workload", lambda batch: changed)
    with pytest.raises(ValueError, match="protocol"):
        recovery.restore(tmp_path, *fit, H5, _ctx())


def test_resealed_out_of_bounds_pointer_and_save(tmp_path):
    fit = _fit()
    recovery.save(tmp_path, *fit, 1, H5, _ctx())
    with pytest.raises(ValueError, match="update count"):
        recovery.save(tmp_path, *fit, FINAL + 1, H5, _ctx())
    pointer = tmp_path / "recovery/latest.json"
    index = json.loads(pointer.read_bytes())
    del index["index_sha256"]
    index["completed"] = FINAL + 1
    index["index_sha256"] = state_digest(index)
    pointer.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="update count"):
        recovery.restore(tmp_path, *fit, H5, _ctx())


def test_four_rank_h5_agreement_and_invalid_peer(tmp_path, monkeypatch):
    parts = []
    barrier = Barrier(4, timeout=10)

    def reduce(rows):
        parts.append(rows)
        barrier.wait()
        result = torch.stack(parts).sum(0)
        if barrier.wait() == 0:
            parts.clear()
        barrier.wait()
        return result

    monkeypatch.setattr(recovery, "all_reduce_sum", reduce)
    replicas = [_fit() for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job in [pool.submit(recovery.save, tmp_path, *fit, WARM, H5, _ctx(i, 4))
                    for i, fit in enumerate(replicas)]:
            job.result()
        jobs = [pool.submit(recovery.restore, tmp_path, *fit, H5, _ctx(i, 4))
                for i, fit in enumerate(replicas)]
        assert [job.result() for job in jobs] == [WARM] * 4
        jobs = [pool.submit(recovery.save, tmp_path, *fit, WARM + 1,
                            H5 if i else dict(H5, batch_per_rank=16), _ctx(i, 4))
                for i, fit in enumerate(replicas)]
        for job in jobs:
            with pytest.raises(ValueError, match="batch|failed"):
                job.result()
    assert json.loads((tmp_path / "recovery/latest.json").read_bytes())["completed"] == WARM
