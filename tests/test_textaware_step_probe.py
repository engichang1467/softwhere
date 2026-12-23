"""Check phase boundaries, rank validity, and DDP recovery on synthetic CPU captions."""

from datetime import timedelta
import json
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from device_utils import make_grad_scaler
from textaware import step_probe


pytestmark = pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires CPU Gloo")


class _Caption(nn.Module):
    config = SimpleNamespace(connector_type="mlp", selection_mode="question_aware")
    image_token_id = 7

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("sentinel", torch.zeros(()))
        self.calls = 0

    def forward(self, input_ids, pixel_values, labels, attention_mask, question_mask, use_cache):
        assert use_cache is False and labels is not None
        self.calls += 1
        y = self.weight * pixel_values.mean()
        return SimpleNamespace(loss=y.square(), spatial_kl=y, diversity_loss=y**3,
                               patch_indices=torch.arange(72).unsqueeze(0))


def _inputs(rank):
    raw = _Caption()
    device = torch.device("cpu")
    step = SimpleNamespace(raw=raw, ddp=DDP(raw), device=device, scaler=make_grad_scaler(device),
                           trainable=list(raw.parameters()))
    batch = dict(input_ids=torch.tensor([[7, 2, 3, 0]]), attention_mask=torch.tensor([[1, 1, 1, 0]]),
                 labels=torch.tensor([[-100, -100, 3, -100]]),
                 pixel_values=torch.full((1, 3, 2, 2), float(rank + 1)),
                 question_mask=torch.tensor([[False, True, False, False]]))
    return step, batch, SimpleNamespace(world_size=dist.get_world_size(), rank=rank, device=device)


@pytest.fixture
def single():
    if dist.is_initialized():
        pytest.skip("Caller owns the current process group")
    dist.init_process_group("gloo", store=dist.HashStore(), world_size=1, rank=0)
    try:
        yield _inputs(0)
    finally:
        dist.destroy_process_group()


def test_fences_no_weight_change_or_private_values(single, monkeypatch):
    step, batch, ctx = single
    before = {k: v.clone() for k, v in batch.items()}
    step.raw.weight.grad = torch.tensor(99.0)
    ticks = []

    def fence(device):
        assert device == step.device
        ticks.append(len(ticks) + 1)

    monkeypatch.setattr(step_probe, "synchronize", fence)
    monkeypatch.setattr(step_probe, "perf_counter_ns", lambda: ticks[-1] * 1_000_000)
    report = step_probe.component_probe(step, batch, ctx)
    row = dict(h2d_ms=1.0, valid_ms=1.0, forward_ms=1.0, backward_ms=1.0, total_ms=4.0)
    assert json.loads(json.dumps(report, allow_nan=False)) == dict(
        warmup=3, active=5, native=[row]*5, local=[row]*5, loss=6.0)
    assert len(ticks) == 5 * 16 and step.raw.calls == 16
    assert step.raw.weight.item() == 2 and step.raw.weight.grad is None
    assert all(torch.equal(v, before[k]) for k, v in batch.items())


def test_bad_schedule_shape_and_mode(single):
    step, batch, ctx = single
    for warmup, active in ((-1, 2), (0, 0), (True, 2), (0, 1.0)):
        with pytest.raises(ValueError, match="counts"):
            step_probe.component_probe(step, batch, ctx, warmup=warmup, active=active)
    with pytest.raises(ValueError, match="caption"):
        step_probe.component_probe(step, {k: torch.cat([v, v]) for k, v in batch.items()}, ctx)
    with step.ddp.no_sync(), pytest.raises(ValueError, match="ordinary DDP"):
        step_probe.component_probe(step, batch, ctx)
    assert step.raw.calls == 0


def test_original_validity_and_nonfinite_guard(single):
    step, batch, ctx = single
    for key, fill in (("labels", -100), ("input_ids", 7), ("question_mask", False)):
        bad = dict(batch, **{key: torch.full_like(batch[key], fill)})
        with pytest.raises(ValueError, match="valid answer"):
            step_probe.component_probe(step, bad, ctx, warmup=0, active=1)
    assert step.raw.calls == 0
    batch["pixel_values"].fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        step_probe.component_probe(step, batch, ctx, warmup=0, active=1)
    assert step.raw.weight.grad is None and step.ddp.require_backward_grad_sync


def _worker(rank, port):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

    timeout = timedelta(seconds=45)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timeout)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timeout)
    try:
        step, batch, ctx = _inputs(rank)
        ddp, raw = step.ddp, step.raw
        flags, reductions, backward = [], [], []

        def before(model, args):
            assert raw.weight.grad is None
            flags.append((model.require_backward_grad_sync, model.require_forward_param_sync))

        def record(state, bucket):
            state.append((raw.calls, bucket.buffer().item()))
            return allreduce_hook(None, bucket)

        ddp.register_forward_pre_hook(before)
        raw.weight.register_hook(lambda grad: backward.append(ddp.require_backward_grad_sync))
        ddp.register_comm_hook(reductions, record)
        # Just one invalid rank must reject on both workers before any forward.
        wrong_shape = dict(batch, labels=batch["labels"][:, :-1]) if rank else batch
        with pytest.raises(ValueError, match="caption"):
            step_probe.component_probe(step, wrong_shape, ctx, warmup=0, active=1)
        if rank:
            batch["labels"].fill_(-100)
        with pytest.raises(ValueError, match="valid answer"):
            step_probe.component_probe(step, batch, ctx, warmup=0, active=1)
        batch["labels"][0, 2] = 3
        assert raw.calls == 0

        report = step_probe.component_probe(step, batch, ctx, warmup=1, active=2)
        assert report["loss"] == (6.0, 20.0)[rank]
        for row in report["native"] + report["local"]:
            assert all(t >= 0 for t in row.values())
            assert row["total_ms"] == pytest.approx(sum(v for k, v in row.items() if k != "total_ms"))
        assert flags == [(True, True), (False, True)] * 3
        assert backward == [True, False] * 3
        assert reductions == [(i, (5.0, 18.0)[rank] / 64) for i in (1, 3, 5)]
        assert raw.weight.grad is None and raw.weight.item() == 2

        # A subsequent ordinary forward must broadcast buffers from rank 0,
        # and its backward must average just this new pair of gradients.
        raw.sentinel.fill_(rank + 4)
        out = ddp(**batch, use_cache=False)
        (out.loss + out.spatial_kl).backward()
        assert raw.sentinel.item() == 4 and raw.weight.grad.item() == 11.5
        assert flags[-1] == (True, True) and reductions[-1][0] == 7

        if rank:
            batch["pixel_values"].fill_(float("nan"))
        with pytest.raises(ValueError, match="Nonfinite"):
            step_probe.component_probe(step, batch, ctx, warmup=0, active=1)
        assert raw.weight.grad is None and ddp.require_forward_param_sync
    finally:
        dist.destroy_process_group()


def test_real_ddp_and_resumption(monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    ctx = get_context("spawn")
    workers = [ctx.Process(target=_worker, args=(rank, store.port)) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(90)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            if worker.pid is not None:
                worker.join(5)
