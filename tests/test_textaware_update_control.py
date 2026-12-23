"""CPU-only caption accumulation and real two-rank Gloo reduction checks."""

from datetime import timedelta
from multiprocessing import get_context
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from textaware.update_control import accumulation, backward_microbatch


class _Caption(nn.Module):
    config = SimpleNamespace(connector_type="mlp", selection_mode="question_aware")
    image_token_id = 7
    num_media_tokens = 72

    def __init__(self):
        super().__init__()
        self.head = nn.Parameter(torch.linspace(-0.25, 0.25, 8))
        self.bias = nn.Parameter(torch.tensor(0.4))
        self.div_only = nn.Parameter(torch.tensor(0.3))

    def forward(self, input_ids, attention_mask, pixel_values, question_mask, labels, use_cache):
        assert use_cache is False
        x = pixel_values[:, 0, 0, 0]
        logits = (x[:, None] * self.head)[:, None].expand(-1, input_ids.shape[1] + 71, -1)
        loss = None
        if labels is not None:
            # Native B1 reference. The sole marker is always at position one.
            expanded = torch.cat([labels[:, :1], labels.new_full((len(x), 72), -100), labels[:, 2:]], 1)
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 8), expanded[:, 1:].reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits, spatial_kl=(self.bias * x + 1).square().mean(),
                               diversity_loss=self.div_only.square(),
                               patch_indices=(x.long()[:, None] + 3 * torch.arange(72)) % 1369)


def _batch(n=1, start=0, rank=0):
    i = 2 * (start + torch.arange(n)) + rank
    ids = torch.tensor([1, 7, 2, 3, 4, 0]).repeat(n, 1)
    ids[:, 4] = i % 5 + 1
    ids[:, 5] = (i % 3 == 0) * 6
    mask = ids.ne(0)
    question = torch.arange(6).expand(n, -1).eq(2)
    labels = ids.masked_fill(~mask | (torch.arange(6) < 4), -100)
    return dict(input_ids=ids, attention_mask=mask.long(), question_mask=question,
                labels=labels, pixel_values=(i % 11 + 1).float().view(n, 1, 1, 1))


def test_detached_local_means_scaling_and_native_b1_backward():
    reference, candidate = _Caption(), _Caption()
    scaler = torch.amp.GradScaler("cpu", init_scale=8)
    opt = torch.optim.AdamW(candidate.parameters())
    for micro in range(3):
        batch = _batch(start=micro)
        out = reference(**batch, use_cache=False)
        (out.loss / 3 + out.spatial_kl / 3 + 0.0 * (out.diversity_loss / 3)).backward()
        parts = backward_microbatch(candidate, batch, batch_per_rank=1, micro=micro,
                                    grad_acc_steps=3, scaler=scaler)
        assert all(not t.requires_grad and t.device == batch["input_ids"].device for t in parts)
        torch.testing.assert_close(parts, (out.loss, out.spatial_kl, out.diversity_loss, out.patch_indices),
                                   atol=0, rtol=0)
    scaler.unscale_(opt)
    for left, right in zip(reference.parameters(), candidate.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=0, rtol=0)
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert candidate.bias.grad.abs() > 1 and candidate.div_only.grad == 0


@pytest.mark.parametrize("micro,steps", [(-1, 2), (2, 2), (0, 0), (True, 2), (0, 2.0)])
def test_invalid_indices_precede_forward(micro, steps):
    with pytest.raises(ValueError, match="zero-based"):
        backward_microbatch(_Caption(), {}, batch_per_rank=1, micro=micro, grad_acc_steps=steps)


def test_incomplete_overrun_and_reuse():
    model = _Caption()
    with pytest.raises(ValueError, match="DDP"):
        backward_microbatch(model, _batch(), batch_per_rank=1, micro=0, grad_acc_steps=2, no_sync=True)
    with pytest.raises(ValueError, match="Incomplete"):
        with accumulation(model, batch_per_rank=1, grad_acc_steps=2) as backward:
            backward(_batch())
    with pytest.raises(ValueError, match="Closed"):
        backward(_batch())
    model.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="exhausted"):
        with accumulation(model, batch_per_rank=1, grad_acc_steps=1) as backward:
            backward(_batch())
            backward(_batch())
    with pytest.raises(ValueError, match="aligned"):
        with accumulation(model, batch_per_rank=2, grad_acc_steps=2) as backward:
            backward(_batch(1))


def _run(rank, n, steps, *, native=False, defer=False, count=False):
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook

    ddp = DDP(_Caption())
    with ddp.no_sync(), pytest.raises(ValueError, match="enclosing"):
        backward_microbatch(ddp, {}, batch_per_rank=n, micro=steps - 1, grad_acc_steps=steps)

    with pytest.raises(ValueError, match="aligned"):
        backward_microbatch(ddp, _batch(1), batch_per_rank=2, micro=0, grad_acc_steps=2, no_sync=True)
    assert ddp.require_backward_grad_sync
    forward_sync, backward_sync, reductions = [], [], []

    def record(state, bucket):
        state.append(len(forward_sync))
        return allreduce_hook(None, bucket)

    if count:
        ddp.register_comm_hook(reductions, record)
    ddp.register_forward_pre_hook(lambda m, args: forward_sync.append(m.require_backward_grad_sync))
    ddp.module.head.register_hook(lambda g: backward_sync.append(ddp.require_backward_grad_sync))
    params = list(ddp.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    snapshots = []
    for update in range(2):
        start = update * n * steps
        if native:
            assert n == 1
            for micro in range(steps):
                out = ddp(**_batch(1, start + micro, rank), use_cache=False)
                (out.loss / steps + out.spatial_kl / steps + 0.0 * (out.diversity_loss / steps)).backward()
        else:
            with accumulation(ddp, batch_per_rank=n, grad_acc_steps=steps, no_sync=defer) as backward:
                for micro in range(steps):
                    batch = _batch(n, start + micro * n, rank)
                    *terms, sites = backward(batch)
                    assert all(t.ndim == 0 and not t.requires_grad for t in terms)
                    assert torch.equal(sites[:, 0], batch["pixel_values"][:, 0, 0, 0].long())
                    assert ddp.require_backward_grad_sync
        snapshots.append(tuple(p.grad.clone() for p in params))
        norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        assert norm > 1
        opt.step()
        snapshots.append(tuple(p.detach().clone() for p in params))
        opt.zero_grad(set_to_none=True)
    expected = ([not defer] * (steps - 1) + [True]) * 2
    assert forward_sync == backward_sync == expected
    if count:
        # One bucket per synchronized backward in this small network.
        assert reductions == [i + 1 for i, sync in enumerate(expected) if sync]
    return snapshots, opt.state_dict()["state"]


def _worker(rank, port):
    timeout = timedelta(seconds=45)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timeout)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timeout)
    try:
        # Each update contains the same 256 distinct indices, interleaved by rank.
        native = _run(rank, 1, 128, native=True)
        torch.testing.assert_close(_run(rank, 1, 128), native, atol=0, rtol=0)
        for n in (1, 2, 4, 8):
            torch.testing.assert_close(_run(rank, n, 128 // n, defer=True), native, atol=3e-6, rtol=2e-5)
        # Only instrument these separate checks. The comparisons above use
        # the unmodified reducer for both immediate and deferred synchronization.
        immediate = _run(rank, 2, 4, count=True)
        deferred = _run(rank, 2, 4, defer=True, count=True)
        torch.testing.assert_close(deferred, immediate, atol=3e-6, rtol=2e-5)
        torch.testing.assert_close(_run(rank, 1, 1, defer=True, count=True),
                                   _run(rank, 1, 1, native=True), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires CPU Gloo")
def test_two_rank_reductions_gradients_and_adamw(monkeypatch):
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
