"""Synthetic CPU integration with the original K72 objective and AdamW."""

from copy import deepcopy
from hashlib import blake2b
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere import dense_credit as credit
from lookwhere import dense_live as live
from lookwhere.dense_credit_labels import summarize


CTX = SimpleNamespace(enabled=False, device=torch.device("cpu"))


class Toy:
    """Small differentiable head and frozen patch table, with actual D2 and readout."""

    def __init__(self):
        self.head = torch.nn.Linear(1369, 4, bias=False)
        self.transfer = SimpleNamespace(model=SimpleNamespace(extractor=self.extractor))
        self.calls = self.priced = 0

    def extract(self, images, prefix, sites):
        assert not torch.is_grad_enabled()
        self.priced += 1
        return prefix[torch.arange(8)[:, None], sites]

    def extractor(self, images, prefix, sites, *, keep_gate, return_sparse):
        assert return_sparse and keep_gate.requires_grad and (keep_gate == 1).all()
        return prefix[torch.arange(8)[:, None], sites] * keep_gate


def inputs(ctx, model, readout, batch, seed):
    model.calls += 1
    images, labels, _, prefix = batch
    return images, prefix, images + model.head.weight, labels, (labels != 255).sum((1, 2)).numpy()


@pytest.fixture
def sample(monkeypatch):
    monkeypatch.setattr(credit, "inputs", inputs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(55)
        model = Toy()
        readout = torch.nn.Linear(3, 4).requires_grad_(False)
        batch = (torch.randn(8, 4, 1369), torch.randint(4, (8, 13, 13), dtype=torch.uint8),
                 [f"key-{i}" for i in range(8)], torch.randn(8, 1369, 3))
        batch[1][0] = 255
        batch[1][1, :6] = 255
    return model, readout, batch


@pytest.mark.parametrize("seed,update", [(42, 0), (43, 8), (42, 560)])
def test_price_matches_frozen_oracle_with_one_live_forward(sample, seed, update):
    model, readout, batch = sample
    expected = credit.target_step(CTX, model, readout, batch, seed, update)
    prepared = inputs(CTX, model, readout, batch, seed)
    model.calls = model.priced = 0
    fresh, probes = live.price(CTX, model, readout, batch, seed, update, prepared)
    assert model.calls == 0 and model.priced == 3
    assert fresh.keys() == expected.keys()
    for k, v in fresh.items():
        np.testing.assert_array_equal(v, expected[k], strict=True)
    assert [p.step for p in probes] == fresh["step"].tolist()
    assert prepared[2].requires_grad and model.head.weight.grad is None


@pytest.mark.parametrize("arm", live.ARMS)
@pytest.mark.parametrize("update", [0, 1, 8])
def test_one_step_exact_gradient_state_and_slot_reference(sample, arm, update):
    model, readout, batch = sample
    frozen = credit.target_step(CTX, model, readout, batch, 42, update)
    if update:
        with torch.no_grad():
            model.head.weight.add_(batch[0][0] * 2)
    ref = deepcopy(model)
    branch = arm.removeprefix("live_")
    scheduled = update % 8 == 0 and arm != "control"
    refresh = scheduled and branch != arm
    rows = credit.target_step(CTX, ref, readout, batch, 42, update) if refresh else frozen
    if refresh and update:
        assert not np.array_equal(rows["original"], frozen["original"])
    reference = credit.optimizer_for(ref.head)
    expected = credit.step(CTX, ref, ref.head, readout, reference, batch, rows, 42, branch, update)
    optimizer = credit.optimizer_for(model.head)
    model.calls = model.priced = 0
    values = live.step(CTX, model, model.head, readout, optimizer, batch, frozen, 42, arm, update)
    assert model.calls == 1 and model.priced == 6 * refresh
    if refresh:
        expected["step_matches"] = int((frozen["original"] == rows["original"]).sum())
    assert {k: values[k] for k in expected} == expected
    assert set(values) == set(expected) | set(live.COUNTERS) | {"price_s", "audit_s"}
    for x, y in ((model.head.weight, ref.head.weight), (model.head.weight.grad, ref.head.weight.grad),
                 (optimizer.state_dict(), reference.state_dict())):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert values["attempts"] == 8 * scheduled
    assert values["accepted"] == values["active"] == scheduled * summarize(rows)["accepted"]
    assert values["flips"] == values["replay_only"] + values["exchange_only"]
    assert values["attempts"] == values["accepted"] + values["excluded"]
    assert values["excluded"] == sum(values[k] for k in ("no_neighbor", "conflict", "void", "tie", "fallback"))
    assert (values["price_s"] > 0) == (values["audit_s"] > 0) == refresh
    if refresh and not update:
        assert values["frozen_accepted"] == values["active"] == values["repriced_accepted"] > 0
        assert values["repriced_exchange_flips"] == values["repriced_replay_flips"] == 0
    if not refresh:
        assert not any(values[k] for k in live.survival.COUNTERS)


def test_profile_prices_both_signs_but_skips_survival(sample):
    model, readout, batch = sample
    data = credit.target_step(CTX, model, readout, batch, 43, 8)
    model.priced = 0
    opt = credit.optimizer_for(model.head)
    values = live.step(CTX, model, model.head, readout, opt, batch, data, 43, "live_replay", 8, audit=False)
    assert model.priced == 3 and values["price_s"] > 0 and values["audit_s"] == 0
    assert not any(values[k] for k in live.survival.COUNTERS)
    assert values["active"] == summarize(data)["accepted"] > 0


@pytest.mark.parametrize("remote", [False, True])
def test_empty_local_pairs_still_participate_in_task_and_reductions(sample, monkeypatch, remote):
    model, readout, batch = sample
    monkeypatch.setattr(credit, "per_image", lambda *_: torch.ones(8))
    data = credit.target_step(CTX, model, readout, batch, 42, 0)
    assert not data["replay"].any()
    # Simulate one other shard contributing two accepted pairs and three CE units.
    calls = []

    def reduce(x):
        calls.append(x.numel())
        if remote and x.numel() == len(live.COUNTERS):
            for key, count in dict(attempts=8, accepted=2, both=2, excluded=6, tie=6).items():
                x[live.COUNTERS.index(key)] += count
        if remote and x.numel() == 5:
            x += torch.tensor([3, 1.5, 2, 2, 8])
        return x

    monkeypatch.setattr(live, "all_reduce_sum", reduce)
    before = model.head.weight.detach().clone()
    opt = credit.optimizer_for(model.head)
    out = live.step(CTX, model, model.head, readout, opt, batch, data, 42, "live_exchange", 0)
    assert calls == [len(live.COUNTERS), 5, before.numel()]
    assert out["active"] == out["accepted"] == 2 * remote
    assert out["pair_loss"] == .75 * remote
    assert out["pixels"] == int((batch[1] != 255).sum()) + 2 * remote
    assert out["grad_norm"] > 0 and not torch.equal(model.head.weight, before)


def test_audit_counters_are_global_without_changing_the_update(sample, monkeypatch):
    model, readout, batch = sample
    data = credit.target_step(CTX, model, readout, batch, 42, 0)
    clone = deepcopy(model)

    def run(net):
        return live.step(CTX, net, net.head, readout, credit.optimizer_for(net.head),
                         batch, data, 42, "live_replay", 0)

    local = run(model)
    monkeypatch.setattr(live, "all_reduce_sum", lambda t: 4 * t)
    total = run(clone)
    assert all(total[k] == 4 * local[k] for k in (*live.COUNTERS, "pixels", "active", "step_matches"))
    assert total["repriced_accepted"] > 0
    torch.testing.assert_close(clone.head.weight, model.head.weight, rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["first", "slot", "price", "task", "grad", "void"])
def test_fail_before_update(sample, monkeypatch, fault):
    model, readout, batch = sample
    update = 0 if fault == "first" else 8
    frozen = credit.target_step(CTX, model, readout, batch, 42, update)
    if fault == "first":
        frozen["delta_rp"][0] += 1
    elif fault == "slot":
        frozen["step"][0] = (int(frozen["step"][0]) + 1) % 72
    elif fault == "price":
        monkeypatch.setattr(credit, "per_image", lambda *_: torch.full((8,), float("nan")))
    elif fault == "task":
        monkeypatch.setattr(credit, "task_sum", lambda *_: torch.tensor(float("inf")))
    elif fault == "grad":
        model.head.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
    else:
        batch[1].fill_(255)
    opt = credit.optimizer_for(model.head)
    with pytest.raises((ValueError, FloatingPointError)):
        live.step(CTX, model, model.head, readout, opt, batch, frozen, 42, "live_replay", update, audit=False)
    assert not opt.state


@pytest.mark.parametrize("arm,direction", [("live_exchange", -1), ("live_replay", 1)])
def test_fresh_reversal_updates_only_the_live_pair(sample, monkeypatch, arm, direction):
    model, readout, batch = sample
    # Force the first decision on each row. Initial all-tied maps propose
    # 0 -> 1, which conflicts with 2. No frozen row can supply a gradient.
    batch[2][:] = [str(i) for i in range(4096) if int.from_bytes(
        blake2b(f"42:8:{str(i)!r}".encode(), digest_size=16).digest(), "big") % 72 == 0][:8]
    batch[0].zero_()
    with torch.no_grad():
        model.head.weight.zero_()
    frozen = credit.target_step(CTX, model, readout, batch, 42, 8)
    assert not frozen["exchange"].any()
    # After drift, original (1,3), exchange (0,3) and replay (0,2) have
    # losses 2, 1 and 3. Isolate pair credit by giving the task zero gradient.
    with torch.no_grad():
        model.head.weight[0, :4] = torch.tensor([9., 10., 8., 7.])
    monkeypatch.setattr(credit, "per_image", lambda x, s, *_: torch.where(
        s[:, 0] == 1, 2., torch.where(s[:, 1] == 3, 1., 3.)))
    monkeypatch.setattr(credit, "task_sum", lambda m, x, p, maps, *_: maps.sum() * 0)
    v = live.step(CTX, model, model.head, readout, credit.optimizer_for(model.head),
                  batch, frozen, 42, arm, 8)
    assert v["active"] == v["flips"] == v["exchange_only"] == 7
    assert v["void"] == 1 and v["frozen_accepted"] == v["step_matches"] == 0
    grad = model.head.weight.grad
    assert grad.count_nonzero() == 2 and grad[0, 0].sign() == direction and grad[0, 1] == -grad[0, 0]
