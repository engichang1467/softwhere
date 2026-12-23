"""CPU-only checks of the matched shadow calculation, with synthetic K72 rows."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from lookwhere import dense_credit as credit
from lookwhere import dense_live_shadow as audit


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4, bias=False)
        self._last_attn = None

    def forward(self, x):
        self._last_attn = self.proj(x).transpose(1, 2)
        return self._last_attn + 1.


class _Extract(nn.Module):
    def forward(self, images, prefix, sites, *, return_sparse, keep_gate=None):
        features = images.gather(1, sites.unsqueeze(-1).expand(-1, -1, 3))
        return features if keep_gate is None else features * keep_gate


class _Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.transfer = nn.Module()
        self.transfer.heads = nn.ModuleList([_Head(), _Head()])
        self.transfer.model = nn.Module()
        self.transfer.model.extractor = _Extract()

    def _scores(self, images, name):
        return images[:, :1], self.transfer.heads[0 if name == "t242_d2" else 1](images)

    def extract(self, images, prefix, sites):
        return self.transfer.model.extractor(images, prefix, sites, return_sparse=True)


def _batch(generator, name):
    x = torch.randn(8, 1369, 3, generator=generator)
    labels = torch.zeros(8, 518, 518, dtype=torch.uint8)
    labels[0] = 255
    labels[1, :300] = 255
    labels[4:] = 1
    return x, labels, [f"{name}-{i}" for i in range(8)], x, torch.ones(8, dtype=torch.bool)


def _case(update=0, seed=42, zero=False):
    ctx = SimpleNamespace(enabled=False, device=torch.device("cpu"))
    gen = torch.Generator().manual_seed(123)
    model = _Policy().eval().requires_grad_(False)
    head = model.transfer.heads[seed - 42].requires_grad_(True)
    readout = nn.Linear(3, 2, bias=False).eval().requires_grad_(False)
    with torch.no_grad():
        head.proj.weight.normal_(std=.0001, generator=gen)
        readout.weight.normal_(std=0. if zero else 1., generator=gen)
    opt = credit.optimizer_for(head)
    batch, diagnostic = _batch(gen, "fit"), _batch(gen, "last")
    data = credit.target_step(ctx, model, readout, batch, seed, update)
    if update:
        head.proj.weight.grad = torch.randn(4, 3, generator=gen)
        opt.step()
        opt.state[head.proj.weight]["step"].fill_(update)
    return ctx, model, head, readout, opt, batch, diagnostic, data, seed, update


@pytest.mark.parametrize("update,seed", [(0, 42), (136, 43)])
def test_updates_match_separate_backwards_without_mutating_fit(monkeypatch, update, seed):
    args = _case(update, seed)
    ctx, model, head, readout, opt, batch, diagnostic, frozen, _, _ = args
    fresh = credit.target_step(ctx, model, readout, batch, seed, update)
    prior = deepcopy(audit._state(head, opt))
    prior_cache = head._last_attn
    results = []
    apply = audit._apply

    def observe(candidate, state, gradient):
        apply(candidate, state, gradient)
        results.append(candidate.proj.weight.detach().clone())

    monkeypatch.setattr(audit, "_apply", observe)
    out = audit.shadow(*args)
    json.dumps(out, allow_nan=False)
    assert head._last_attn is prior_cache and model.transfer.heads[seed - 42] is head
    assert credit.fingerprint(head) == prior["head"]
    torch.testing.assert_close(opt.state_dict(), prior["optimizer"], rtol=0, atol=0)
    torch.testing.assert_close(head.proj.weight.grad, prior["grads"][0], rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), prior["rng"])
    assert out["state_unchanged"] == 1 and out["seconds"] > 0 and out["update"] == update
    assert out["diagnostic_pixels"] == int((diagnostic[1] != 255).sum())
    assert out["live_accepted"] == int(np.count_nonzero(fresh["exchange"])) > 0
    assert out["live_reversals"] == int(np.count_nonzero(fresh["exchange"] * fresh["replay"] < 0))
    assert out["frozen_accepted"] == int(np.count_nonzero(frozen["exchange"]))
    if update == 0:
        assert out["live_difference_norm"] == out["frozen_difference_norm"]
    for weight, branch in zip(results, ("control", "exchange", "replay"), strict=True):
        ref = deepcopy(model)
        trained = ref.transfer.heads[seed - 42]
        optimizer = credit.optimizer_for(trained)
        optimizer.load_state_dict(deepcopy(opt.state_dict()))
        metrics = credit.step(ctx, ref, trained, readout, optimizer, batch, fresh, seed, branch, update)
        torch.testing.assert_close(weight, trained.proj.weight, rtol=0, atol=0)
        assert out["task_ce"] == metrics["task_ce"]
        if branch == "control":
            assert out["task_norm"] == pytest.approx(metrics["grad_norm"])
        with torch.no_grad():
            x, prefix, maps, labels, _ = credit.inputs(ctx, ref, readout, diagnostic, seed)
            sites = audit._sites(maps)
            feats = ref.extract(x, prefix, sites)
            loss = credit.dense_probe_loss(feats, sites, readout, labels, ignore_index=255)
        key = branch if branch == "control" else "live_" + branch
        assert out[f"diagnostic_{key}_ce"] == pytest.approx(loss.item())


def test_empty_auxiliary_and_zero_task_gradient():
    out = audit.shadow(*_case(zero=True))
    assert out["live_accepted"] == out["frozen_accepted"] == 0
    assert out["task_norm"] == out["live_difference_norm"] == 0
    assert out["live_exchange_cosine_valid"] == out["live_replay_cosine"] == 0
    assert len({v for k, v in out.items() if k.startswith("diagnostic_") and k.endswith("_ce")}) == 1


def test_reject_wrong_snapshot_reused_batch_and_mismatched_label():
    args = list(_case())
    with pytest.raises(ValueError, match="optimizer before"):
        audit.shadow(*args[:-1], 136)
    with pytest.raises(ValueError, match="schedule"):
        audit.shadow(*args[:-1], 8)
    with pytest.raises(ValueError, match="overlapping"):
        audit.shadow(*args[:6], args[5], *args[7:])
    args[7]["step"][0] ^= 1
    with pytest.raises(ValueError, match="Unmatched"):
        audit.shadow(*args)


def test_alignment_uses_global_vectors_before_clipping():
    grads = torch.tensor([[3., 4.], [2., 1.], [2., 1.], [3., 4.], [-3., -4.], [6., 8.], [0., 0.]])
    out = audit._measure(grads, torch.tensor([17., 2., 0., 3., 1., 12., 4., 4., 9., 6.]))
    assert out["frozen_difference_norm"] == 0
    assert out["live_difference_norm"] == 10
    assert out["live_difference_dot"] == -50
    assert out["live_exchange_cosine"] == 1 and out["live_replay_cosine"] == -1
    assert out["live_exchange_loss"] == 3 and out["frozen_exchange_loss"] == 2


def test_four_unequal_shards_match_pooled_loss_and_reversal_identity():
    """Emulate the two reductions on CPU, including a completely empty shard."""
    head = nn.Linear(3, 2, bias=False)
    features = torch.arange(48, dtype=torch.float32).view(4, 4, 3) / 32
    pixels = torch.tensor([[0., 0, 0, 0], [1., 1, 3, 0], [4., 3, 2, 1], [1., 0, 2, 1]])
    frozen = torch.tensor([[0., 0, 0, 0], [1., 1, 1, 0], [0., 0, 0, 0], [1., 0, 0, 0]])
    live = torch.tensor([[0., 0, 0, 0], [0., 0, 0, 0], [1., 1, 0, 0], [0., 0, 1, 0]])
    totals = torch.stack([pixels.sum(), frozen.sum(), frozen.sum()*0, live.sum(), live.sum()])

    def terms(maps, p, f, l):
        margin = maps[..., 1] - maps[..., 0]
        positive, negative = torch.nn.functional.softplus(-margin), torch.nn.functional.softplus(margin)
        return ((p * margin.square()).sum(), (f * positive).sum(), (l * positive).sum(), (l * negative).sum())

    shards = []
    for x, p, f, l in zip(features, pixels, frozen, live, strict=True):
        maps = head(x)
        task, agreed, exchange, replay = terms(maps, p, f, l)
        shards.append(audit._gradients(head, maps, task, [agreed, agreed, exchange, replay], totals))
    assert not shards[0].count_nonzero()
    actual = sum(shards)
    task, agreed, exchange, replay = terms(head(features), pixels, frozen, live)
    task, agreed = task / pixels.sum(), agreed / frozen.sum()
    exchange, replay = exchange / live.sum(), replay / live.sum()
    expected = [torch.autograd.grad(loss, head.weight, retain_graph=True)[0].flatten()
                for loss in (task, agreed, agreed, exchange, replay, task + exchange, task + replay)]
    torch.testing.assert_close(actual, torch.stack(expected))
    mean = features[live.bool()].mean(0)
    torch.testing.assert_close(actual[4] - actual[3], torch.cat((-mean, mean)))


def test_real_tokenlearner_head_fork_preserves_cached_graph_and_other_head():
    from lookwhere.modeling import TokenLearnerSelectorHead

    model = _Policy().eval()
    head = TokenLearnerSelectorHead(8, num_tokens=4, sr_mode="conv", sr_ratio=2).eval()
    model.transfer.heads[1] = head
    x = torch.randn(2, 9, 8, generator=torch.Generator().manual_seed(17))
    actual = head(x, return_sr_logits=True)
    cached = head._last_attn
    replica, candidate = audit._fork(model, head, 43)
    assert replica.transfer.heads[0] is model.transfer.heads[0]
    assert replica.transfer.heads[1] is candidate and model.transfer.heads[1] is head
    assert replica.transfer.model is model.transfer.model
    torch.testing.assert_close(candidate(x, return_sr_logits=True), actual, atol=0, rtol=0)
    assert head._last_attn is cached and candidate._last_attn is not cached
    for p, q in zip(head.parameters(), candidate.parameters(), strict=True):
        assert p.data_ptr() != q.data_ptr()
    actual.sum().backward()
    assert all(p.grad is None for p in candidate.parameters())


def test_finite_components_with_overflowing_fp32_norm_abort_before_step():
    head = nn.Linear(3, 2, bias=False)
    before = credit.fingerprint(head)
    state = credit.optimizer_for(head).state_dict()
    with pytest.raises(FloatingPointError, match="clipping norm"):
        audit._apply(head, state, torch.full((6,), 1e30))
    assert credit.fingerprint(head) == before
