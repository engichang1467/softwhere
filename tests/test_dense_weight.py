"""CPU oracles for the fixed-label PR #56 weighting and optimizer step."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lookwhere import dense_credit as credit
from lookwhere import dense_weight as weight


CTX = SimpleNamespace(enabled=False, device=torch.device("cpu"))
ARMS = ("control", "exchange1", "replay1", "uniform_exchange", "uniform_replay",
        "flip_exchange", "flip_replay")


def labels(ex, rp):
    i = np.arange(len(ex))
    return dict(exchange=np.asarray(ex, np.int8), replay=np.asarray(rp, np.int8),
                owner=(i % 4).astype(np.int8), step=(18 * (i % 4)).astype(np.int8),
                original=(2 * i).astype(np.int16), alternative=(2 * i + 1).astype(np.int16))


def mixed():
    return labels([1, -1, 0, 0, 1, -1, 1, 0], [1, -1, 0, 0, -1, 1, 1, 0])


@pytest.mark.parametrize("arm", ARMS)
def test_disjoint_ranks_match_pooled_loss_and_gradient(arm):
    assert weight.ARMS == ARMS
    # Rank 0 has only agreements, rank 1 no acceptances, rank 2 all the flips.
    data = {k: np.repeat(v, 4) for k, v in mixed().items()}
    ranks = [{k: v[i:i + 8] for k, v in data.items()} for i in range(0, 32, 8)]
    local = [weight.pair_counts(r) for r in ranks]
    assert local == [(8, 0), (0, 0), (8, 8), (4, 0)]
    counts = torch.tensor(local, dtype=torch.float32).sum(0)
    maps = torch.randn(32, 4, 1369, generator=torch.Generator().manual_seed(56), requires_grad=True)
    pairs = [weight.weighted_sums(m, r, arm, counts) for m, r in zip(maps.chunk(4), ranks, strict=True)]
    loss, raw = (sum(values) / 20 for values in zip(*pairs, strict=True))

    # Independent pooled oracle, weighting individual pairs after their logistic loss.
    expected = unweighted = maps.sum() * 0
    for i, (ex, rp) in enumerate(zip(data["exchange"], data["replay"], strict=True)):
        if not ex or arm == "control":
            continue
        row = maps[i, int(data["owner"][i])]
        margin = row[int(data["alternative"][i])] - row[int(data["original"][i])]
        term = F.softplus(-int(ex if "exchange" in arm else rp) * margin)
        factor = 8 / 20 if arm.startswith("uniform") else int(ex != rp) if arm.startswith("flip") else 1
        expected = expected + term * factor / 20
        unweighted = unweighted + term / 20
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(raw, unweighted)
    grad, = torch.autograd.grad(loss, maps)
    oracle, = torch.autograd.grad(expected, maps)
    torch.testing.assert_close(grad, oracle, rtol=1e-6, atol=1e-9)
    assert not grad[8:16].count_nonzero()
    if arm.startswith("uniform"):
        assert grad[:8].count_nonzero() == 16
    if arm.startswith("flip"):
        assert not grad[:16].count_nonzero() and grad[16:24].count_nonzero() == 16


@pytest.fixture
def sample(monkeypatch):
    def inputs(ctx, model, readout, batch, seed):
        images, target = batch
        maps = model.head(images).transpose(1, 2)
        return images, None, maps, target, (target != 255).sum((1, 2)).numpy()

    def extract(images, prefix, sites, *, keep_gate, return_sparse):
        assert return_sparse and keep_gate.requires_grad and sites.shape == (8, 72)
        return images[torch.arange(8)[:, None], sites] * keep_gate

    monkeypatch.setattr(credit, "inputs", inputs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(56)
        head = torch.nn.Linear(3, 4)
        model = SimpleNamespace(head=head, transfer=SimpleNamespace(model=SimpleNamespace(extractor=extract)))
        readout = torch.nn.Linear(3, 4).requires_grad_(False)
        batch = torch.randn(8, 1369, 3), torch.randint(4, (8, 13, 13), dtype=torch.uint8)
        batch[1][0, :5] = 255
        optimizer = credit.optimizer_for(head)
        # Prime AdamW so a zero auxiliary still sees nonzero moments and weight decay.
        sum(p.square().sum() for p in head.parameters()).backward()
        optimizer.step()
    return model, optimizer, readout, batch


@pytest.mark.parametrize("arm,case", [(a, "mixed") for a in ARMS[:3]] +
                         [(a, c) for a in ARMS[3:] for c in ("empty", "agree", "flip")])
def test_exact_pr54_step_and_displacement(sample, arm, case):
    model, optimizer, readout, batch = sample
    ref, ref_opt = deepcopy((model, optimizer))
    data = mixed()
    if case == "empty":
        data["exchange"][:] = data["replay"][:] = 0
    elif case != "mixed":
        data["replay"] = data["exchange"] * (-1 if case == "flip" else 1)
    n, d = weight.pair_counts(data)
    old = torch.cat([p.detach().flatten() for p in model.head.parameters()])
    reference = arm if case == "mixed" else arm.split("_")[1] + "1" if d else "control"
    expected = credit.step(CTX, ref, ref.head, readout, ref_opt, batch, data, 43, reference, 567)
    result = weight.step(CTX, model, model.head, readout, optimizer, batch, data, 43, arm, 567)
    expected["active"] = 0 if arm == "control" else n
    assert {k: result[k] for k in expected} == expected
    assert set(result) == set(expected) | {
        "weight_flips", "weight_accepted", "weight_mass", "weight_raw", "weight_displacement"}
    assert (result["weight_accepted"], result["weight_flips"]) == (n, d)
    assert result["weight_mass"] == (expected["active"] if case == "mixed" else d)
    if case == "agree":
        assert result["weight_raw"] > 0 and result["pair_loss"] == 0
    else:
        assert result["weight_raw"] == expected["pair_loss"]
    for p, q in zip(model.head.parameters(), ref.head.parameters(), strict=True):
        assert torch.equal(p, q) and torch.equal(p.grad, q.grad)
    torch.testing.assert_close(optimizer.state_dict(), ref_opt.state_dict(), rtol=0, atol=0)
    new = torch.cat([p.detach().flatten() for p in model.head.parameters()])
    assert result["weight_displacement"] == (new - old).norm().item() > 0


@pytest.mark.parametrize("arm", ARMS[3:])
def test_mixed_global_step(sample, monkeypatch, arm):
    model, optimizer, readout, batch = sample
    # Preserve scores while exercising the clip on a large supervised gradient.
    batch = batch[0] * 64, batch[1]
    with torch.no_grad():
        model.head.weight.div_(64)
        maps = model.head(batch[0]).transpose(1, 2).numpy()
    ref, ref_opt = deepcopy((model, optimizer))
    data = mixed()
    picked = np.array([credit.native(row)[i] for row, i in zip(maps, data["step"], strict=True)])
    data["original"][:] = picked
    data["original"][3:] = (picked[3:] + 1) % 1369
    data["alternative"][:] = data["original"] + np.where(data["original"] % 37 == 36, -1, 1)
    branch = arm.split("_")[1]
    # Four identical ranks. A missed reduction or a local denominator changes the gradient.
    monkeypatch.setattr(weight, "all_reduce_sum", lambda x: 4 * x)
    result = weight.step(CTX, model, model.head, readout, optimizer, batch, data, 42, arm, 1)
    assert result["active"] == result["weight_accepted"] == 20
    assert result["weight_mass"] == result["weight_flips"] == 8
    assert result["pixels"] == 4 * int((batch[1] != 255).sum())
    assert result["step_matches"] == 12
    assert result["grad_norm"] > credit.CLIP
    raw_term = credit.paired_term

    def reference_term(maps, rows, name, update):
        raw, n = raw_term(maps, rows, name, update)
        assert n == 5
        assert result["weight_raw"] == raw.item() / n
        if arm.startswith("uniform"):
            return raw * (2 / 5), n
        masked = dict(rows)
        masked[branch] = np.where(rows["exchange"] != rows["replay"], rows[branch], 0)
        return raw_term(maps, masked, name, update)[0], n

    monkeypatch.setattr(credit, "paired_term", reference_term)
    expected = credit.step(CTX, ref, ref.head, readout, ref_opt, batch, data, 42, branch + "1", 1)
    for k in ("grad_norm", "pair_loss", "task_ce"):
        assert result[k] == expected[k]
    for p, q in zip(model.head.parameters(), ref.head.parameters(), strict=True):
        assert torch.equal(p, q) and torch.equal(p.grad, q.grad)


def test_fail_closed(sample):
    model, optimizer, readout, batch = sample
    data = mixed()
    for broken in (np.array([1]), data["exchange"].astype(float), data["exchange"] * 2,
                   np.zeros(8, np.int8)):
        with pytest.raises(ValueError, match="jointly"):
            weight.pair_counts(dict(data, replay=broken))
    for arm, index in (("exchange", 0), ("live_replay", 0), ("flip_replay", 568)):
        with pytest.raises(ValueError, match="arm or update"):
            weight.step(CTX, model, model.head, readout, optimizer, batch, data, 42, arm, index)
    batch[1][:] = 255
    with pytest.raises(FloatingPointError, match="void"):
        weight.step(CTX, model, model.head, readout, optimizer, batch, data, 42, "uniform_replay", 0)
