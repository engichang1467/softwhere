"""Independent CPU oracles for the PR57 objective and training step."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lookwhere import dense_credit as credit
from lookwhere import dense_retention as retention
from lookwhere.dense_hybrid import native


CTX = SimpleNamespace(enabled=False, device=torch.device("cpu"))
ARMS = ("control", "metric", "protect", "combined", "shuffled")


def direct(grid, target):
    """Tiny pooled FP64 graph. Materialize valid pixels only in this oracle."""
    logits = F.interpolate(grid.double(), size=target.shape[-2:], mode="bilinear", align_corners=False)
    keep = target != 255
    logits = logits.movedim(1, -1)[keep]
    truth = target[keep].long()
    ce = F.cross_entropy(logits, truth)
    p = logits.softmax(-1)
    overlaps = []
    for c in truth.unique():
        hit = truth == c
        overlaps.append(p[hit, c].sum() / (hit.sum() + p[~hit, c].sum()))
    return ce, 1 - torch.stack(overlaps).mean()


@pytest.mark.parametrize("classes", [4, 31, 150])
def test_four_ranks_match_direct_pooled_fp64(classes):
    rng = torch.Generator().manual_seed(57)
    grid = torch.randn(8, classes, 4, 5, generator=rng) * 3
    # Rank zero has no pixels. Class 1 occurs once, on the last rank.
    labels = torch.full((8, 11, 12), 255, dtype=torch.uint8)
    labels[2, :2] = 0
    labels[4:7, 3:] = classes - 1
    labels[7, 0, 1] = 1
    shards = list(zip(grid.chunk(4), labels.chunk(4), strict=True))
    pieces = [retention.metric_sums(x, y) for x, y in shards]
    ce, pooled = (sum(v) for v in zip(*pieces, strict=True))
    assert not pieces[0][1].count_nonzero() and pieces[0][0] == 0
    pixels = (labels != 255).sum().float()
    assert pooled[2].sum() == pixels and pooled[2, 1] == 1
    loss, a, b = retention.soft_terms(pooled)
    assert not a[2:-1].count_nonzero() and not b[2:-1].count_nonzero()
    gradients = [retention.grid_gradient(x, y, pixels, a, b) for x, y in shards]
    assert not gradients[0].count_nonzero()
    leaf = grid.double().requires_grad_()
    ref_ce, ref_soft = direct(leaf, labels)
    expected, = torch.autograd.grad(ref_ce + ref_soft, leaf)
    torch.testing.assert_close(ce / pixels, ref_ce.float(), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(loss, ref_soft.float(), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(torch.cat(gradients), expected.float(), rtol=3e-5, atol=2e-8)


def test_absent_classes_and_a_perfect_prediction():
    x = torch.tensor([[[[500.]], [[-500.]], [[0.]]]])
    y = torch.zeros(1, 1, 2, dtype=torch.uint8)
    y[0, 0, 1] = 255
    ce, stats = retention.metric_sums(x, y)
    loss, a, b = retention.soft_terms(stats)
    assert ce == loss == 0 and a.tolist() == b.tolist() == [1., 0., 0.]
    assert not retention.grid_gradient(x, y, torch.tensor(1.), a, b).count_nonzero()


def frozen(maps):
    picks = np.stack([native(row) for row in maps.detach().numpy()])
    logp = F.log_softmax(maps.detach() / 0.25, -1)
    initial = logp.gather(2, torch.from_numpy(picks).reshape(-1, 4, 18)).flatten(1)
    mass = np.zeros((len(picks), 72), np.float32)
    mass[0, [0, 19]] = 0.5
    mass[0, 54] = 1
    mass[5, 39] = 1
    shuffled = np.roll(mass.reshape(-1, 6), 1, axis=1).reshape(mass.shape)
    steps = np.arange(len(picks), dtype=np.int8) * 9
    return dict(anchor_sites=picks, anchor_logp=initial.numpy(), anchor_mass=mass,
                shuffled_mass=shuffled, anchor_count=mass.sum(1).astype(np.int64),
                step=steps, original=picks[np.arange(len(steps)), steps])


def anchor_oracle(maps, data, shuffled):
    mass = data["shuffled_mass" if shuffled else "anchor_mass"]
    terms = []
    for i, k in zip(*np.nonzero(mass), strict=True):
        owner = maps[i, k // 18].double() * 4
        current = owner[data["anchor_sites"][i, k]] - owner.logsumexp(0)
        drop = data["anchor_logp"][i, k].item() - current
        terms.append(mass[i, k].item() * drop.clamp_min(0).square())
    return sum(terms) / max(1, int(data["anchor_count"].sum()))


@pytest.mark.parametrize("shuffled", [False, True])
def test_split_anchor_mass_and_owner_gradients(shuffled):
    maps = torch.zeros(8, 4, 1369)
    data = frozen(maps)
    assert retention.anchor_sum(maps, data, shuffled=shuffled) == 0
    mass = data["shuffled_mass" if shuffled else "anchor_mass"]
    for j, (i, k) in enumerate(zip(*np.nonzero(mass), strict=True)):
        maps[i, k // 18, data["anchor_sites"][i, k]] = 2 if j == 1 else -1
    maps.requires_grad_()
    amounts = []
    for i in range(0, 8, 2):
        rows = {k: v[i:i+2] for k, v in data.items()}
        amounts.append(retention.anchor_sum(maps[i:i+2], rows, shuffled=shuffled))
    assert amounts[1] == amounts[3] == 0
    actual = sum(amounts) / 3
    ref = anchor_oracle(maps, data, shuffled)
    assert actual.item() == pytest.approx(ref.item(), rel=1e-6)
    grad, = torch.autograd.grad(actual, maps)
    expected, = torch.autograd.grad(ref, maps)
    torch.testing.assert_close(grad, expected, atol=1e-6, rtol=2e-6)


class Selector:
    """Only the selector inputs and ViT are synthetic. Keep D2 and the sparse readout."""

    def __init__(self):
        self.head = torch.nn.Linear(1369, 4, bias=False)
        self.transfer = SimpleNamespace(model=SimpleNamespace(extractor=self.extract))
        self.calls = 0

    def extract(self, images, prefix, sites, *, keep_gate, return_sparse):
        self.calls += 1
        assert sites.shape == (8, 72) and return_sparse and keep_gate.requires_grad
        return prefix[torch.arange(8)[:, None], sites] * keep_gate


@pytest.fixture
def sample(monkeypatch):
    def inputs(ctx, model, readout, batch, seed):
        images, features, labels = batch
        return images, features, images + model.head.weight, labels, (labels != 255).sum((1, 2)).numpy()

    monkeypatch.setattr(credit, "inputs", inputs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(57)
        model = Selector()
        readout = torch.nn.Linear(3, 4).requires_grad_(False)
        images = torch.randn(8, 4, 1369)
        labels = torch.randint(3, (8, 13, 13), dtype=torch.uint8)
        labels[2] = 255
        labels[5, :9] = 255
        batch = images, torch.randn(8, 1369, 3), labels
        data = frozen(images + model.head.weight)
    return model, readout, batch, data


def run(model, readout, batch, data, arm, update=0):
    optimizer = credit.optimizer_for(model.head)
    values = retention.step(CTX, model, model.head, readout, optimizer, batch, data, 42, arm, update)
    assert model.calls == 1
    assert set(values) == {"task_ce", "pixels", "grad_norm", "step_matches", "active", "pair_loss",
                           "protected", "anchor_cost", "soft_loss", "task_total"}
    assert values["pair_loss"] == values["anchor_cost"]
    assert values["task_total"] == values["task_ce"] + values["soft_loss"] + .1 * values["anchor_cost"]
    return values, optimizer.state_dict()


def test_control_passes_through_pr54(sample):
    model, readout, batch, data = sample
    other = deepcopy(model)
    assert retention.ARMS == ARMS
    rows = dict(data, owner=data["step"] // 18, alternative=data["original"])
    opt = credit.optimizer_for(other.head)
    original = credit.step(CTX, other, other.head, readout, opt, batch, rows, 42, "control", 0)
    values, state = run(model, readout, batch, data, "control")
    assert values == dict(original, protected=3, anchor_cost=0, soft_loss=0, task_total=original["task_ce"])
    assert torch.equal(model.head.weight, other.head.weight)
    torch.testing.assert_close(state, opt.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("arm,ref_arm", [("protect", "control"), ("combined", "metric"), ("shuffled", "metric")])
@pytest.mark.parametrize("empty", [False, True])
def test_startup_or_no_anchors_is_exact(sample, arm, ref_arm, empty):
    model, readout, batch, data = sample
    if empty:
        for k in ("anchor_mass", "shuffled_mass", "anchor_count"):
            data[k].fill(0)
        with torch.no_grad():
            model.head.weight[0, data["anchor_sites"][0, 0]] -= 3
    other = deepcopy(model)
    ref, state = run(other, readout, batch, data, ref_arm, int(empty))
    actual, result = run(model, readout, batch, data, arm, int(empty))
    assert actual == dict(ref, active=0 if empty else 3)
    assert actual["anchor_cost"] == 0 and actual["protected"] == (0 if empty else 3)
    assert torch.equal(model.head.weight.grad, other.head.weight.grad)
    torch.testing.assert_close(result, state, rtol=0, atol=0)


@pytest.mark.parametrize("arm", ARMS[1:])
def test_joint_step_with_drift_and_global_clipping(sample, arm, monkeypatch):
    model, readout, batch, data = sample
    # Simulate four copies of this local shard for all three reductions.
    monkeypatch.setattr(retention, "all_reduce_sum", lambda x: x * 4)
    with torch.no_grad():
        for k in (0, 1, 19, 20):
            model.head.weight[k // 18, data["anchor_sites"][0, k]] -= 4

    ref = deepcopy(model)
    images, features, labels = batch
    maps = images + ref.head.weight
    sites = torch.from_numpy(np.stack([native(row) for row in maps.detach().numpy()]))
    gate = credit._keep_gate(maps.amax(1), sites)
    selected = features[torch.arange(8)[:, None], sites] * gate
    grid = credit._grid_logits(selected, sites, readout, 37, None, True)
    task, soft = direct(grid, labels)
    cost = anchor_oracle(maps, data, arm == "shuffled")
    objective = task + (soft if arm != "protect" else 0) + (0.1 * cost if arm != "metric" else 0)
    objective.backward()
    expected = ref.head.weight.grad
    norm = expected.norm()
    expected = expected * (1 / (norm + 1e-6)).clamp(max=1)

    values, _ = run(model, readout, batch, data, arm, 567)
    assert values["protected"] == 12 and values["active"] == (0 if arm == "metric" else 12)
    assert values["pixels"] == 4 * int((labels != 255).sum())
    assert values["step_matches"] == 4 * int((sites.numpy()[np.arange(8), data["step"]] == data["original"]).sum())
    assert values["task_ce"] == pytest.approx(task.item(), rel=1e-6)
    assert values["soft_loss"] == pytest.approx(0 if arm == "protect" else soft.item(), rel=1e-6)
    assert values["anchor_cost"] == pytest.approx(0 if arm == "metric" else cost.item(), rel=2e-6)
    assert values["grad_norm"] == pytest.approx(norm.item(), rel=3e-6)
    if arm != "metric":
        assert norm > 1 and values["anchor_cost"] > 0
    torch.testing.assert_close(model.head.weight.grad, expected, rtol=3e-5, atol=2e-8)


@pytest.mark.parametrize("arm", ARMS)
def test_global_void_aborts_before_update(sample, arm):
    model, readout, batch, data = sample
    initial = model.head.weight.detach().clone()
    batch[2].fill_(255)
    with pytest.raises(FloatingPointError, match="void"):
        run(model, readout, batch, data, arm)
    assert torch.equal(model.head.weight, initial)


def test_empty_local_rank_uses_remote_denominators_and_gradient(sample, monkeypatch):
    model, readout, batch, data = sample
    batch[2].fill_(255)
    for k in ("anchor_mass", "shuffled_mass", "anchor_count"):
        data[k].fill(0)
    # Two valid remote pixels of different classes, both with uniform p=1/4.
    remote = torch.tensor([4., 6., 2., 3., 7., .25, .25, 0., 0.,
                           1.25, 1.25, .5, .5, 1., 1., 0., 0.])
    calls = []

    def reduce(x):
        calls.append(x.numel())
        if len(calls) == 1:
            assert not x[:4].count_nonzero() and not x[5:].count_nonzero()
            return x + remote
        assert not x.count_nonzero()
        return x + .25

    monkeypatch.setattr(retention, "all_reduce_sum", reduce)
    values, _ = run(model, readout, batch, data, "combined")
    assert calls == [17, model.head.weight.numel()]
    assert values["pixels"] == 2 and values["task_ce"] == 2
    assert values["active"] == values["protected"] == 3
    assert values["anchor_cost"] == 2 and values["task_total"] == pytest.approx(3.)
    assert values["soft_loss"] == pytest.approx(.8)
    assert values["step_matches"] == 15 and values["grad_norm"] == 18.5
    expected = torch.tensor(.25) / (torch.tensor(18.5) + 1e-6)
    assert torch.equal(model.head.weight.grad, expected.expand_as(model.head.weight))


def test_reject_inconsistent_pixel_support(sample, monkeypatch):
    model, readout, batch, data = sample

    def corrupted(x):
        x[2] += 1
        return x

    monkeypatch.setattr(retention, "all_reduce_sum", corrupted)
    with pytest.raises(ValueError, match="support"):
        run(model, readout, batch, data, "metric")
