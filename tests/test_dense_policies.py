"""Study A replay with synthetic scores and no model files or datasets."""

import json
from pathlib import Path

import pytest
import torch
from torch import nn

import dense_policies as dense
from patch_selection import select_per_map_nms_batched
from stage2_transfer import grid_ids


class _Backbone(nn.Module):
    num_prefix_tokens = 5

    def forward_features(self, low):
        assert low.shape[1:] == (3, 154, 154) and low.dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        marker = low[:, :1, 0, 0]
        return torch.cat((marker + torch.arange(10, 15), marker), dim=1).unsqueeze(-1)


class _Selector(nn.Module):
    img_size = 154

    def __init__(self):
        super().__init__()
        self.model = _Backbone()

    def forward(self, images, *, fp32_resize):
        assert fp32_resize and images.dtype == torch.float32 and not torch.is_autocast_enabled("cpu")
        low = torch.nn.functional.interpolate(images, size=self.img_size, mode="bilinear", align_corners=False)
        tokens = self.model.forward_features(low)
        marker = tokens[:, 5, 0]
        order = (torch.arange(1369)[None] - marker[:, None] * 100) % 1369
        return dict(prefix_tokens=tokens[:, :5], patch_tokens=tokens[:, 5:], selector_map=-torch.floor(order / 2))


class _Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.selector = _Selector()

    def extractor(self, images, prefix, indices, *, return_sparse):
        assert return_sparse and not torch.is_grad_enabled()
        assert torch.equal(prefix[:, 0, 0], images[:, 0, 0, 0] + 10)
        return torch.stack((prefix[:, 0].expand_as(indices), indices.float()), dim=-1)


class _Head(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.raw = nn.Parameter(torch.rand(4, 1369, generator=torch.Generator().manual_seed(seed)))

    def forward(self, tokens, *, return_sr_logits):
        assert return_sr_logits and not torch.is_grad_enabled()
        # Bilinear resizing can produce 6.9999995 for the constant row marker 7.
        spatial = (torch.arange(1369) + tokens[:, 0].round().long() * 47) % 1369
        return self.raw[:, spatial].transpose(0, 1).reshape(len(tokens), 4, 37, 37)


class _Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.labels = ("t242", "t243")
        self.model = _Shared()
        self.heads = nn.ModuleList([_Head(42), _Head(43)])
        self.provenance = {name: {"weights_sha256": str(i) * 64} for i, name in enumerate(self.labels)}


class _LookThere(nn.Module):
    betas = (0.25, 0.25)

    def __init__(self):
        super().__init__()
        self.selector = nn.Identity()

    def select(self, images):
        # The largest raw logit loses to the interior after its parent penalty.
        scores = torch.full((len(images), 37, 37), -5.)
        scores[:, :14, :14] = 1.
        scores[:, -1, -1] = 1.1
        return torch.full((len(images), 1, 1), -999.), scores.flatten(1)


@pytest.fixture
def batch():
    images = torch.zeros(2, 3, 518, 518)
    images[0, :, :, 259:] = 1
    images[1] = 2
    return images, ["train/α.jpg", "train/b.jpg"]


@pytest.mark.parametrize("k", [16, 72, 128, 136, 219])
def test_full_replay_and_common_extractor(batch, k):
    images, ids = batch
    policies = dense.FrozenPolicies(_Transfer(), lookthere=_LookThere())
    assert not any(m.training for m in policies.modules())
    assert not any(p.requires_grad for p in policies.parameters())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        prefix, picks = policies.select(images, ids, k, reassigned=images.flip(0))
        assert torch.equal(policies.recipient_prefix(images), prefix)
    assert prefix[:, 0, 0].tolist() == [10, 12]
    learned = ("lookwhere", "lookwhere_nms", "t242_d2", "t243_d2")
    assert tuple(picks) == policies.names == (
        *learned, "grid", "random", "random_d2", "boundary_d2",
        *(name + "_reassigned" for name in learned), "lookthere_fixed")
    for name, indices in picks.items():
        assert indices.shape == (2, k) and indices.dtype == torch.long and indices.device == images.device
        assert 0 <= indices.min() and indices.max() < 1369 and (indices.sort().values.diff() > 0).all()
        sparse = policies.extract(images, prefix, indices)
        assert sparse.shape == (2, k, 2) and torch.equal(sparse[..., 1], indices)
        if name in learned:
            assert torch.equal(picks[name + "_reassigned"], indices.flip(0))
            assert not torch.equal(indices[0], indices[1])
        if k < 219 and name in ("lookwhere_nms", "t242_d2", "t243_d2", "grid", "random_d2", "boundary_d2"):
            coords = torch.stack((indices // 37, indices % 37), -1).float()
            assert all((torch.pdist(row, p=float("inf")) >= 2).all() for row in coords)
    assert torch.equal(picks["lookwhere"][0], torch.arange(k))  # stable ties
    assert (1368 in picks["lookthere_fixed"][0]) == (k == 219)
    assert (picks["lookthere_fixed"].diff() > 0).all()
    assert abs(int(picks["boundary_d2"][0, 0]) % 37 - 18) <= 1
    if k in (16, 72, 128):
        assert torch.equal(picks["grid"], grid_ids(k).repeat(2, 1))
    for name, head in zip(learned[2:], policies.transfer.heads, strict=True):
        scores = torch.nn.functional.softplus(head.raw.detach())[None] + 1e-6
        expected = select_per_map_nms_batched(scores, k, 37, 2)
        assert torch.equal(picks[name][0], expected[0])


def test_random_priority_and_all_policies_independent_of_batch(batch):
    images, ids = batch
    replay = dense.FrozenPolicies(_Transfer(), include_reassigned=False)
    rng = torch.get_rng_state()
    _, both = replay.select(images, ids, 72)
    _, reversed_rows = replay.select(images.flip(0), ids[::-1], 72)
    _, first = replay.select(images[:1], ids[:1], 72)
    _, more = replay.select(images, ids, 219)
    for name in replay.names:
        assert torch.equal(both[name].flip(0), reversed_rows[name])
        assert torch.equal(both[name][:1], first[name])
    assert not torch.equal(both["t242_d2"], more["t242_d2"][:, :72])
    assert torch.equal(both["random"], more["random"][:, :72])
    assert torch.equal(both["random_d2"], more["random_d2"][:, :72])
    assert torch.equal(both["random"][:, 0], both["random_d2"][:, 0])
    assert not torch.equal(both["random"][0], both["random"][1])
    other = dense.FrozenPolicies(_Transfer(), seed=43, include_reassigned=False)
    assert not torch.equal(other.select(images, ids, 72)[1]["random"], both["random"])
    assert torch.equal(torch.get_rng_state(), rng)


def test_k219_exhaustion_fills_from_all_maps(batch):
    images, ids = batch
    policies = dense.FrozenPolicies(_Transfer(), include_reassigned=False)
    # This 13x13 lattice covers every site with the 3x3 exclusion boxes.
    axis = torch.tensor([*range(1, 37, 3), 36])
    anchors = (axis[:, None] * 37 + axis).flatten()
    raw = policies.transfer.heads[0].raw
    raw.zero_()
    raw[:, anchors] = 10
    raw[0, 5] = 6  # Fallback prefers this map-0 site, despite map 3's quota.
    raw[3, 1] = 3
    _, picks = policies.select(images[:1], ids[:1], 219)
    assert torch.equal(picks["t242_d2"][0, :169], anchors)
    assert picks["t242_d2"][0, 169:171].tolist() == [5, 1]
    for normalization, family in (("softmax", "common"), ("raw", "raw")):
        _, diagnostic, _ = policies.select_common(images[:1], 219, reassigned=images[1:],
                                                   normalization=normalization)
        sites = diagnostic[f"{family}_t242_d2"][0]
        assert torch.equal(sites[:169], anchors)
        assert sites[169:171].tolist() == [5, 1]
        assert sites.unique().numel() == 219


def test_common_allocation_calibration_reverses_winner_and_keeps_own_prefix(batch):
    images, ids = batch
    model = dense.FrozenPolicies(_Transfer(), lookthere=_LookThere())
    names = model.names
    raw = model.transfer.heads[0].raw
    # A high, flat map wins a raw max but loses to the second map's tied peaks.
    raw.zero_()
    raw[0] = 10
    raw[0, 100] = 11
    raw[1, 42:44] = 6
    donors = images.flip(0)
    own_prefix, ordinary = model.select(images, ids, 72, reassigned=donors)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        prefix, picks, scores = model.select_common(images, 72, reassigned=donors)
        raw_prefix, raw_picks, raw_scores = model.select_common(images, 72, reassigned=donors, normalization="raw")
    assert torch.equal(prefix, own_prefix) and torch.equal(raw_prefix, own_prefix)
    assert len(names) == 13 and model.names == names == tuple(ordinary)
    assert set(names).isdisjoint(picks) and set(names).isdisjoint(raw_picks)
    assert len(scores) == len(raw_scores) == 6 and len(picks) == len(raw_picks) == 12
    assert picks["common_t242_d1"][0, :2].tolist() == [42, 43]
    assert picks["common_t242_d2"][0, 0] == 42 and 43 not in picks["common_t242_d2"][0]
    assert raw_picks["raw_t242_d1"][0, :2].tolist() == [100, 0]
    assert raw_picks["raw_t242_d2"][0, 0] == 100
    for label in ("lookwhere", "t242", "t243"):
        if label == "lookwhere":
            maps = model.transfer.model.selector(images, fp32_resize=True)["selector_map"][:, None]
        else:
            head = model.transfer.heads[model.transfer.labels.index(label)]
            with torch.no_grad():
                logits = head(images[:, :1, :1, 0], return_sr_logits=True).flatten(2)
            maps = torch.nn.functional.softplus(logits) + 1e-6
        for key, expected, values, sites in (
            (f"common_{label}", maps.softmax(-1).amax(1), scores, picks),
            (f"raw_{label}", maps.amax(1), raw_scores, raw_picks),
        ):
            assert values[key].shape == (2, 1369) and values[key].dtype == torch.float32
            assert torch.equal(values[key], expected)
            assert torch.equal(values[key + "_reassigned"], expected.flip(0))
            for d in (1, 2):
                policy = f"{key}_d{d}"
                reference = select_per_map_nms_batched(expected[:, None], 72, 37, d)
                assert torch.equal(sites[policy], reference)
                assert torch.equal(sites[policy + "_reassigned"], reference.flip(0))
                model.extract(images, prefix, sites[policy + "_reassigned"])


@pytest.mark.parametrize("k", [72, 219])
def test_standalone_runs_exactly_one_head_and_matches_joint_selection(batch, k, monkeypatch):
    images, ids = batch
    policies = dense.FrozenPolicies(_Transfer(), lookthere=_LookThere())
    prefix, reference = policies.select(images, ids, k, reassigned=images.flip(0))
    calls = []
    selector = policies.transfer.model.selector
    selector.register_forward_hook(lambda *_: calls.append("mlp"))
    for label, head in zip(policies.transfer.labels, policies.transfer.heads, strict=True):
        head.register_forward_hook(lambda *_, label=label: calls.append(label))

    def forbidden(*args, **kwargs):
        pytest.fail("Standalone path executed an unrelated control")

    monkeypatch.setattr(dense, "_random_scores", forbidden)
    monkeypatch.setattr(dense, "_boundary_scores", forbidden)
    monkeypatch.setattr(dense, "_grid", forbidden)
    monkeypatch.setattr(policies.lookthere, "select", forbidden)
    for name, expected in (("lookwhere", "mlp"), ("lookwhere_nms", "mlp"),
                           ("t242_d2", "t242"), ("t243_d2", "t243")):
        calls.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            own, indices = policies.select_one(images, k, name)
        assert calls == [expected]
        assert torch.equal(own, prefix) and torch.equal(indices, reference[name])
        assert torch.equal(policies.extract(images, own, indices),
                           policies.extract(images, prefix, reference[name]))


@pytest.mark.parametrize("k", [72, 219])
def test_eight_row_rank_preserves_host_slices_and_standalone_parity(k, monkeypatch):
    markers = torch.arange(8, dtype=torch.float32)
    images = markers[:, None, None, None].expand(-1, 3, 518, 518)
    donors = markers.roll(3)[:, None, None, None].expand_as(images)
    ids = [f"train/{i}.jpg" for i in range(8)]
    model = dense.FrozenPolicies(_Transfer(), lookthere=_LookThere())
    copies = []
    original = dense._host_scores

    def record(scores):
        copies.append(scores.shape)
        return original(scores)

    monkeypatch.setattr(dense, "_host_scores", record)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        prefix, picks = model.select(images, ids, k, reassigned=donors)
    assert copies == [(16, 9, 1369)]
    assert torch.equal(prefix[:, 0, 0], markers + 10)
    for name in ("lookwhere", "lookwhere_nms", "t242_d2", "t243_d2"):
        single, sites = model.select_one(images, k, name)
        assert torch.equal(single, prefix) and torch.equal(sites, picks[name])
        assert torch.equal(sites.roll(3, 0), picks[name + "_reassigned"])
    for name, sites in picks.items():
        assert sites.shape == (8, k) and sites.dtype == torch.long
        assert torch.equal(model.extract(images, prefix, sites)[..., 1], sites), name


def test_selector_precision_restored_after_all_paths_and_failures(batch, monkeypatch):
    images, ids = batch
    model = dense.FrozenPolicies(_Transfer(), lookthere=_LookThere())
    precision = ["medium"]
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: precision[0])
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda v: precision.__setitem__(0, v))
    seen = []
    for module in (model.transfer.model.selector, *model.transfer.heads):
        module.register_forward_pre_hook(lambda *_: seen.append(precision[0]))
    select = model.lookthere.select

    def check_precision(x):
        assert precision[0] == "highest" and not torch.is_autocast_enabled("cpu")
        return select(x)

    monkeypatch.setattr(model.lookthere, "select", check_precision)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model.select(images, ids, 72, reassigned=images.flip(0))
        assert precision == ["medium"]
        model.select_common(images, 72, reassigned=images.flip(0))
        assert precision == ["medium"]
        model.select_one(images, 72, "t243_d2")
        assert precision == ["medium"] and torch.is_autocast_enabled("cpu")
        model.transfer.heads[0].raw[0, 0] = torch.nan
        with pytest.raises(ValueError, match="Nonfinite"):
            model.select_one(images, 72, "t242_d2")
        assert precision == ["medium"] and torch.is_autocast_enabled("cpu")
    assert seen and set(seen) == {"highest"}


@torch.no_grad()
def test_device_score_forward_captures_without_host_ranking(batch):
    images, _ = batch
    model = dense.FrozenPolicies(_Transfer())
    # Dynamo capture only. No accelerator backend or code generation.
    compiled = torch.compile(model._scores, backend="eager", fullgraph=True, dynamic=False)
    for name in (None, "lookwhere", "t242_d2"):
        expected = model._scores(images, name)
        actual = compiled(images, name)
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_rejects_invalid_lookthere_logits_before_host_conversion(batch, monkeypatch):
    images, ids = batch
    model = dense.FrozenPolicies(_Transfer(), lookthere=_LookThere(), include_reassigned=False)
    for logits in (torch.zeros(2, 1369, dtype=torch.bfloat16), torch.zeros(2, 1368),
                   torch.empty(2, 1369, device="meta"), torch.full((2, 1369), torch.inf)):
        monkeypatch.setattr(model.lookthere, "select", lambda _: (None, logits))
        with pytest.raises(ValueError, match="LookThere logits"):
            model.select(images, ids, 16)


def test_frozen_features_can_train_a_readout_and_reject_padding(batch):
    images, ids = batch
    images.requires_grad_()
    model = dense.FrozenPolicies(_Transfer(), include_reassigned=False)
    prefix, selected = model.select(images, ids, 72)
    indices = selected["t242_d2"]
    sparse = model.extract(images, prefix, indices)
    weight = torch.ones(2, 3, requires_grad=True)
    (sparse @ weight).sum().backward()
    assert weight.grad.abs().sum() > 0 and images.grad is None
    assert not prefix.requires_grad and not sparse.requires_grad
    with pytest.raises(ValueError, match="padding"):
        model.extract(images, prefix, indices.fill_(-1))
    with pytest.raises(ValueError, match="aligned"):
        model.extract(images, prefix[:1], indices)


def test_invalid_requests(batch):
    images, ids = batch
    replay = dense.FrozenPolicies(_Transfer())
    for donors in (None, images[:1], images.half()):
        with pytest.raises(ValueError, match="reassigned"):
            replay.select(images, ids, 72, reassigned=donors)
    with pytest.raises(ValueError, match="budget"):
        replay.select(images, ids, 42, reassigned=images)
    with pytest.raises(ValueError, match="string ID"):
        replay.select(images, ids[:1], 72, reassigned=images)
    for normalization in ("softmax", "raw"):
        with pytest.raises(ValueError, match="reassigned"):
            replay.select_common(images, 72, reassigned=None, normalization=normalization)
    for invalid in ("RAW", "raw ", "max", "", None, False, ["raw"]):
        with pytest.raises(ValueError, match="normalization"):
            replay.select_common(images, 72, reassigned=images, normalization=invalid)
    with pytest.raises(ValueError, match="Standalone"):
        replay.select_one(images, 72, "lookthere_fixed")
    replay.transfer.heads[1].raw[0, 0] = torch.nan
    replay.select_one(images, 72, "t242_d2")
    with pytest.raises(ValueError, match="Nonfinite"):
        replay.select_one(images, 72, "t243_d2")
    with pytest.raises(ValueError, match="Nonfinite"):
        replay.select(images, ids, 72, reassigned=images)


def test_factory_uses_validated_loaders_and_checks_pr32(monkeypatch):
    sources = {"t243": Path("s43"), "t242": Path("s42")}
    checkpoint = Path("lookwhere_dinov2.pt")
    device = torch.device("cpu")
    config = dict(arm="fixed", k=72, epochs=3, foveas=4, nms_distance=2, map_weight=1, transport="fp32")
    transfer, lookthere = _Transfer(), _LookThere()
    lookthere.extractor = nn.Linear(2, 2)

    def metrics(path):
        assert path.name == "metrics.json"
        return json.dumps({"config": dict(config, seed=int(path.parent.name[1:]))}).encode()

    def load(path, folders, target, distances):
        assert (path, folders, target, distances) == (checkpoint, sources, device, (2,))
        assert tuple(folders) == transfer.labels
        return transfer

    monkeypatch.setattr(Path, "read_bytes", metrics)
    monkeypatch.setattr(dense, "Stage2Transfer", load)
    monkeypatch.setattr(dense.lookthere_model, "load_model", lambda path: {Path("image.pt"): lookthere}[path])
    result = dense.load_policies(checkpoint, sources, device, seed=43, lookthere_checkpoint=Path("image.pt"))
    assert result.seed == 43 and result.lookthere is lookthere and result.transfer is transfer
    assert result.lookthere.extractor is None
    assert not result.lookthere.selector.training and "lookthere_fixed" in result.names
    with pytest.raises(ValueError, match="t242"):
        dense.load_policies(checkpoint, {"t242": sources["t243"], "t243": sources["t242"]}, device)
    config["nms_distance"] = 1
    with pytest.raises(ValueError, match="PR #32"):
        dense.load_policies(checkpoint, sources, device)
    config["nms_distance"] = 2
    transfer.provenance["t243"] = transfer.provenance["t242"]
    with pytest.raises(ValueError, match="distinct"):
        dense.load_policies(checkpoint, sources, device)
