from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lookwhere.dense_audit import digest, write_json
from lookwhere.dense_mask_ops import MaskEndpoint
from lookwhere.dense_mask_stages import (
    LABELS, STAGES, analyze, applicable, collect_stages, inputs, instrument, schedule, split_mask, split_readout, split_selection,
)
from lookwhere.dense_physical import METHODS, layout
from lookwhere.dense_readout import _argmax_from_grid, _grid_logits, _neighbor_plan
from lookwhere.dense_hybrid_latency import static_scores


def test_balanced_stage_rotations():
    hist = Counter()
    for i in range(28):
        labels = schedule(i)
        assert sorted(labels) == sorted(LABELS)
        for j, label in enumerate(labels):
            hist[label, j % 4] += 1
    assert len(hist) == 128 and set(hist.values()) == {7}
    for label in LABELS:
        pos = [schedule(i).index(label) for i in range(28)]
        assert len(set(pos)) == 28
        for r in range(4):
            assert sorted(Counter(i % 4 for i in pos[r::4]).values()) == [1, 2, 2, 2]


@pytest.mark.parametrize("method", METHODS)
def test_split_selection_respects_quotas_and_host_work(method):
    req = SimpleNamespace(device=torch.device("cpu"), seed=43, grids={})
    scores = torch.randn(1, 4 if method.startswith("soft") else 1, 1369,
                         generator=torch.Generator().manual_seed(52))
    req.model = SimpleNamespace(_scores=lambda *_: ("prefix", scores))
    if method.startswith("grid"):
        req.grids = {method: ("fixed", "ids", "plan")}
        req._prefix = lambda _: "prefix"
    calls = []
    p, ids, sites, plan = split_selection(req, None, "trial", method, lambda n, **kw: calls.append((n, kw)))
    assert p == "prefix"
    if req.grids:
        assert (ids, sites, plan) == req.grids[method] and calls == [("selector", {})]
    else:
        assert np.array_equal(ids, layout(scores[0].numpy(), "trial", 43, method))
        assert torch.equal(sites, torch.from_numpy(ids[None])) and plan is None
        assert calls == [(k, {} if k in ("selector", "site_upload") else {"host": True})
                         for k in STAGES[2:7] if k in applicable("base__" + method)]


@pytest.mark.parametrize("bounded", [False, True])
def test_stage_mask_preserves_labels_and_ties(bounded, monkeypatch):
    # Limit test memory while exercising the exact normal path.
    import lookwhere.dense_mask_stages as stages
    from lookwhere.dense_readout import _resize
    monkeypatch.setattr(stages, "_resize", lambda x, _: _resize(x, (54, 54)))
    gen = torch.Generator().manual_seed(42)
    scores = torch.rand(1, 150, 37, 37, generator=gen)
    scores[:, (49, 50, 149), :, 28:] = 2.
    marks = []
    result = split_mask(scores, bounded, marks.append)
    expected = (MaskEndpoint("cpu", "bounded", size=(54, 54))(scores) if bounded else
                _argmax_from_grid(scores, (54, 54), 1).to(torch.uint8))
    assert torch.equal(result, expected)
    assert (result[:, :, -1] == 49).all()
    assert marks == (["guard", "resize"] if bounded else ["resize", "guard"]) + ["argmax", "return"]
    scores[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        split_mask(scores, bounded, marks.append)


def test_stage_receipts_bind_every_call_and_clock(monkeypatch, tmp_path):
    import lookwhere.dense_mask_stages as stages
    monkeypatch.setattr(stages, "expected", lambda _r, i, **kwargs: [i])
    keys = [f"id-{j}" for j in range(28)]
    plan, info = {"warm": keys}, {"trial": "test"}
    clock = 1000
    turns = tmp_path / "stage-turns"
    turns.mkdir()
    for r in range(4):
        turn = turns / f"block-{r}.done"
        proof = dict(plan=digest(info), rank=r, block=r, ok=True)
        write_json(turn, proof)
        rows = []
        for i in inputs(r):
            calls = []
            for label in schedule(i):
                names = [k for k in STAGES if k in applicable(label)]
                if label.split("__")[0] in ("base", "project"):
                    g = names.index("guard")
                    names[g:g+2] = ["resize", "guard"]
                times = [[name, clock+1000*(j+1)] for j, name in enumerate(names)]
                calls.append([label, [clock, times]])
                clock = times[-1][1]+1
            rows.append([keys[i], digest([i]*4), calls])
        file = tmp_path / f"stages-{r}.json"
        record = dict(rank=r, identity=digest(info), rows=rows)
        write_json(file, record)
    metrics = collect_stages(tmp_path, info, plan, None, keys)["metrics"]
    assert metrics["audit/staged"] == 896 and metrics["both__soft_native72/gather_us"] == 1
    assert "base__grid64/scores_us" not in metrics
    assert metrics["both__soft_native72/projection_total_us"] == 3
    assert metrics["mask__matched72/mask_total_us"] == 4
    for wrong in (dict(ok=False), dict(rank=0)):
        write_json(turn, {**proof, **wrong})
        with pytest.raises(ValueError, match="owner"):
            collect_stages(tmp_path, info, plan, None, keys)
    write_json(turn, proof)
    first = rows[0][-1][0]
    with pytest.raises(ValueError):
        analyze(first[1], first[0], first[1][0])
    start = first[1][0]
    for early in (0, first[1][1][0][1]):
        first[1][0] = early
        write_json(file, record)
        with pytest.raises(ValueError, match="stage"):
            collect_stages(tmp_path, info, plan, None, keys)
    first[1][0] = start
    last = first[1][1].pop()
    write_json(file, record)
    with pytest.raises(ValueError, match="stage"):
        collect_stages(tmp_path, info, plan, None, keys)
    first[1][1].append(last)
    rows[0][1] = "corrupted"
    write_json(file, record)
    with pytest.raises(ValueError, match="output"):
        collect_stages(tmp_path, info, plan, None, keys)


@pytest.mark.parametrize("cached", [True, False])
def test_split_interpolation_matches_readout(cached):
    generator = torch.Generator().manual_seed(52)
    sites = torch.randperm(1369, generator=generator)[None, :72]
    x = torch.randn(1, 72, 32, generator=generator)
    probe = torch.nn.Linear(32, 150)
    plan = _neighbor_plan(sites.int(), torch.ones_like(sites).bool(), 37, x.dtype) if cached else None
    a = static_scores(x, probe, plan) if cached else _grid_logits(x, sites, probe, 37, None, True)
    marks = []
    b = split_readout(x, sites, probe, plan, marks.append)
    assert torch.equal(a, b)
    assert marks == ["readout", *([] if cached else ["neighbors"]), "interpolate"]


def test_instrument_hook_removed_after_error(monkeypatch):
    import lookwhere.dense_mask_stages as stages
    blocks = torch.nn.Identity()
    model = SimpleNamespace(blocks=blocks)
    req = SimpleNamespace(device=torch.device("cpu"), prepare=lambda x: x,
                          model=SimpleNamespace(transfer=SimpleNamespace(
                              model=SimpleNamespace(extractor=SimpleNamespace(model=model)))))
    monkeypatch.setattr(stages, "synchronize", lambda _: None)
    def fail(*args):
        raise ValueError("broken")
    monkeypatch.setattr(stages, "split_selection", fail)
    with pytest.raises(ValueError, match="broken"):
        instrument(req, torch.zeros(1), None, "base__matched72")
    assert not blocks._forward_pre_hooks
