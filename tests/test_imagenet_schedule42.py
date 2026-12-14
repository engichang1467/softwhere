"""Pure schedule arithmetic and CPU fixtures at the H5 objective/packing boundary."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from lookwhere import imagenet_objective as objective, lookthere_grpo as grpo
from tools.imagenet_schedule import workload


def test_h5_workload_counts_epoch_tails_within_uneven_thirds():
    plan = workload(batch_per_rank=32)
    assert (plan["ranks"], plan["batch_per_rank"], plan["global_batch"]) == (4, 32, 128)
    assert plan["per_epoch"] == dict(updates=10_010, examples=1_281_167, slots=1_281_280,
                                     last_batch_valid=15, padding=113)
    assert plan["drop_last_per_epoch"] == dict(updates=10_009, examples=1_281_152, dropped=15, padding=0)
    assert plan["warm"] == dict(epochs=15, updates=150_150, examples=19_217_505, slots=19_219_200, padding=1_695)
    assert plan["total"] == dict(epochs=35, updates=350_350, examples=44_840_845, slots=44_844_800, padding=3_955)
    rl = plan["rl"]
    assert (rl["updates"], rl["examples"], rl["valid_rollouts"]) == (200_200, 25_623_340, 204_986_720)
    assert [(s["grid"], s["start_update"], s["stop_update"]) for s in rl["stages"]] == [
        (6, 0, 66_733), (18, 66_733, 133_466), (37, 133_466, 200_200)]
    for stage, tails in zip(rl["stages"], (6, 7, 7), strict=True):
        assert stage["padding"] == 113 * tails
        assert stage["examples"] == 128 * (stage["updates"] - tails) + 15 * tails
        assert stage["valid_rollouts"] == stage["examples"] * 8
        assert stage["rollout_slots"] == stage["updates"] * 128 * 8
    for key in ("updates", "slots", "examples", "padding", "valid_rollouts", "rollout_slots"):
        assert sum(s[key] for s in rl["stages"]) == rl[key]


def test_legacy_defaults_and_invalid_sizes():
    assert workload() == workload(16)
    assert workload()["total"]["updates"] == 700_665
    for size in (0, True, 32.0, 24, -1):
        with pytest.raises(ValueError):
            workload(size)
    for step in (0, 70_066, 150_150, 300_285, 700_664):
        assert objective.schedule(step) == objective.schedule(step, h5=False)
    assert objective.schedule(70_066)["lr_extractor"] == 5e-5
    assert objective.schedule(300_284)["grid"] == 0
    assert objective.schedule(300_285)["grid"] == 6


def test_h5_absolute_schedule_and_continuous_extractor_cosine():
    def plan(step):
        return objective.schedule(step, h5=True)

    boundaries = [0, 150_149, 150_150, 216_882, 216_883, 283_615, 283_616, 350_349]
    assert [plan(i)["grid"] for i in boundaries] == [0, 0, 6, 6, 18, 18, 37, 37]
    assert plan(0)["lr_extractor"] == pytest.approx(1e-4 / 35_035, abs=1e-16)
    assert plan(35_034)["lr_extractor"] == 1e-4
    for step in boundaries[1:]:
        progress = (step + 1 - 35_035) / (350_350 - 35_035)
        expected = 1e-6 + (1e-4 - 1e-6) * (1 + math.cos(math.pi * progress)) / 2
        assert plan(step)["lr_extractor"] == pytest.approx(expected, abs=1e-15)
    dense, first, last = plan(150_149), plan(150_150), plan(350_349)
    assert dense["lr_selector"] == 0 and dense["weight_decay"] == .01
    assert first["weight_decay"] == last["weight_decay"] == .02
    assert first["lr_selector"] == pytest.approx(2e-5 / 20_020, abs=1e-16)
    assert plan(170_169)["lr_selector"] == 2e-5
    assert last["lr_extractor"] == last["lr_selector"] == 1e-6
    assert (first["temperature"], first["entropy_coeff"]) == (1., .5)
    assert (last["temperature"], last["entropy_coeff"]) == (.3, .1)
    for bad in (-1, True, 1.5, 350_350):
        with pytest.raises(ValueError):
            plan(bad)


def test_dense_and_legacy_grpo_do_not_import_device_packer(monkeypatch):
    monkeypatch.setitem(sys.modules, "lookwhere.imagenet_perf", None)
    monkeypatch.setattr(objective, "_dense", lambda *args: "dense")
    monkeypatch.setattr(grpo, "step", lambda *args, **kwargs: kwargs)
    model = SimpleNamespace(training=True, selector=torch.nn.LayerNorm(1))
    opts = [SimpleNamespace(param_groups=[{}]) for _ in range(2)]
    args = model, opts, torch.ones(2), None, None, SimpleNamespace(world_size=4, rank=0)
    assert objective.update(*args, 35_034, 42, h5=True) == "dense"
    assert not model.selector.training and not model.selector.weight.requires_grad
    assert opts[1].param_groups == [dict(lr=1e-4, weight_decay=.01)]
    assert objective.update(*args, 300_285, 42) == dict(levels=(6,), entropy_coeff=.5)
    assert model.selector.training and model.selector.weight.requires_grad


@pytest.mark.parametrize(("step", "levels"), [(150_150, (6,)), (216_883, (6, 18)), (283_616, (6, 18, 37))])
def test_h5_grpo_uses_plan_seed_and_explicit_device_packer(monkeypatch, step, levels):
    from lookwhere.imagenet_perf import _device_pack

    model = SimpleNamespace(training=True, selector=torch.nn.LayerNorm(1))
    opts = [SimpleNamespace(param_groups=[{}]) for _ in range(2)]
    ctx = SimpleNamespace(world_size=4, rank=3)
    monkeypatch.setattr(grpo, "step", lambda *args, **kwargs: (args[5], args[6], kwargs))
    original = grpo._pack
    noise, weight, options = objective.update(model, opts, torch.ones(32), None, None, ctx, step, 42, h5=True)
    plan = objective.schedule(step, h5=True)
    assert weight == .2 and model.temperature == plan["temperature"]
    assert options == dict(levels=levels, entropy_coeff=plan["entropy_coeff"], pack_fn=_device_pack)
    assert grpo._pack is original
    for opt, name in zip(opts, ("lr_selector", "lr_extractor"), strict=True):
        assert opt.param_groups == [dict(lr=plan[name], weight_decay=.02)]
    rng = torch.Generator(device="cpu").manual_seed((42 * 350_350 + step) * 4 + 3)
    expected = torch.rand(32, 8, sum(g * g for g in levels), generator=rng)
    assert torch.equal(noise, expected)


def test_grpo_pack_override_takes_precedence_and_default_is_resolved_at_call_time(monkeypatch):
    # Stop just before extraction. PR41 replaces _pack for the duration of a trial.
    model = SimpleNamespace(selector=SimpleNamespace(training=True, betas=()), temperature=1.,
                            extractor=SimpleNamespace(training=True, head=SimpleNamespace(training=True)),
                            select_with_grad=lambda x: (x, torch.zeros(2, 1369)))
    opts = [SimpleNamespace(zero_grad=lambda **kwargs: None) for _ in range(2)]
    valid = torch.tensor([True, False])
    ctx = SimpleNamespace(device=torch.device("cpu"))
    args = model, opts, torch.ones(2), torch.zeros(2, dtype=torch.long), valid, torch.ones(2, 8, 36), .2, ctx

    class Packed(Exception):
        pass

    def pack(keep, mask, context):
        assert keep.shape == (2, 8, 1369) and mask is valid and context is ctx
        raise Packed("explicit")

    def scoped(*args):
        raise Packed("scoped")

    monkeypatch.setattr(grpo, "_pack", scoped)
    with pytest.raises(Packed, match="explicit"):
        grpo.step(*args, levels=(6,), pack_fn=pack)
    with pytest.raises(Packed, match="scoped"):
        grpo.step(*args, levels=(6,))
