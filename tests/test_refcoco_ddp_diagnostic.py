"""No trainer, process group, accelerator or optimizer updates. All tensors are synthetic."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
from tools import refcoco_ddp_diagnostic as probe


@pytest.fixture
def args(tmp_path, monkeypatch):
    for name, value in dict(WORLD_SIZE="4", LOCAL_WORLD_SIZE="4", RANK="0", LOCAL_RANK="0").items():
        monkeypatch.setenv(name, value)
    return ["--engineering", "--dataset", "refcoco", "--arms", "C", "--data-dir", "unused",
            "--lookwhere-checkpoint", "unused", "--output-dir", str(tmp_path/"diagnostic"),
            "--distill-steps", "2", "--batch-size", "4", "--grad-acc-steps", "2",
            "--max-steps", "2000", "--stop-after-updates", "2", "--wandb-mode", "disabled"]


class _Leaves(nn.Module):
    def __init__(self):
        super().__init__()
        self.resampler = nn.Linear(1, 1, bias=False)
        self.xattn_blocks = nn.ModuleList()
        self.media_marker_delta = nn.Parameter(torch.ones(1))
        self.other = nn.Parameter(torch.ones(1), requires_grad=False)
        self.config = SimpleNamespace(llm_model_name="synthetic", llm_revision="synthetic",
                                      trainable_precision=None)
        self.pilot = {"arm": "C"}

    def forward(self, omit=False):
        # Zero-valued gradients count as present. Dropping a leaf does not.
        x = self.resampler.weight.sum()
        return x if omit else x + 0 * self.media_marker_delta.sum()


class _DDP(nn.Module):
    def __init__(self, module, **options):
        super().__init__()
        self.module = module
        self.options = options
        self.find_unused_parameters = options.get("find_unused_parameters", False)
        self.static_graph = options.get("static_graph", False)
        self._has_rebuilt_buckets = False

    def forward(self, *args):
        return self.module(*args)


class _NoUpdate(torch.optim.Optimizer):
    """Exercise Torch's real pre-hook dispatch without changing any parameter."""

    def __init__(self, module):
        super().__init__([module.resampler.weight, module.media_marker_delta], {})
        self.calls = 0

    def step(self):
        self.calls += 1


@pytest.fixture
def isolate(monkeypatch):
    monkeypatch.setattr(probe.train, "DDP", _DDP)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(probe.train, "all_reduce_sum", lambda status: status)


@pytest.mark.parametrize("mode", ["original", "no-rebuild"])
def test_forwards_args_and_saves_same_checkpoint(mode, args, isolate, monkeypatch, tmp_path, capsys):
    raw = _Leaves()
    if hasattr(probe.train, "prepare_stack"):
        args = [*args, "--trainable-precision", "fp32"]
        raw.config.trainable_precision = "fp32"
    opt = _NoUpdate(raw)
    scheduler = SimpleNamespace(state_dict=lambda: {"last_epoch": 2})

    def write(model, name):
        path = tmp_path / name
        probe.train.save_trainable(path, model, opt, scheduler, 4, grad_acc_steps=2, schedule={"updates": 2000})
        return torch.load(path, map_location="cpu", weights_only=True)

    before = write(raw, "before.pt")

    def main(rest):
        assert rest == args
        wrapped = probe.train.DDP(raw, device_ids=None)
        assert probe.train._unwrap(wrapped) is raw
        expected = {"device_ids": None}
        if mode == "no-rebuild":
            expected.update(find_unused_parameters=True, static_graph=False)
        assert wrapped.options == expected
        for _ in range(2):
            wrapped().backward()
            wrapped._has_rebuilt_buckets = mode == "original"
            wrapped().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            # Raw answer-only probe between updates is outside the DDP window.
            torch.autograd.grad(raw(), raw.resampler.weight)
        assert opt.calls == 2
        after = write(wrapped, "after.pt")
        assert after.keys() == before.keys()
        for key in ("resampler", "xattn_blocks", "media_marker_delta"):
            torch.testing.assert_close(before.pop(key), after.pop(key), rtol=0, atol=0)
        assert after == before

    monkeypatch.setattr(probe.train, "main", main)
    probe.main(["--reducer", mode, *args])
    assert probe.train.DDP is _DDP
    assert not raw.resampler.weight._backward_hooks
    opt.step()  # global hook was removed
    log = capsys.readouterr().out
    assert f"reducer={mode}" in log and "covered_leaves=2" in log
    assert f"rebuilt={mode == 'original'}" in log


@pytest.mark.parametrize("problem", ["stale", "first", "missing", "wrong_leaf", "rebuild", "peer", "short"])
def test_fail_before_update_and_unwind(problem, args, isolate, monkeypatch):
    raw = _Leaves()
    opt = _NoUpdate(raw)
    if problem == "peer":
        monkeypatch.setattr(probe.train, "all_reduce_sum", lambda x: x + 1)

    def main(_):
        ddp = probe.train.DDP(raw, device_ids=None)
        ddp(problem == "first").backward()
        if problem != "short":
            ddp(problem == "stale").backward()
        if problem == "missing":
            raw.resampler.weight.grad = None
        if problem == "wrong_leaf":
            opt.param_groups[0]["params"] = [raw.resampler.weight] * 2
        ddp._has_rebuilt_buckets = problem == "rebuild"
        opt.step()

    monkeypatch.setattr(probe.train, "main", main)
    with pytest.raises(RuntimeError, match="gradient coverage"):
        probe.main([*args, "--reducer", "no-rebuild"])
    assert opt.calls == 0 and probe.train.DDP is _DDP
    assert not raw.resampler.weight._backward_hooks
    opt.step()
    assert opt.calls == 1


@pytest.mark.parametrize("extra", [
    ["--arms", "C", "X"], ["--device", "cpu"], ["--stop-after-updates", "9"],
    ["--grad-acc-steps", "65"], ["--wandb-mode", "online"], ["--batch-size", "3"],
    ["--distill-stop-after-updates", "1"], ["--reducer", "original"],
    ["--output-dir", "personal/textaware/refcoco/"], ["--dataset", "llava-pretrain"],
])
def test_disallowed_scope(args, extra):
    with pytest.raises(SystemExit):
        probe._arguments(["--reducer", "original", *args, *extra])


def test_only_explicit_engineering_four_local_ranks(args, monkeypatch):
    with pytest.raises(SystemExit):
        probe._arguments(args)
    with pytest.raises(SystemExit):
        probe._arguments(["--reducer", "no-rebuild", *args[1:]])
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        with monkeypatch.context() as patch:
            patch.delenv(name)
            with pytest.raises(SystemExit):
                probe._arguments(["--reducer", "no-rebuild", *args])


def test_no_completed_step_cannot_pass(args, isolate, monkeypatch):
    monkeypatch.setattr(probe.train, "main", lambda rest: probe.train.DDP(_Leaves(), device_ids=None))
    with pytest.raises(RuntimeError, match="No complete new"):
        probe.main(["--reducer", "original", *args])
    assert probe.train.DDP is _DDP


@pytest.fixture
def launch(args, monkeypatch):
    """Use the actual trainer dispatch, synthetic preclones and CPU stand-ins for rank collectives."""
    from textaware import pilot

    parsed = probe.train.parse_args(args)
    folder = Path(parsed.output_dir) / f"seed-{parsed.seed}"
    folder.mkdir(parents=True)
    protocol = dict(study_id="synthetic", seed=parsed.seed, dataset="refcoco", engineering=True,
                    device_type="tpu", world_size=4, batch_size=4, grad_acc_steps=2, effective_batch=8,
                    distill_steps=2, max_steps=2000)
    (folder / "protocol.json").write_text(json.dumps(protocol))
    (folder / "distill.jsonl").write_text(
        "".join(json.dumps({"train/step": i, "train/spatial_kl": .2}) + "\n" for i in (1, 2)))
    for name in ("selector.pt", "distill.pt"):
        (folder / name).write_bytes(b"synthetic")
    device = SimpleNamespace(type="tpu")
    ctx = SimpleNamespace(device=device, enabled=True, world_size=4, rank=0, local_rank=0,
                          backend="tpu_dist", is_main=True)
    state = SimpleNamespace(folder=folder, sidecar=folder / probe._SIDECAR, ctx=ctx, events=[], keys=[],
                            native=pilot.run_pilot)
    for name, binary in (("PY", "python"), ("TORCHRUN", "torchrun")):
        monkeypatch.setenv(name, str(Path(sys.executable).parent / binary))
    monkeypatch.setattr(probe, "version", lambda name: "0.3.0")
    monkeypatch.setattr(torch, "__version__", "2.15.0+cpu")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: ctx.rank)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "tpu_dist")
    monkeypatch.setattr(probe.train, "get_amp_dtype", lambda _: torch.bfloat16)
    monkeypatch.setattr(probe.train, "init_distributed", lambda _: ctx)
    monkeypatch.setattr(probe.train, "cleanup_distributed", lambda: state.events.append("cleanup"))
    cpu_tensor = torch.tensor

    def tensor(values, *, device, dtype):
        assert device is ctx.device
        return cpu_tensor(values, device="cpu", dtype=dtype)

    def reduce(values):
        if values.ndim:
            state.keys.append(values.tolist())
        return values * 4

    def native(parsed_args, context):
        state.events.append("verify")
        assert context is ctx
        pilot.run_alignment(parsed_args, context)

    def alignment(*_):
        state.events.append("alignment")
        assert state.sidecar.is_file()
        raise StopIteration("stop before training")

    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(probe.train, "all_reduce_sum", reduce)
    monkeypatch.setattr(pilot, "run_pilot", native)
    monkeypatch.setattr(pilot, "run_alignment", alignment)
    return state


def _run(args, mode="original"):
    with pytest.raises(StopIteration, match="stop before training"):
        probe.main(["--reducer", mode, *args])


def _inputs(folder):
    return {name: ((folder / name).read_bytes(), (folder / name).stat().st_mtime_ns)
            for name in probe._INPUTS}


@pytest.mark.parametrize("mode", ["original", "no-rebuild"])
def test_immutable_binding_and_resume(args, mode, launch):
    old = _inputs(launch.folder)
    _run(args, mode)
    assert launch.events == ["verify", "alignment", "cleanup"]
    before = launch.sidecar.read_bytes()
    binding = json.loads(before)
    assert binding["reducer"] == mode and binding["trainable_precision"] == "legacy"
    assert binding["amp"] == "torch.bfloat16" and binding["torch"] == "2.15.0+cpu"
    assert binding["arm"] == "C" and binding["world_size"] == 4 and binding["grad_acc_steps"] == 2
    assert set(binding["inputs"]) == set(probe._INPUTS)
    assert str(launch.folder).encode() not in before
    run = launch.folder / f"{launch.folder.name}-C"
    run.mkdir()
    (run / "checkpoint_4.pt").write_bytes(b"synthetic")
    _run([*args, "--stop-after-updates", "3"], mode)
    assert launch.sidecar.read_bytes() == before and _inputs(launch.folder) == old
    launch.events.clear()
    with pytest.raises(ValueError, match="sidecar mismatch"):
        probe.main(["--reducer", "original" if mode == "no-rebuild" else "no-rebuild", *args])
    assert launch.events == ["cleanup"]
    assert launch.sidecar.read_bytes() == before and _inputs(launch.folder) == old


@pytest.mark.parametrize("change", ["precision", "amp", "selector", "distill", "history", "protocol", "arm"])
def test_incompatible_resume_precedes_pilot(args, launch, monkeypatch, change):
    _run(args)
    before = launch.sidecar.read_bytes()
    launch.events.clear()
    if change == "precision" and hasattr(probe.train, "prepare_stack"):
        args = [*args, "--trainable-precision", "fp32"]
    elif change == "precision":
        # Legacy checkouts predate the opt-in parser flag.
        parse = probe.train.parse_args

        def fp32(argv):
            parsed = parse(argv)
            parsed.trainable_precision = "fp32"
            return parsed
        monkeypatch.setattr(probe.train, "parse_args", fp32)
    elif change == "amp":
        monkeypatch.setattr(probe.train, "get_amp_dtype", lambda _: torch.float32)
    elif change == "arm":
        args = [*args, "--arms", "A"]
    else:
        name = dict(selector="selector.pt", distill="distill.pt", history="distill.jsonl",
                    protocol="protocol.json")[change]
        path = launch.folder / name
        path.write_bytes(b" " + path.read_bytes())
    old = _inputs(launch.folder)
    with pytest.raises(ValueError, match="sidecar mismatch"):
        probe.main(["--reducer", "original", *args])
    assert launch.events == ["cleanup"]
    assert launch.sidecar.read_bytes() == before and _inputs(launch.folder) == old


@pytest.mark.parametrize("filename", ["checkpoint_2.pt", "metrics.jsonl", "config.json"])
def test_no_adopting_unbound_alignment(args, launch, filename):
    run = launch.folder / f"{launch.folder.name}-C"
    run.mkdir()
    (run / filename).write_bytes(b"existing")
    with pytest.raises(ValueError, match="Unbound"):
        probe.main(["--reducer", "original", *args])
    assert launch.events == ["cleanup"] and not launch.sidecar.exists()


@pytest.mark.parametrize("problem", [*probe._INPUTS, "incomplete", "nonfinite", "wrong_seed"])
def test_incomplete_preclone_is_never_repaired(args, launch, problem):
    path = launch.folder / "distill.jsonl"
    if problem in probe._INPUTS:
        (launch.folder / problem).unlink()
    elif problem == "wrong_seed":
        record = launch.folder / "protocol.json"
        record.write_text(json.dumps({**json.loads(record.read_bytes()), "seed": 999}))
    else:
        first = path.read_text().splitlines()[0]
        path.write_text(first if problem == "incomplete" else first.replace("0.2", "NaN"))
    before = {p.name: p.read_bytes() for p in launch.folder.iterdir()}
    with pytest.raises(ValueError):
        probe.main(["--reducer", "original", *args])
    assert launch.events == ["cleanup"]
    assert {p.name: p.read_bytes() for p in launch.folder.iterdir()} == before


@pytest.mark.parametrize("problem", ["backend", "device", "world", "rank", "torch", "tpu", "PY", "TORCHRUN"])
def test_wrong_runtime_rejected_before_pilot(args, launch, monkeypatch, problem):
    if problem == "backend":
        monkeypatch.setattr(torch.distributed, "get_backend", lambda: "gloo")
    elif problem == "device":
        launch.ctx.device.type = "cpu"
    elif problem == "world":
        launch.ctx.world_size = 2
    elif problem == "rank":
        launch.ctx.local_rank = 1
    elif problem == "torch":
        monkeypatch.setattr(torch, "__version__", "0.0.0")
    elif problem == "tpu":
        monkeypatch.setattr(probe, "version", lambda _: "0.0.0")
    else:
        monkeypatch.setenv(problem, "other/bin/program")
    with pytest.raises(ValueError):
        probe.main(["--reducer", "original", *args])
    assert launch.events == ["cleanup"] and not launch.sidecar.exists()


def test_all_four_ranks_agree_and_only_leader_publishes(args, launch, monkeypatch):
    plans = []
    parsed = probe.train.parse_args(args)
    for rank in range(4):
        launch.ctx.rank = launch.ctx.local_rank = rank
        launch.ctx.is_main = rank == 0
        monkeypatch.setenv("RANK", str(rank))
        monkeypatch.setenv("LOCAL_RANK", str(rank))
        plans.append(probe._preflight(parsed, launch.ctx, "original"))
    assert plans == [plans[0]] * 4 and launch.keys == [launch.keys[0]] * 4
    assert not launch.sidecar.exists()
    for rank, plan in enumerate(plans):
        launch.ctx.is_main = rank == 0
        probe._seal(launch.ctx, *plan)
    assert launch.sidecar.read_bytes() == plans[0][1]
    launch.ctx.is_main = True
    with pytest.raises(FileExistsError):
        probe._seal(launch.ctx, *plans[0])


@pytest.mark.parametrize("variant", ["reducer", "stop", "peer"])
def test_launch_disagreement_before_any_write(args, launch, monkeypatch, variant):
    parsed = probe.train.parse_args(args)
    probe._preflight(parsed, launch.ctx, "original")
    reference = torch.as_tensor(launch.keys[0], dtype=torch.int32)

    def peers(value):
        if value.ndim:
            return value + 3 * reference
        return value + int(variant == "peer")

    monkeypatch.setattr(probe.train, "all_reduce_sum", peers)
    if variant == "stop":
        args = [*args, "--stop-after-updates", "3"]
    mode = "no-rebuild" if variant == "reducer" else "original"
    with pytest.raises((ValueError, RuntimeError), match="Inconsistent diagnostic|peer rejected"):
        probe.main(["--reducer", mode, *args])
    assert launch.events == ["cleanup"] and not launch.sidecar.exists()


def test_native_check_required_before_binding(args, launch, monkeypatch):
    from textaware import pilot

    def rejected(*_):
        raise ValueError("selector mismatch")

    monkeypatch.setattr(pilot, "run_pilot", rejected)
    with pytest.raises(ValueError, match="selector mismatch"):
        probe.main(["--reducer", "original", *args])
    assert launch.events == ["cleanup"] and not launch.sidecar.exists()


def test_wrong_leaf_dtype_before_ddp(args, isolate, monkeypatch):
    monkeypatch.setattr(probe.train, "main", lambda _: probe.train.DDP(_Leaves().bfloat16()))
    with pytest.raises(RuntimeError, match="trainable precision"):
        probe.main(["--reducer", "original", *args])


@pytest.mark.parametrize("valid", [True, False])
def test_native_pilot_checks_precloned_tensors_before_seal(args, launch, monkeypatch, valid):
    from textaware import pilot, refcoco
    from textaware.config import LLM_NAMES

    parsed = probe.train.parse_args(args)
    protocol = json.loads((launch.folder / "protocol.json").read_bytes())
    protocol.update(manifest="synthetic", teacher="synthetic", examples=4, llm_revision="synthetic",
                    sites=72, maps=4, variant="v10", aggregation="max", distance=2)
    for field in ("lr", "warmup_ratio", "max_grad_norm", "weight_decay", "max_seq_len",
                  "cross_attn_every_n_layers", "xattn_heads", "xattn_head_dim"):
        protocol[field] = getattr(parsed, field)
    (launch.folder / "protocol.json").write_text(json.dumps(protocol))
    protocol.pop("study_id")
    model_config = SimpleNamespace(llm_model_name=LLM_NAMES[parsed.llm], llm_revision="synthetic",
                                   softwhere_topk_patches=72,
                                   num_foveal_tokens=4, softwhere_variant="v10",
                                   softwhere_agg="max", softwhere_nms_min_dist=2)
    optimizer = dict(param_groups=[dict(params=[0], lr=.1)],
                     state={0: dict(step=2, exp_avg=torch.zeros(1), exp_avg_sq=torch.zeros(1))})
    state = dict(step=2, protocol=protocol, optimizer=optimizer, head={"a": torch.ones(1)},
                 scheduler=dict(last_epoch=2, _last_lr=[.1]))
    torch.save(state, launch.folder / "distill.pt")
    torch.save({"a": torch.ones(1) if valid else torch.zeros(1)}, launch.folder / "selector.pt")
    before = _inputs(launch.folder)
    monkeypatch.setattr(pilot, "run_pilot", launch.native)
    monkeypatch.setattr(pilot, "build_model_config", lambda _: model_config)
    monkeypatch.setattr(pilot, "digest", lambda _: "synthetic")
    monkeypatch.setattr(pilot, "barrier", lambda _: None)
    monkeypatch.setattr(refcoco, "Images", lambda root, split: range(4) if split == "engineering" else ())
    if valid:
        _run(args)
        assert launch.events == ["alignment", "cleanup"]
    else:
        with pytest.raises(ValueError, match="Selector does not match"):
            probe.main(["--reducer", "original", *args])
        assert launch.events == ["cleanup"] and not launch.sidecar.exists()
    assert _inputs(launch.folder) == before


def test_sidecar_cannot_adopt_a_copied_trial(args, launch):
    _run(args)
    launch.events.clear()
    other = launch.folder.parent.parent / "other" / launch.folder.name
    other.mkdir(parents=True)
    for path in launch.folder.iterdir():
        (other / path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="sidecar mismatch"):
        probe.main(["--reducer", "original", *args, "--output-dir", str(other.parent)])
    assert launch.events == ["cleanup"]
