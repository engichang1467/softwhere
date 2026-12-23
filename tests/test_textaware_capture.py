"""Synthetic saved-state replay only. No distributed launch or pretrained models."""
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("datasets")
pytest.importorskip("transformers")

from textaware import data, model, pilot, train
from textaware.config import QWEN3_REVISION
from tools import profile_textaware as capture
import wandb_xprof


@pytest.fixture
def work():
    with TemporaryDirectory(dir=".") as folder:
        yield Path(folder)


@lru_cache(maxsize=2)
def saved_schedule(update):
    # Use the real scheduler with one dummy CPU leaf. Advance only the LR clock.
    opt = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=1e-4, weight_decay=0.)
    sched = train.build_lr_scheduler(opt, 600 if update == 600 else 2000, .03, 1e-4)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="torch.optim.lr_scheduler")
        for _ in range(update):
            sched.step()
    assert not opt.state
    return sched.state_dict()


def saved_optimizer(update):
    state = {"step": torch.tensor(float(update)), "exp_avg": torch.zeros(1), "exp_avg_sq": torch.zeros(1)}
    return {"param_groups": [{"lr": saved_schedule(update)["_last_lr"][0], "params": [0]}], "state": {0: state}}


def bundle(work, arm, seed=42):
    args = capture.parse_args(["--pilot-dir", str(work), "--output", str(work / "profiles"),
                               "--data-dir", str(work), "--lookwhere-checkpoint",
                               str(work / "lookwhere_dinov2.pt"), "--arm", arm, "--seed", str(seed)])
    manifest = work / "blip_laion_cc_sbu_558k.json"
    manifest.write_text("synthetic")
    args.lookwhere_checkpoint.write_bytes(b"teacher")
    ctx = SimpleNamespace(device=torch.device("cpu"), rank=0, world_size=4, enabled=False)
    p = dict(seed=seed, device_type="cpu", world_size=4, manifest=capture._sha(manifest),
             teacher=capture._sha(args.lookwhere_checkpoint), llm_revision=QWEN3_REVISION,
             examples=35, batch_size=4, grad_acc_steps=64, effective_batch=256, distill_steps=600,
             max_steps=2000, max_seq_len=8, sites=72, maps=4, distance=2, variant="v10", aggregation="max",
             lr=1e-4, weight_decay=0., warmup_ratio=.03, max_grad_norm=1.,
             xattn_heads=8, xattn_head_dim=64, cross_attn_every_n_layers=4)
    base = work / f"seed-{seed}"
    base.mkdir()
    (base / "protocol.json").write_text(json.dumps(dict(p, study_id="test")))
    head = dict(weight=torch.ones(1, 1))
    torch.save(dict(head=head, protocol=p, step=600, scheduler=saved_schedule(600),
                    optimizer=saved_optimizer(600)), base / "distill.pt")
    torch.save(head, base / "selector.pt")
    if arm == "S":
        return args, ctx, base / "distill.pt"
    run = base / f"seed-{seed}-{arm}"
    run.mkdir()
    mode, connector = pilot.ARMS[arm]
    selector = capture._sha(base / "selector.pt")
    a = train.parse_args(["--dataset", "llava-pretrain", "--data-dir", str(work), "--arms", arm, "--seed", str(seed),
                          "--lookwhere-checkpoint", str(args.lookwhere_checkpoint), "--fixed-padding",
                          "--batch-size", "4", "--grad-acc-steps", "64", "--max-seq-len", "8",
                          "--distill-steps", "600", "--max-steps", "2000", "--stop-after-updates", "128"])
    settings = dict(vars(a), wandb_id=f"test-{arm}", head_digest=selector, selector_head=str(base / "selector.pt"),
                    arm=arm, selection_mode=mode, connector_type=connector)
    config = train.build_model_config(SimpleNamespace(**settings))
    config.dtype = train.get_amp_dtype(ctx.device)
    (run / "config.json").write_text(json.dumps(dict(args=settings, model_config=config.to_dict()), default=str))
    schedule = {k: p[k] for k in ("seed", "world_size", "max_seq_len", "batch_size", "grad_acc_steps",
                                  "lr", "weight_decay", "warmup_ratio", "max_grad_norm")}
    schedule.update(updates=2000, fixed_padding=True, dtype=str(train.get_amp_dtype(ctx.device)),
                    diversity_loss_weight=0.)
    path = run / "checkpoint_8192.pt"
    raw = Alignment(config)
    raw.resampler.weight.detach().fill_(2.)
    raw.pilot = dict(arm=arm, seed=seed, selector_sha256=selector)
    train.save_trainable(path, raw, SimpleNamespace(state_dict=lambda: saved_optimizer(128)),
                         SimpleNamespace(state_dict=lambda: saved_schedule(128)),
                         8192, grad_acc_steps=64, schedule=schedule)
    return args, ctx, path


class Student(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head = nn.Linear(1, 1, bias=False)
        self.teacher = nn.Identity().eval()

    def forward(self, x):
        assert self.training and not self.teacher.training
        return self.head(x).mean()


class Alignment(nn.Module):
    image_token_id = 11

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = nn.Identity()
        self.language_model.gradient_checkpointing_enable = self.set_gc
        self.xattn_blocks = nn.ModuleList()
        self.resampler = nn.Linear(1, 1, bias=False)
        self.media_marker_delta = nn.Parameter(torch.zeros(1)) if config.connector_type == "gated" else None

    def setup_tokenizer(self, tokenizer):
        assert tokenizer.pad_token_id == 0

    def set_gc(self, gradient_checkpointing_kwargs):
        assert gradient_checkpointing_kwargs == {"use_reentrant": False}
        self.checkpointing = True

    def configure_trainable_parameters(self):
        return list(self.parameters())

    def forward(self, pixel_values, input_ids, use_cache, **kwargs):
        assert self.training and self.checkpointing and not use_cache
        assert input_ids.shape == (1, 8)
        ce = self.resampler(pixel_values).mean()
        if self.media_marker_delta is not None:
            ce = ce + self.media_marker_delta.sum()
        return SimpleNamespace(loss=ce, spatial_kl=ce * 2, diversity_loss=ce * 9)


def example(i):
    return dict(pixel_values=torch.tensor([i + 1.]), input_ids=torch.tensor([11, 9, 1]),
                labels=torch.tensor([-100, -100, 1]), question_mask=torch.tensor([False, True, False]),
                attention_mask=torch.ones(3, dtype=torch.long))


@pytest.mark.parametrize("arm", list("SABCD"))
def test_replay_with_no_update(arm, work, monkeypatch):
    args, ctx, path = bundle(work, arm, seed=43)
    digest = capture._sha(path)
    monkeypatch.setattr(pilot, "Images", lambda _: [example(i)["pixel_values"] for i in range(35)])
    monkeypatch.setattr(pilot, "SpatialDistiller", Student)
    monkeypatch.setattr(model, "TextAwareForConditionalGeneration", Alignment)
    monkeypatch.setattr(data, "FlamingoProcessor",
                        lambda _: SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0)))

    def dataset(processor, root, length):
        assert processor.question_aware and length == 9
        return [example(i) for i in range(35)]

    monkeypatch.setattr(data, "AlignmentDataset", dataset)
    seen = []
    grads = []

    class Capture(nullcontext):
        def __init__(self, device, label, n, **kwargs):
            super().__init__(self)
            assert n == 8 and kwargs["start_step"] == 3 and kwargs["active_steps"] == 5
            assert kwargs["profile_dir"] == args.output / "rank-0"

        @contextmanager
        def step_context(self, i, label):
            assert label == f"textaware_{arm}_r0"
            seen.append(i)
            yield

    monkeypatch.setattr(wandb_xprof, "XProfCapture", Capture)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: pytest.fail("Unexpected optimizer"))
    raw, batches, info = capture._prepare(args, ctx)
    assert info["updates_at_restore"] == (600 if arm == "S" else 128)
    assert info["schedule_updates"] == (600 if arm == "S" else 2000)
    assert info["microbatches_at_restore"] == (38400 if arm == "S" else 8192)
    assert info["optimizer_updates"] == 0
    p = raw.head.weight if arm == "S" else raw.resampler.weight
    assert p.item() == (1 if arm == "S" else 2)
    p.register_hook(lambda grad: grads.append(grad.item()))
    before = [t.detach().clone() for t in raw.parameters()]
    capture._capture(raw, batches, info, args.output, ctx)
    assert seen == [3, 4, 5, 6, 7]
    order = train.epoch_indices(35, 0, 0, 4, 43)[:8]
    assert grads == [(i + 1)*(1 if arm == "S" else 3)/64 for i in order]
    assert all(t.grad is None and torch.equal(t, old) for t, old in zip(raw.parameters(), before, strict=True))
    assert capture._sha(path) == digest == info["checkpoint_sha256"] and not args.output.exists()


@pytest.mark.parametrize("fault", [
    "absent", "distill", "selector", "manifest", "teacher", "seed", "arm", "identity",
    "revision", "step", "scheduler", "precision", "padding", "pin", "nan", "moments",
])
def test_fail_closed(work, fault):
    args, ctx, path = bundle(work, "D")
    base = work / "seed-42"
    if fault == "absent":
        path.unlink()
    elif fault == "pin":
        args.checkpoint_sha256 = "f"*64
    elif fault == "distill":
        state, _ = capture._read_state(base / "distill.pt")
        state["scheduler"]["last_epoch"] -= 1
        torch.save(state, base / "distill.pt")
    elif fault in ("selector", "nan"):
        t = torch.zeros(1, 1)
        if fault == "nan":
            t.fill_(float("nan"))
        torch.save({"weight": t}, base / "selector.pt")
    elif fault in ("manifest", "teacher"):
        f = args.lookwhere_checkpoint if fault == "teacher" else work / "blip_laion_cc_sbu_558k.json"
        f.write_bytes(b"changed")
    else:
        state, _ = capture._read_state(path)
        if fault == "arm":
            state["pilot"]["arm"] = "B"
        elif fault == "seed":
            state["pilot"]["seed"] = 43
        elif fault == "identity":
            state["pilot"]["selector_sha256"] = "a"*64
        elif fault == "revision":
            state["llm_revision"] = "abc"
        elif fault == "step":
            state["step"] -= 1
        elif fault == "scheduler":
            state["lr_scheduler"]["last_epoch"] -= 1
        elif fault == "moments":
            del state["optimizer"]["state"][0]["exp_avg_sq"]
        elif fault == "precision":
            state["schedule"]["dtype"] = "other"
        elif fault == "padding":
            state["schedule"]["fixed_padding"] = False
        torch.save(state, path)
    with pytest.raises(ValueError):
        capture._checkpoint(args, ctx)
    assert not args.output.exists()


def test_disjoint_ranks_and_active_one(work):
    args, ctx, _ = bundle(work, "S")
    args.active = 1
    info = capture._checkpoint(args, ctx)[-1]
    dataset = torch.arange(35)
    ids = [capture._batches(dataset, info, r, ctx.device, None, None) for r in range(4)]
    assert all(len(v) == 4 for v in ids)
    assert len({int(x.item()) for v in ids for x in v}) == 16
    args.active = 5
    args.warmup = 4
    with pytest.raises(ValueError, match="window"):
        capture._checkpoint(args, ctx)


@pytest.mark.parametrize("fault", [None, "missing", "duplicate", "wrong_rank", "incomplete", "truncated"])
def test_seal_requires_four_complete_windows(work, fault):
    info = dict(arm="D", warmup=3, active=5 if fault == "incomplete" else 1)
    for rank in range(4):
        folder = work / f"rank-{rank}"
        folder.mkdir()
        i = 0 if fault == "wrong_rank" and rank == 3 else rank
        events = [dict(name="process_name", pid=10, args=dict(name="/device:TPU:0")),
                  dict(pid=10, name="private-op", ph="X", ts=2, dur=1),
                  dict(name=f"textaware_D_r{i}#3", ph="X", cat="user_annotation", ts=0, dur=10+rank)]
        trace = dict(traceEvents=events, truncated=(fault == "truncated" and rank == 1))
        (folder / "private.pt.trace.json").write_text(json.dumps(trace))
        if not (fault == "missing" and rank == 3):
            (folder / "private.xplane.pb").write_bytes(bytes([0 if fault == "duplicate" else rank]))
    if fault:
        with pytest.raises(ValueError):
            capture._seal(work, info)
        assert not (work / "capture.json").exists()
    else:
        result = capture._seal(work, info)
        assert len(result["ranks"]) == 4
        receipt = (work / "capture.json").read_text()
        assert json.loads(receipt) == result and "private" not in receipt and str(work.resolve()) not in receipt


def test_stack_does_not_cast_or_broadcast():
    expected = dict(marker=torch.ones(1, 2))
    for t in (torch.ones(2), torch.ones(1, 2).half(), torch.full((1, 2), float("nan"))):
        with pytest.raises(ValueError, match="tensor"):
            capture._verify_stack(expected, dict(marker=t))


@pytest.mark.parametrize("arm", list("ABCD"))
def test_stopped_arm_uses_only_registered_checkpoint(work, arm):
    args, ctx, path = bundle(work, arm)
    args.checkpoint_sha256 = capture._sha(path)
    assert path.name == "checkpoint_8192.pt"
    # A later file must neither outrank nor substitute for the registered stop.
    (path.parent / "checkpoint_128000.pt").write_bytes(b"irrelevant")
    _, state, _, _, info = capture._checkpoint(args, ctx)
    assert state["step"] == 8192 and state["schedule"]["updates"] == 2000
    assert state["lr_scheduler"]["last_epoch"] == info["updates_at_restore"] == 128
    assert state["lr_scheduler"]["_schedulers"][1]["last_epoch"] == 68
    assert info["checkpoint_sha256"] == args.checkpoint_sha256
    path.unlink()
    with pytest.raises(ValueError, match="Missing"):
        capture._checkpoint(args, ctx)


@pytest.mark.parametrize("stop", ["missing", None, 127, 129, 2000, 128.0, "128"])
def test_reject_wrong_training_limit(work, stop):
    args, ctx, path = bundle(work, "C")
    config = path.parent / "config.json"
    data = json.loads(config.read_text())
    if stop == "missing":
        del data["args"]["stop_after_updates"]
    else:
        data["args"]["stop_after_updates"] = stop
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="registered stop"):
        capture._checkpoint(args, ctx)


@pytest.mark.parametrize("fault", ["horizon", "cosine", "adam", "final", "metadata", "stage1"])
def test_reject_mixed_training_boundaries(work, fault):
    args, ctx, path = bundle(work, "S" if fault == "stage1" else "A")
    state, _ = capture._read_state(path)
    if fault == "horizon":
        state["schedule"]["updates"] = 128
    elif fault == "cosine":
        state["lr_scheduler"]["_schedulers"][1]["T_max"] = 68
    elif fault == "adam":
        state["optimizer"]["state"][0]["step"] = 2000
    elif fault == "final":
        state["step"] = 128000
    elif fault == "metadata":
        config = path.parent / "config.json"
        data = json.loads(config.read_text())
        data["args"]["max_steps"] = 128
        config.write_text(json.dumps(data))
    else:
        state["step"] = 128
        state["scheduler"] = saved_schedule(128)
        state["optimizer"] = saved_optimizer(128)
    torch.save(state, path)
    with pytest.raises(ValueError):
        capture._checkpoint(args, ctx)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("fault", [None, "seal", "status", "capture"])
def test_capture_lifetime(work, monkeypatch, capsys, rank, fault):
    """Drive main on one simulated rank, with CPU tensors and no process group."""
    import device_utils

    events = []
    ctx = SimpleNamespace(enabled=True, world_size=4, rank=rank, is_main=rank == 0,
                          device=SimpleNamespace(type="tpu"))
    error = ValueError("Invalid trace")
    tensor = torch.tensor

    def cpu_tensor(values, *, dtype, device):
        assert device is ctx.device
        return tensor(values, dtype=dtype)

    def reduce_sum(value):
        if value.numel() == 32:  # Initial checkpoint identity check.
            return value * ctx.world_size
        assert value.tolist() == [int(ctx.is_main and fault == "seal")]
        events.append("status")
        if fault == "status":
            raise RuntimeError("Collective failed")
        return tensor([int(fault == "seal")], dtype=value.dtype)

    def replay(*args):
        events.append("capture")
        if fault == "capture":
            raise ValueError("Capture failed")

    def seal(output, info):
        assert ctx.is_main and output.is_dir()
        events.append("seal")
        if fault == "seal":
            raise error
        events.append("receipt closed")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(train, "init_distributed", lambda _: ctx)
    monkeypatch.setattr(train, "cleanup_distributed", lambda: events.append("cleanup"))
    monkeypatch.setattr(device_utils, "all_reduce_sum", reduce_sum)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", lambda raw: raw)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(capture, "_prepare", lambda *_: (object(), [], {}))
    monkeypatch.setattr(capture, "_capture", replay)
    monkeypatch.setattr(capture, "_seal", seal)
    argv = ["--pilot", str(work), "--output", str(work / "profile"), "--data-dir", str(work),
            "--lookwhere-checkpoint", str(work / "teacher"), "--arm", "A", "--seed", "42"]
    if fault == "seal" and ctx.is_main:
        with pytest.raises(ValueError) as exc:
            capture.main(argv)
        assert exc.value is error
    elif fault == "seal":
        with pytest.raises(RuntimeError, match="Rank zero failed"):
            capture.main(argv)
    elif fault == "status":
        with pytest.raises(RuntimeError, match="Collective failed"):
            capture.main(argv)
    elif fault == "capture":
        with pytest.raises(ValueError, match="Capture failed"):
            capture.main(argv)
    else:
        capture.main(argv)

    expected = ["barrier", "capture"]
    if fault != "capture":
        expected.append("barrier")
        if ctx.is_main:
            expected.append("seal")
            if fault != "seal":
                expected.append("receipt closed")
        expected.append("status")
    assert events == [*expected, "cleanup"]
    assert ("Verified " in capsys.readouterr().out) == (ctx.is_main and fault is None)
