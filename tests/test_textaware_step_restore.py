"""Synthetic PR62 restore checks. No checkpoints, caption files, model hub or process group."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from textaware import step_restore as restore


class _LM(nn.Linear):
    def activation_checkpointing_enable(self, *, activation_checkpointing_kwargs):
        self.activation_options = activation_checkpointing_kwargs

    def gradient_checkpointing_enable(self, **kwargs):
        pytest.fail("Must preserve run_alignment's activation checkpointing API")


class _C(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = _LM(3, 2)
        self.vision_encoder = nn.Linear(2, 2)
        self.resampler = nn.Linear(3, 2)
        self.xattn_blocks = nn.ModuleList()
        self.media_marker_delta = None

    def setup_tokenizer(self, tokenizer):
        self.image_token_id = 7

    def configure_trainable_parameters(self):
        self.requires_grad_(False)
        self.resampler.requires_grad_(True)
        return list(self.resampler.parameters())


class _DDP(nn.Module):
    def __init__(self, model, *, device_ids):
        super().__init__()
        assert device_ids is None
        self.module = model
        self.require_backward_grad_sync = True


class _Captions:
    size = 558_115

    def __init__(self, processor, directory, width):
        assert processor.question_aware and directory == Path("captions")
        self.max_seq_len = width

    def __len__(self):
        return self.size

    def __getitem__(self, _):
        pytest.fail("Restoration must not fetch examples")


def _payload(state):
    buf = BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


@pytest.fixture
def toy(monkeypatch, request):
    original = random.getstate(), np.random.get_state(), torch.get_rng_state()
    seed = getattr(request, "param", 42)
    args = NS(seed=seed, pilot=Path("pilot"), data_dir=Path("captions"),
              cache_dir=Path("cache"), lookwhere_checkpoint=Path("teacher"))
    ctx = NS(enabled=True, world_size=4, rank=2, local_rank=2, device=torch.device("cpu"))
    identity = dict(arm="C", seed=seed, selector_sha256="a"*64)
    cfg = NS(text_config=None, dtype=torch.bfloat16, lookwhere_checkpoint="teacher",
             llm_model_name="toy", llm_revision="synthetic")
    config = dict(updates=2000, lr=1e-4, weight_decay=0., warmup_ratio=.03, dtype="torch.bfloat16")
    linear = nn.Linear(3, 2)
    opt = torch.optim.AdamW(linear.parameters(), lr=config["lr"], weight_decay=0.)
    sched = restore.train.build_lr_scheduler(opt, 2000, .03, config["lr"])
    # Produce AdamW state and the actual warmup/cosine boundary without a forward pass.
    for p in linear.parameters():
        p.grad = torch.ones_like(p)
    for _ in range(128):
        opt.step()
        sched.step()
    state = dict(resampler=linear.state_dict(), xattn_blocks={}, media_marker_delta=None,
                 optimizer=opt.state_dict(), lr_scheduler=sched.state_dict(), scaler={},
                 step=8192, grad_acc_steps=64, schedule=config, pilot=identity,
                 llm_model_name=cfg.llm_model_name, llm_revision=cfg.llm_revision)
    payload = _payload(state)
    audit = restore.audit
    receipt = dict(checkpoint_sha256=sha256(payload).hexdigest(),
                   tensors_sha256=audit._sha({k: audit._tensor(v) for k, v in state["resampler"].items()}),
                   optimizer_sha256=audit._sha(audit._tree(state["optimizer"])),
                   scheduler_sha256=audit._sha(state["lr_scheduler"]),
                   scaler_sha256=audit._sha({}), selector_sha256="a"*64, teacher_sha256="b"*64,
                   distill_sha256="c"*64, manifest_sha256="d"*64)
    meta = dict(**identity, checkpoint_sha256=receipt["checkpoint_sha256"], distill_sha256="c"*64,
                updates_at_restore=128, schedule_updates=2000, microbatches_at_restore=8192,
                max_seq_len=128, fixed_padding=True, dtype="torch.bfloat16")
    t = NS(args=args, ctx=ctx, state=state, payload=payload, meta=meta, cfg=cfg, receipt=receipt,
           token=NS(pad_token_id=0), reads=0)

    def spec(a, s, arm, teacher):
        assert (a, s, arm, teacher) == (args, seed, "C", receipt["teacher_sha256"])
        return None, Path("synthetic"), identity, 8192, dict(manifest="d"*64, examples=558_115)

    def check(a, context):
        assert context is ctx and a.pilot_dir == args.pilot and a.data_dir == args.data_dir
        assert a.checkpoint_sha256 == receipt["checkpoint_sha256"] and (a.seed, a.arm) == (seed, "C")
        return cfg, {}, None, 558_115, meta

    def read():
        t.reads += 1
        return t.payload

    monkeypatch.setattr(restore.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(restore.pilot_restore, "_receipt", lambda *_: receipt)
    monkeypatch.setattr(restore.pilot_restore, "pilot_spec", spec)
    monkeypatch.setattr(restore.profile, "_checkpoint", check)
    monkeypatch.setattr(restore.profile, "_file", lambda _: NS(read_bytes=read))
    monkeypatch.setattr(restore.train, "DDP", _DDP)
    monkeypatch.setattr(restore.train, "get_amp_dtype", lambda _: torch.bfloat16)
    monkeypatch.setitem(sys.modules, "textaware.data", NS(
        FlamingoProcessor=lambda _: NS(tokenizer=t.token), AlignmentDataset=_Captions))
    monkeypatch.setitem(sys.modules, "textaware.model", NS(TextAwareForConditionalGeneration=_C))
    yield t
    random.setstate(original[0])
    np.random.set_state(original[1])
    torch.set_rng_state(original[2])


def _rng():
    return random.random(), float(np.random.rand()), torch.rand(4).tolist()


@pytest.mark.parametrize("toy", [42, 43], indirect=True)
def test_repeated_restore_exact_and_host_only(toy):
    step = restore.build_step(toy.args, toy.ctx)
    assert json.loads(json.dumps(step.info)) == dict(
        seed=toy.args.seed, arm="C", epoch=0, updates=128, sample_count=558_115,
        checkpoint_sha256=toy.receipt["checkpoint_sha256"], selector_sha256="a"*64, teacher_sha256="b"*64)
    assert step.raw is step.ddp.module and step.tokenizer is toy.token and step.dataset.max_seq_len == 129
    assert step.device == toy.ctx.device and step.raw.language_model.weight.dtype == torch.bfloat16
    assert step.raw.language_model.activation_options == {"use_reentrant": False}
    assert step.raw.resampler.weight.dtype == torch.float32
    assert step.raw.pilot == toy.state["pilot"]
    assert not step.scaler.is_enabled()
    rng = _rng()
    raw, ddp = step.raw, step.ddp
    for _ in range(2):
        optimizer, scheduler, scaler = step.optimizer, step.scheduler, step.scaler
        for p in step.trainable:
            p.grad = torch.full_like(p, -7.)
        optimizer.step()
        scheduler.step()
        assert scheduler.last_epoch == 129
        optimizer.param_groups[0]["lr"] = .25
        optimizer.state[step.trainable[0]]["exp_avg_sq"].zero_()
        raw._media_state = {"stale": True}
        ddp.eval()
        ddp.require_forward_param_sync = False
        _rng()
        step.restore()
        assert _rng() == rng
        assert step.ddp is ddp and step.raw is raw and raw.training and ddp.training
        assert ddp.require_forward_param_sync and raw._media_state is None
        assert step.optimizer is not optimizer and step.scheduler is not scheduler and step.scaler is not scaler
        assert step.scheduler.optimizer is step.optimizer and step.scheduler.last_epoch == 128
        assert step.scheduler.state_dict() == toy.state["lr_scheduler"]
        assert step.optimizer.state_dict()["param_groups"] == toy.state["optimizer"]["param_groups"]
        for i, (name, p) in enumerate(raw.resampler.named_parameters()):
            assert p is step.trainable[i] and p.grad is None
            assert torch.equal(p, toy.state["resampler"][name])
            for k, v in step.optimizer.state[p].items():
                assert torch.equal(v, toy.state["optimizer"]["state"][i][k])
    assert toy.reads == 1


@pytest.mark.parametrize(("field", "value"), [
    ("arm", "A"), ("seed", 43), ("fixed_padding", False), ("microbatches_at_restore", 8191),
    ("updates_at_restore", 127), ("schedule_updates", 128), ("max_seq_len", 256),
    ("selector_sha256", "e"*64), ("distill_sha256", "e"*64), ("dtype", "torch.float16"),
])
def test_wrong_source(toy, field, value):
    toy.meta[field] = value
    with pytest.raises(ValueError):
        restore.build_step(toy.args, toy.ctx)


@pytest.mark.parametrize("component", ["tensors", "optimizer", "scheduler", "scaler"])
def test_live_hash_checked_against_receipt(toy, component):
    toy.receipt[component + "_sha256"] = "f"*64
    with pytest.raises(ValueError, match="digest mismatch"):
        restore.build_step(toy.args, toy.ctx)


def test_late_damage_fails_before_load(toy):
    step = restore.build_step(toy.args, toy.ctx)
    step._payload += b"tampered"
    with pytest.raises(ValueError, match="Pristine checkpoint"):
        step.restore()


def test_param_order(toy):
    toy.state["resampler"] = dict(reversed(toy.state["resampler"].items()))
    toy.payload = _payload(toy.state)
    toy.receipt["checkpoint_sha256"] = toy.meta["checkpoint_sha256"] = sha256(toy.payload).hexdigest()
    with pytest.raises(ValueError, match="parameter order"):
        restore.build_step(toy.args, toy.ctx)


def test_padding_and_population(toy, monkeypatch):
    toy.token.pad_token_id = 7
    with pytest.raises(ValueError, match="padding"):
        restore.build_step(toy.args, toy.ctx)
    toy.token.pad_token_id = 0
    monkeypatch.setattr(_Captions, "size", 558_114)
    with pytest.raises(ValueError, match="population"):
        restore.build_step(toy.args, toy.ctx)


def test_refuse_online_or_bad_context(toy, monkeypatch):
    monkeypatch.setattr(restore.constants, "HF_HUB_OFFLINE", False)
    with pytest.raises(ValueError, match="OFFLINE"):
        restore.build_step(toy.args, toy.ctx)
    toy.ctx.world_size = 1
    with pytest.raises(ValueError, match="four DDP"):
        restore.build_step(toy.args, toy.ctx)
    toy.args.seed = 41
    with pytest.raises(ValueError, match="C42 or C43"):
        restore.build_step(toy.args, toy.ctx)
    assert toy.reads == 0


def test_recheck_live_parameter_order_and_sync(toy):
    step = restore.build_step(toy.args, toy.ctx)
    optimizer = step.optimizer
    step.ddp.require_backward_grad_sync = False
    with pytest.raises(ValueError, match="no_sync"):
        step.restore()
    step.ddp.require_backward_grad_sync = True
    step.trainable.reverse()
    with pytest.raises(ValueError, match="parameter order"):
        step.restore()
    assert step.optimizer is optimizer


def test_reject_consumed_config_and_wrong_precision(toy):
    toy.cfg.text_config = {}
    with pytest.raises(ValueError, match="pretrained"):
        restore.build_step(toy.args, toy.ctx)
    toy.cfg.text_config = None
    toy.cfg.dtype = torch.float16
    with pytest.raises(ValueError, match="BF16"):
        restore.build_step(toy.args, toy.ctx)
    assert toy.reads == 0
