"""Synthetic PR #59 receipt checks. No model downloads or training data."""

from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from textaware import evaluate, pilot_restore as reader, train
from textaware.pilot import ARMS, digest
from tools import textaware_pilot_report as report
from tools import textaware_recovery_audit as recovery


@pytest.fixture
def root():
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        yield Path(folder)


def _optimizer(params, horizon, update):
    # Only the scheduler advances. Supply synthetic, correctly shaped moments.
    params = list(params)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.)
    sched = train.build_lr_scheduler(opt, horizon, .03, 1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(update):
            sched.step()
    state = opt.state_dict()
    state["state"] = {i: dict(step=torch.tensor(float(update)), exp_avg=torch.zeros_like(t),
                             exp_avg_sq=torch.zeros_like(t)) for i, t in enumerate(params)}
    return state, sched.state_dict()


class _Tiny(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.resampler = nn.Module()
        self.resampler.head = nn.Linear(3, 2)
        self.resampler.project = nn.Linear(2, 4)
        if config.selection_mode == "question_aware":
            self.resampler.question_projection = nn.Linear(4, 3, bias=False)
        self.xattn_blocks = nn.ModuleList()
        self.media_marker_delta = None
        if config.connector_type == "gated":
            self.xattn_blocks.append(nn.Linear(4, 4).bfloat16())
            self.media_marker_delta = nn.Parameter(torch.ones(4, dtype=torch.bfloat16))

    def setup_tokenizer(self, tokenizer):
        self.tokenizer = tokenizer


def _bundle(root, monkeypatch, arm="D", seed=42):
    teacher = root / "lookwhere_dinov2.pt"
    teacher.write_bytes(b"synthetic")
    pin = digest(teacher)
    monkeypatch.setitem(report.FIXED, "teacher", pin)
    args = Namespace(pilot=root, lookwhere_checkpoint=teacher, cache_dir=None)
    folder = root / f"seed-{seed}"
    run = folder / f"{folder.name}-{arm}"
    run.mkdir(parents=True)
    study = "a" * 32
    p = dict(report.FIXED, seed=seed, examples=1024, manifest="b" * 64, max_seq_len=128,
             variant="v10", aggregation="max", cross_attn_every_n_layers=4, xattn_head_dim=64, xattn_heads=8)
    (folder / "protocol.json").write_text(json.dumps(dict(p, study_id=study)))
    head = nn.Linear(3, 2)
    opt, scheduler = _optimizer(head.parameters(), 600, 600)
    torch.save(dict(head=head.state_dict(), step=600, protocol=p, optimizer=opt, scheduler=scheduler),
               folder / "distill.pt")
    torch.save(head.state_dict(), folder / "selector.pt")
    selector = digest(folder / "selector.pt")
    launch = train.parse_args(["--dataset", "llava-pretrain", "--data-dir", "unused", "--arms", arm, "--seed", str(seed),
                               "--lookwhere-checkpoint", str(teacher), "--batch-size", "4",
                               "--grad-acc-steps", "64", "--max-seq-len", "128", "--fixed-padding",
                               "--max-steps", "2000", "--stop-after-updates", "128", "--check-answer-every", "32"])
    launch.selection_mode, launch.connector_type = ARMS[arm]
    launch.arm, launch.head_digest, launch.wandb_id, launch.resume = arm, selector, f"{study}-{arm}", run.name
    cfg = train.build_model_config(launch)
    cfg.dtype = torch.bfloat16
    (run / "config.json").write_text(json.dumps(dict(args=vars(launch), model_config=cfg.to_dict()), default=str))
    net = _Tiny(cfg)
    params = [*net.resampler.parameters(), *net.xattn_blocks.parameters()]
    if net.media_marker_delta is not None:
        params.append(net.media_marker_delta)
    opt, scheduler = _optimizer(params, 2000, 128)
    schedule = dict(updates=2000, fixed_padding=True, diversity_loss_weight=0., dtype="torch.bfloat16",
                    **{k: p[k] for k in ("seed", "batch_size", "grad_acc_steps", "world_size", "max_seq_len",
                                         "lr", "weight_decay", "warmup_ratio", "max_grad_norm")})
    state = dict(step=8192, grad_acc_steps=64, schedule=schedule, scaler={}, optimizer=opt,
                 pilot=dict(seed=seed, arm=arm, selector_sha256=selector), lr_scheduler=scheduler,
                 llm_model_name=cfg.llm_model_name, llm_revision=cfg.llm_revision,
                 resampler=net.resampler.state_dict(), xattn_blocks=net.xattn_blocks.state_dict(),
                 media_marker_delta=net.media_marker_delta)
    torch.save(state, run / "checkpoint_8192.pt")
    for sub in ("receipts", "rechecks"):
        (root / sub).mkdir()
    for stage, u in (("S", 600), (arm, 128)):
        result = recovery.audit(root, seed, stage, u)
        receipt = dict(result, input_summary_checked=True, previous={"update": 1})
        checked = dict(receipt, manifest_bytes_checked=True, manifest_digest_checked=True)
        name = f"{stage}{seed}-{u}.json"
        (root / "receipts" / name).write_text(json.dumps(receipt))
        (root / "rechecks" / name).write_text(json.dumps(checked))
        monkeypatch.setitem(reader._RECHECKS, f"{stage}{seed}", recovery._sha(checked))
    return args, seed, arm, pin


@pytest.mark.parametrize("arm,seed", [("A", 42), ("C", 43), ("B", 42), ("D", 43)])
def test_native_restore_and_original_horizon(root, monkeypatch, arm, seed):
    request = _bundle(root, monkeypatch, arm, seed)
    spec = reader.pilot_spec(*request)
    cfg, path, identity, steps, protocol = spec
    assert path.name == "checkpoint_8192.pt" and steps == 8192
    assert protocol["completed_updates"] == 128 and protocol["max_steps"] == 2000
    assert protocol["development_only"] is True and cfg.selector_head is None
    assert (cfg.selection_mode, cfg.connector_type) == ARMS[arm]
    monkeypatch.setattr(evaluate, "TextAwareForConditionalGeneration", _Tiny)
    monkeypatch.setattr(evaluate, "FlamingoProcessor", lambda config: Namespace(tokenizer=object()))
    model, processor = evaluate.restore(spec, torch.device("cpu"))
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert not model.training and model.pilot == identity == state["pilot"]
    assert model.tokenizer is processor.tokenizer
    for key in ("resampler", "xattn_blocks"):
        torch.testing.assert_close(getattr(model, key).state_dict(), state[key], rtol=0, atol=0)
    torch.testing.assert_close(model.media_marker_delta, state["media_marker_delta"], rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["teacher", "receipt", "repin", "stop", "seed", "distill", "selector",
                                   "horizon", "microbatch", "scheduler", "arm", "project", "bytes", "marker"])
def test_corruption_rejected(root, monkeypatch, fault):
    request = _bundle(root, monkeypatch)
    folder = root / "seed-42"
    run = folder / "seed-42-D"
    file = run / "checkpoint_8192.pt"
    if fault == "teacher":
        request[0].lookwhere_checkpoint.write_bytes(b"different")
    elif fault in ("receipt", "repin"):
        for sub in (("receipts",) if fault == "receipt" else ("receipts", "rechecks")):
            path = root / sub / "D42-128.json"
            path.write_text(json.dumps(dict(recovery._json(path), checkpoint_sha256="0" * 64)))
    elif fault in ("stop", "seed"):
        path = run / "config.json"
        cfg = recovery._json(path)
        cfg["args"]["stop_after_updates" if fault == "stop" else "seed"] = 43
        path.write_text(json.dumps(cfg))
    elif fault == "bytes":
        with file.open("ab") as stream:
            stream.write(b"trailing bytes ignored by torch.load")
    else:
        if fault in ("distill", "selector"):
            file = folder / f"{fault}.pt"
        state = torch.load(file, map_location="cpu", weights_only=True)
        if fault == "distill":
            state["step"] = 599
        elif fault == "selector":
            state["weight"].add_(1)
        elif fault == "horizon":
            state["schedule"]["updates"] = 128
        elif fault == "microbatch":
            state["step"] = 128
        elif fault == "scheduler":
            state["lr_scheduler"]["_schedulers"][1]["T_max"] = 68
        elif fault == "arm":
            state["pilot"]["arm"] = "B"
        elif fault == "project":
            state["resampler"]["question_projection.weight"].add_(1)
        elif fault == "marker":
            state["media_marker_delta"] = None
        torch.save(state, file)
    with pytest.raises(ValueError):
        reader.pilot_spec(*request)


def test_legacy_caption_identity_and_grounding_rejection(root, monkeypatch):
    request = _bundle(root, monkeypatch)
    path = root / "seed-42" / "seed-42-D" / "config.json"
    cfg = recovery._json(path)
    del cfg["args"]["dataset"], cfg["args"]["engineering"]
    path.write_text(json.dumps(cfg))
    assert reader.pilot_spec(*request)[3] == 8192
    for extra in ({"dataset": "llava-pretrain"}, {"engineering": False},
                  {"dataset": "refcoco", "engineering": False},
                  {"dataset": "llava-pretrain", "engineering": True}):
        path.write_text(json.dumps({**cfg, "args": {**cfg["args"], **extra}}))
        with pytest.raises(ValueError, match="caption pilot"):
            reader.pilot_spec(*request)


def test_confirmation_and_bad_arm_rejected_before_io():
    args = Namespace(development=Path("dev.json"))
    with pytest.raises(ValueError, match="development"):
        reader.pilot_spec(args, 42, "C", "unused")
    for seed, arm in ((42, "S"), (43, "X"), (42.0, "D"), (44, "A"), (43, "../D")):
        with pytest.raises(ValueError, match="seed and alignment"):
            reader.pilot_spec(args, seed, arm, "unused")


def test_repeat_restore_isolated_and_replacement_detected(root, monkeypatch):
    spec = reader.pilot_spec(*_bundle(root, monkeypatch))

    class BuildsQwen(_Tiny):
        def __init__(self, cfg):
            assert cfg.text_config is None
            super().__init__(cfg)
            cfg.text_config = {"model_type": "qwen3"}

    monkeypatch.setattr(evaluate, "TextAwareForConditionalGeneration", BuildsQwen)
    monkeypatch.setattr(evaluate, "FlamingoProcessor", lambda config: Namespace(tokenizer=object()))
    for _ in range(2):
        model, _processor = reader.restore_pilot(spec, torch.device("cpu"))
        assert model.config.text_config == {"model_type": "qwen3"}
        assert spec[0].text_config is None
    with spec[1].open("ab") as stream:
        stream.write(b"changed after validation")
    with pytest.raises(ValueError, match="changed after verification"):
        reader.restore_pilot(spec, torch.device("cpu"))
    spec[0].text_config = {"model_type": "qwen3"}
    with pytest.raises(ValueError, match="Consumed"):
        reader.restore_pilot(spec, torch.device("cpu"))
