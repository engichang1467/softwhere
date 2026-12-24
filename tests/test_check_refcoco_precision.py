"""Synthetic CPU checkpoint arithmetic. No data rows, model calls or updates."""
import json
from types import SimpleNamespace
import warnings

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")

from textaware import train
from textaware.config import QWEN3_REVISION
from textaware.flamingo import GatedCrossAttentionBlock
from textaware.refcoco import FORMAT
from tools import check_refcoco_precision as audit
from tools import textaware_recovery_audit as rec
from modeling import TokenLearnerSelectorHead


def _write(path, obj):
    path.write_text(json.dumps(obj, default=str))


def _opt(params, total, step):
    params = list(params)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.)
    scheduler = train.build_lr_scheduler(opt, total, .5, 1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(step):
            scheduler.step()
    for param in params:
        opt.state[param] = dict(step=torch.tensor(float(step)), exp_avg=torch.full_like(param, .1 * step),
                                exp_avg_sq=torch.full_like(param, .01 * step))
    return opt, scheduler


def _get(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.fixture
def build(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, "_VISION", 3)
    monkeypatch.setattr(audit, "_HIDDEN", 4)
    monkeypatch.setattr(audit, "_LAYERS", 5)
    manifest = tmp_path / "audit.json"
    _write(manifest, dict(format=FORMAT, splits=dict(fit=dict(images=13, pairs=5))))

    def fixture(arm="D", seed=42, root="run", version=1, promoted=False):
        torch.manual_seed(seed)
        base = tmp_path / root
        folder = base / f"seed-{seed}"
        run = folder / f"seed-{seed}-{arm}"
        run.mkdir(parents=True)
        study = "a"*32
        p = dict(dataset="refcoco", engineering=False, seed=seed, manifest=rec._file(manifest),
                 teacher="f"*64, llm_revision=QWEN3_REVISION, examples=13, device_type="cpu", world_size=4,
                 batch_size=4, grad_acc_steps=2, effective_batch=8, lr=1e-4, weight_decay=0., warmup_ratio=.5,
                 max_grad_norm=1., max_seq_len=128, max_steps=4, distill_steps=2, sites=72, maps=4, distance=2,
                 variant="v10", aggregation="max", cross_attn_every_n_layers=4, xattn_heads=8, xattn_head_dim=64)
        _write(folder / "protocol.json", dict(p, study_id=study))
        head = TokenLearnerSelectorHead(3, sr_mode="conv", sr_ratio=4)
        torch.save(head.state_dict(), folder / "selector.pt")
        selector = rec._file(folder / "selector.pt")
        opt, clock = _opt(head.parameters(), 2, 2)
        torch.save(dict(step=2, protocol=p, head=head.state_dict(), optimizer=opt.state_dict(),
                        scheduler=clock.state_dict()), folder / "distill.pt")
        args = train.parse_args(["--dataset", "refcoco", "--arms", arm, "--data-dir", "PRIVATE_SENTINEL",
                                 "--lookwhere-checkpoint", "lookwhere_dinov2.pt", "--batch-size", "4",
                                 "--grad-acc-steps", "2", "--distill-steps", "2", "--max-steps", "4",
                                 "--warmup-ratio", ".5", "--seed", str(seed), "--check-answer-every", "2",
                                 "--stop-after-updates", "4"])
        args.arm, args.wandb_id, args.head_digest = arm, f"{study}-{arm}", selector
        args.selection_mode, args.connector_type = audit._ARMS[arm]
        if version:
            args.trainable_precision = "fp32"
        cfg = train.build_model_config(args)
        cfg.dtype, cfg.vision_hidden_size, cfg.llm_hidden_size = torch.bfloat16, 3, 4
        _write(run / "config.json", dict(args=vars(args), model_config=cfg.to_dict()))
        sched = {k: p[k] for k in ("seed", "max_seq_len", "batch_size", "world_size", "grad_acc_steps", "lr",
                                      "warmup_ratio", "weight_decay", "max_grad_norm", "dataset", "engineering",
                                      "sites", "maps", "distance", "aggregation", "variant")}
        sched.update(updates=4, dtype="torch.bfloat16", fixed_padding=True, diversity_loss_weight=0.,
                     arm=arm, audit=p["manifest"], teacher=p["teacher"], selection=args.selection_mode, head=selector)
        net = SimpleNamespace(config=cfg, resampler=nn.Module(), xattn_blocks=nn.ModuleList(), media_marker_delta=None,
                              pilot=dict(arm=arm, seed=seed, selector_sha256=selector))
        net.resampler.head = head
        gated = arm in "BD"
        if gated:
            net.resampler.project = nn.Linear(3, 4)
            net.xattn_blocks.extend(GatedCrossAttentionBlock(4, 4) for _ in range(2))
            net.media_marker_delta = nn.Parameter(torch.full((4,), 1.0001))
        else:
            net.resampler.project = nn.Module()
            net.resampler.project.linear_1 = nn.Linear(3, 4)
            net.resampler.project.linear_2 = nn.Linear(4, 4)
        if arm in "CDX":
            net.resampler.question_projection = nn.Linear(4, 3, bias=False)
        for step in (1, 2):
            legacy = not version or promoted and step == 1
            if legacy:
                cfg.trainable_precision = None
            elif promoted:
                cfg.trainable_precision = "fp32"
                net._master_origin = "promoted"
            if gated:
                dtype = torch.bfloat16 if legacy else torch.float32
                net.xattn_blocks.to(dtype=dtype)
                net.media_marker_delta = nn.Parameter(net.media_marker_delta.detach().to(dtype))
            params = list(net.resampler.parameters()) + list(net.xattn_blocks.parameters())
            if gated:
                params.append(net.media_marker_delta)
            opt, clock = _opt(params, 4, step)
            row = {"train/step": step, "train/ce_loss": 1., "train/spatial_kl": .25,
                   "train/loss": 1.25, "train/visual_length": 72, "train/decoder_length": 128 if gated else 199,
                   "train/trainable_parameters": sum(t.numel() for t in params),
                   "train/grad_norm": step*.6, "train/lr": clock.get_last_lr()[0],
                   "probe/answer_head_grad": .1, "train/parameter_delta_l2": .01}
            if arm in "CDX":
                row["probe/answer_question_grad"] = .1
            with torch.no_grad():
                next(net.resampler.project.parameters()).fill_(step * .001)
                for i, block in enumerate(net.xattn_blocks):
                    block.attn_gate.fill_(.0625 + step*.00005)
                    block.ff_gate.fill_(-.001 * step)
                    row[f"train/gates/attn_layer_{4*i}"] = abs(block.attn_gate.tanh().item())
                    row[f"train/gates/ff_layer_{4*i}"] = abs(block.ff_gate.tanh().item())
                    row["probe/attention_gate"] = abs(block.attn_gate.item())
            with (run / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            train.save_trainable(run / f"checkpoint_{2*step}.pt", net, opt, clock, 2*step, grad_acc_steps=2,
                                 schedule=sched, scaler=torch.amp.GradScaler("cpu", enabled=False))
        return base, run / "checkpoint_4.pt", manifest
    return fixture


@pytest.mark.parametrize("arm", list("ACXBD"))
def test_full_run_and_both_directions(build, arm):
    root, path, manifest = build(arm=arm, seed=43)
    result = audit.audit(root, 43, arm, 2, require_v1=True, previous_update=1, manifest=manifest,
                         checkpoint_sha256=rec._file(path), teacher_sha256="f"*64)
    assert result["scope"] == "run" and result["origin"] == "fresh"
    assert result["sampler"]["alignment_rows"] == 10
    assert result["sampler"]["next_update"]["epoch"] == 2
    assert result["clipped_updates"] == 1 and result["probes"] == 2
    assert result["microbatches"] == 4 and result["horizon"] == 4
    assert result["optimizer_step_counts"] == {2: result["optimizer_states"]}
    assert all(result["previous"][k]["l2"] > 0 for k in ("weights", "exp_avg", "exp_avg_sq"))
    assert "PRIVATE_SENTINEL" not in json.dumps(result, allow_nan=False)
    assert all(k not in json.dumps(result) for k in ("attn_gate", "project.linear", str(root)))
    if arm in "BD":
        assert result["casts"]["legacy_bf16"]["changed"] > 0
        assert result["gates"]["attn"]["legacy_raw"]["max_abs"] == pytest.approx(.0001, abs=1e-8)
        assert result["previous"]["attn"]["max_abs"] == pytest.approx(.00005, abs=1e-8)
        assert result["previous"]["ff"]["max_abs"] == pytest.approx(.001)
        assert result["previous"]["ff_tanh"]["changed"] == 2
    else:
        assert result["gates"] == {} and result["casts"]["legacy_bf16"]["changed"] == 0


def test_standalone_reads_only_checkpoints(build, monkeypatch):
    root, path, _ = build(arm="C")
    monkeypatch.setattr(audit, "_context", lambda *_: pytest.fail("read extra files"))
    monkeypatch.setattr(audit, "_history", lambda *_: pytest.fail("read metrics"))
    out = audit.audit_checkpoint(path, 42, "C", 2, require_v1=True, previous_update=1)
    assert out["scope"] == "checkpoint_only" and "metrics_sha256" not in out
    assert out["previous"]["weights"]["changed"] > 0
    with pytest.raises(ValueError, match="filename"):
        audit.audit_checkpoint(path, 42, "C", 1)


def test_historical_and_migration(build):
    root, path, _ = build(version=0)
    report = audit.audit(root, 42, "D", 2, previous_update=1)
    assert report["casts"]["legacy_bf16"]["changed"] == 0
    assert report["casts"]["fp32_promoted"] > 0 and report["version"] == 0
    with pytest.raises(ValueError, match="expected_v1"):
        audit.audit_checkpoint(path, 42, "D", 2, require_v1=True)
    promoted, _, _ = build(root="converted", promoted=True)
    out = audit.audit(promoted, 42, "D", 2, previous_update=1, require_v1=True)
    assert out["origin"] == "promoted" and out["previous"]["retyped_elements"] > 0


def test_distinguish_restart_and_optimizer_only_drift(build):
    root, _, _ = build()
    ref, path, _ = build(root="reference")
    same = audit.audit(root, 42, "D", 2, reference_root=ref, require_identical=True)
    assert same["reference"]["exact_state"] is True
    with pytest.raises(ValueError, match="identity"):
        audit.audit(root, 42, "D", 2, reference_root=root)
    state = _get(path)
    state["optimizer"]["state"][0]["exp_avg"].flatten()[0] += .25
    torch.save(state, path)
    different = audit.audit(root, 42, "D", 2, reference_root=ref)["reference"]
    assert not different["exact_state"] and different["weights"]["changed"] == 0
    assert different["exp_avg"]["changed"] == 1 and different["exp_avg"]["max_abs"] == pytest.approx(.25)
    with pytest.raises(ValueError, match="reference_drift"):
        audit.audit(root, 42, "D", 2, reference_root=ref, require_identical=True)


@pytest.mark.parametrize("fault", ["clock", "step", "order", "v1", "low", "origin", "weight", "moment",
                                  "shape", "negative", "schedule", "pilot", "marker", "lr", "extra", "head", "step_dtype"])
def test_invalid_boundary(build, fault):
    root, path, _ = build()
    state = _get(path)
    if fault == "clock":
        state["optimizer"]["state"][0]["step"].add_(1)
    elif fault == "step":
        state["step"] += 1
    elif fault == "step_dtype":
        state["optimizer"]["state"][0]["step"] = torch.tensor(2., dtype=torch.bfloat16)
    elif fault == "order":
        state["optimizer"]["param_groups"][0]["params"].reverse()
    elif fault == "v1":
        state["trainable_precision"]["version"] = True
    elif fault == "low":
        state["media_marker_delta"] = state["media_marker_delta"].bfloat16()
    elif fault == "origin":
        state["trainable_precision"]["origin"] = "PRIVATE_SENTINEL"
    elif fault == "weight":
        state["xattn_blocks"]["0.attn_gate"].fill_(float("nan"))
    elif fault == "moment":
        state["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
    elif fault == "shape":
        state["resampler"]["question_projection.weight"] = torch.ones(1, 2)
    elif fault == "negative":
        state["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1.)
    elif fault == "schedule":
        state["schedule"]["teacher"] = "b"*64
    elif fault == "pilot":
        state["pilot"]["seed"] = 43
    elif fault == "marker":
        state["media_marker_delta"] = None
    elif fault == "lr":
        state["lr_scheduler"]["last_epoch"] += 1
    elif fault == "extra":
        state["PRIVATE_SENTINEL"] = "bad"
    elif fault == "head":
        state["trainable_precision"]["names"].reverse()
    torch.save(state, path)
    with pytest.raises(ValueError):
        audit.audit(root, 42, "D", 2, require_v1=True)


@pytest.mark.parametrize("fault", ["missing", "unopened", "nan", "duplicate", "gate", "probe", "manifest", "pin"])
def test_bad_history_or_pin(build, fault):
    root, path, manifest = build()
    log = path.parent / "metrics.jsonl"
    lines = log.read_text().splitlines()
    row = json.loads(lines[1])
    if fault == "missing":
        del row["probe/answer_question_grad"]
    elif fault == "unopened":
        row["probe/attention_gate"] = 0
    elif fault == "nan":
        row["train/loss"] = float("nan")
    elif fault == "duplicate":
        row["train/step"] = 1
    elif fault == "gate":
        row["train/gates/attn_layer_4"] = .5
    elif fault == "probe":
        row["probe/attention_gate"] = 1.
    elif fault == "manifest":
        _write(manifest, {})
    log.write_text(lines[0] + "\n" + json.dumps(row) + "\n")
    pin = "0"*64 if fault == "pin" else None
    with pytest.raises(ValueError):
        audit.audit(root, 42, "D", 2, manifest=manifest, checkpoint_sha256=pin)


def test_public_cli(build, capsys):
    root, path, _ = build()
    flags = ["--seed", "42", "--arm", "D", "--update", "2", "--require-v1"]
    assert audit.main(["--root", str(root), *flags]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "run"
    assert audit.main(["--checkpoint", str(path), *flags]) == 0
    assert json.loads(capsys.readouterr().out)["scope"] == "checkpoint_only"
    assert audit.main(["--checkpoint", str(path.parent / "PRIVATE_SENTINEL"), *flags]) == 1
    assert json.loads(capsys.readouterr().out) == {"error": "invalid_checkpoint"}
