"""Synthetic checkpoint and history evidence. No images, training or downloaded weights."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
pytest.importorskip("datasets")
from transformers import LlavaConfig
from transformers.models.llava.modeling_llava import LlavaMultiModalProjector

from textaware import mixed_regions as mixed, pilot_restore, region_protocol as protocol, train
from textaware.pilot import digest
from tools import audit_textaware_regions as checks


@lru_cache(maxsize=2)
def _registered_order(seed):
    # Exercise the real sampler method without constructing datasets or reading examples.
    dataset = mixed.MixedRegions.__new__(mixed.MixedRegions)
    dataset.captions = range(mixed.VALID)
    dataset._regions = range(2 * sum(n for n, _ in mixed._FIT))
    dataset.seed = seed
    h = hashlib.sha256()
    for dataset.rank in range(4):
        keys = dataset.indices(0)[:protocol.MICROSTEPS]
        h.update(bytes.fromhex(protocol.fingerprint(keys)))
    return h.hexdigest()


def _json(path, data):
    path.write_text(json.dumps(data, default=str))


def _record(arm, step, lr, elements):
    row = {"train/step": step, "train/text_length": 26.5, "train/decoder_length": 199.,
           "train/visual_length": 72, "train/grad_norm": 1.1, "train/lr": lr, "train/diversity_loss": .7,
           "train/loss": 2.75, "train/ce_loss": 2.5, "train/spatial_kl": .25,
           "train/caption_ce": 3., "train/region_ce": 1., "train/caption_kl": .3, "train/region_kl": .1,
           "train/caption_answer_tokens": 768., "train/region_answer_tokens": 192.,
           "train/trainable_parameters": elements, "perf/step_ms": 10000., "perf/imgs_per_sec": 25.6}
    if step == 1 or step % 32 == 0:
        row["probe/answer_head_grad"] = .03
        if arm == "C":
            row["probe/answer_question_grad"] = .002
    return row


@pytest.fixture
def bundle(monkeypatch):
    real_config = train.build_model_config

    def tiny_config(args):
        cfg = real_config(args)
        cfg.vision_hidden_size, cfg.llm_hidden_size = 3, 4
        return cfg

    monkeypatch.setattr(train, "build_model_config", tiny_config)
    monkeypatch.setattr(checks, "_order", lru_cache(maxsize=2)(checks._order))
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder).resolve()

        def build(trial="LX", seed=42, stop=32):
            argv = []
            for name in ("pilot", "panels", "root", "captions", "cache-dir", "output", "lookwhere-checkpoint"):
                path = root / ("lookwhere_dinov2.pt" if name == "lookwhere-checkpoint" else name)
                argv.extend(["--" + name, str(path)])
            argv += ["--trial", trial, "--seed", str(seed), "--stop", str(stop)]
            opts = checks.parser().parse_args(argv)
            opts.lookwhere_checkpoint.write_bytes(b"synthetic")
            opts.panels.mkdir()
            pins = []
            for name, (count, _) in zip(protocol.FIT, mixed._FIT, strict=True):
                path = opts.panels / f"{name}.jsonl"
                path.write_bytes(b"{}\n" * count)
                pins.append((count, digest(path)))
            monkeypatch.setattr(checks, "_FIT", tuple(pins))
            selector = opts.pilot / f"seed-{seed}" / "selector.pt"
            selector.parent.mkdir(parents=True)
            head = nn.Linear(3, 2)
            torch.save(head.state_dict(), selector)
            pin = digest(selector)
            monkeypatch.setattr(protocol, "pilot_spec",
                                lambda *args: (None, None, {"selector_sha256": pin}, None, None))
            args = protocol.configuration(opts)
            cfg = train.build_model_config(args)
            cfg.dtype = torch.bfloat16
            run = opts.output / args.resume
            run.mkdir(parents=True)
            m = nn.Module()
            m.config = cfg
            m.resampler = nn.Module()
            m.resampler.head = head
            m.resampler.project = LlavaMultiModalProjector(LlavaConfig(
                vision_config={"model_type": "clip_vision_model", "hidden_size": 3, "num_attention_heads": 1},
                text_config={"model_type": "qwen3", "hidden_size": 4}))
            if args.arm == "C":
                m.resampler.question_projection = nn.Linear(4, 3, bias=False)
            m.xattn_blocks, m.media_marker_delta = nn.ModuleList(), None
            m.pilot = dict(seed=seed, trial=trial, arm=args.arm, recipe="region-1in4-v1", selector_sha256=pin,
                           fit_sha256=protocol.fingerprint(tuple(pins)), order_sha256=_registered_order(seed),
                           init_sha256=protocol.initial_state(m))
            _json(run / "config.json", dict(pilot=m.pilot, args=vars(args), model_config=cfg.to_dict()))
            params = list(m.parameters())
            elements = sum(p.numel() for p in params)
            receipt = dict(selector_sha256=pin, manifest_sha256=checks.CAPTION_SHA256, elements=elements,
                           teacher_sha256=checks.report.FIXED["teacher"], tensors=len(params),
                           input_summary_checked=True)
            for sub in ("receipts", "rechecks"):
                (opts.pilot / sub).mkdir()
                checked = sub == "rechecks"
                obj = dict(receipt, manifest_bytes_checked=checked, manifest_digest_checked=checked)
                _json(opts.pilot / sub / f"{args.arm}{seed}-128.json", obj)
            monkeypatch.setitem(pilot_restore._RECHECKS, f"{args.arm}{seed}", checks._sha(obj))

            schedule = dict(updates=2000, max_seq_len=128, fixed_padding=True, dtype="torch.bfloat16",
                            seed=seed, world_size=4, batch_size=4, grad_acc_steps=64, lr=.0001, weight_decay=0.,
                            warmup_ratio=.03, max_grad_norm=1., diversity_loss_weight=0.)
            optimizer = torch.optim.AdamW(params, lr=.0001, weight_decay=0.)
            scheduler = train.build_lr_scheduler(optimizer, 2000, .03, .0001)
            with warnings.catch_warnings(), (run / "metrics.jsonl").open("w") as stream:
                warnings.simplefilter("ignore", UserWarning)
                for update in range(1, stop + 1):
                    scheduler.step()
                    stream.write(json.dumps(_record(args.arm, update, scheduler.get_last_lr()[0], elements)) + "\n")
                    if update in protocol.BOUNDARIES:
                        with torch.no_grad():
                            head.bias.add_(.01)
                        for p in params:
                            optimizer.state[p] = dict(step=torch.tensor(float(update)), exp_avg=torch.zeros_like(p),
                                                      exp_avg_sq=torch.ones_like(p))
                        train.save_trainable(run / f"checkpoint_{update * 64}.pt", m, optimizer, scheduler,
                                             update * 64, grad_acc_steps=64, schedule=schedule,
                                             scaler=torch.amp.GradScaler("cpu", enabled=False))
            return opts, run, argv

        yield build


@pytest.mark.parametrize("trial,seed", [("LA", 42), ("LC", 43), ("LX", 42)])
def test_all_stops_after_resume_and_private_cli(bundle, trial, seed):
    opts, run, argv = bundle(trial, seed, 128)
    lines = (run / "metrics.jsonl").read_bytes().splitlines(keepends=True)
    for stop in protocol.BOUNDARIES:
        opts.stop = stop
        result = checks.audit(opts)
        assert result["pilot"]["trial"] == trial and result["updates"] == stop
        assert result["microbatches"] == stop * 64 and result["horizon"] == 2000
        assert result["checkpoint_sha256"] == digest(run / f"checkpoint_{stop * 64}.pt")
        assert result["metrics_sha256"] == hashlib.sha256(b"".join(lines[:stop])).hexdigest()
        assert result["probes"] == 1 + stop // 32
        assert result["tokens_sha256"] == protocol.fingerprint([[768, 192, 6784]] * stop)
        assert result["caption_answer_tokens"] == 768 * stop and result["region_answer_tokens"] == 192 * stop
        assert str(opts.output.parent) not in json.dumps(result, allow_nan=False)
    path = opts.output / "receipts" / "private.json"
    cli = [*argv, "--receipt", str(path)]
    assert checks.main(cli) == 0 and json.loads(path.read_bytes()) == result
    assert path.stat().st_mode & 0o077 == 0
    path.write_bytes(b"do not replace")
    assert checks.main(cli) == 1 and path.read_bytes() == b"do not replace"


def test_legacy_region_config_preserves_receipt_and_rejects_other_datasets(bundle):
    opts, run, _ = bundle()
    path = run / "config.json"
    config = json.loads(path.read_bytes())
    del config["args"]["dataset"], config["args"]["engineering"]
    _json(path, config)
    assert checks.audit(opts)["settings_sha256"] == checks._sha(config)
    for extra in ({"dataset": "llava-pretrain"}, {"engineering": False},
                  {"dataset": "refcoco", "engineering": False},
                  {"dataset": "llava-pretrain", "engineering": True}):
        _json(path, {**config, "args": {**config["args"], **extra}})
        with pytest.raises(ValueError, match="region_config"):
            checks.audit(opts)


def test_initial_stop_survives_later_config_and_append(bundle):
    opts, run, _ = bundle()
    opts.stop = 1
    later = checks.audit(opts)
    config = json.loads((run / "config.json").read_bytes())
    config["args"]["stop_after_updates"] = 1
    _json(run / "config.json", config)
    history = run / "metrics.jsonl"
    history.write_bytes(history.read_bytes().splitlines(keepends=True)[0])
    assert checks.audit(opts) == later


@pytest.mark.parametrize("field,value,index", [
    ("train/step", 1, 1), ("train/step", True, 0), ("train/grad_norm", float("inf"), 0),
    ("train/grad_norm", 0, 4), ("train/region_answer_tokens", 63, 0),
    ("train/caption_answer_tokens", 192.25, 2), ("train/text_length", 4., 3),
    ("train/region_ce", 1.1, 3), ("train/caption_kl", .5, 0), ("train/region_ce", float("nan"), 9),
    ("train/trainable_parameters", 1, 0), ("train/decoder_length", 128, 2), ("train/lr", .01, 1),
    ("probe/answer_question_grad", None, 0), ("probe/answer_head_grad", 0, -1),
    ("probe/answer_question_grad", .3, 14), ("probe/attention_gate", .5, 0),
    ("train/raw", "sensitive", 10), ("train/unknown", 1, 10),
])
def test_history_corruption(bundle, field, value, index):
    opts, run, _ = bundle()
    path = run / "metrics.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if value is None:
        del rows[index][field]
    else:
        rows[index][field] = value
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        checks.audit(opts)


@pytest.mark.parametrize("fault", [
    "mix", "init", "trial", "arm", "source", "selector", "tokens", "identity", "short", "extra",
    "torn", "duplicate", "step", "nan", "age", "moment", "layout", "missing", "scheduler", "schema",
    "precision", "first", "peer", "scaler",
])
def test_evidence_corruption(bundle, fault):
    opts, run, _ = bundle()
    cfg_path = run / "config.json"
    cfg = json.loads(cfg_path.read_bytes())
    path = run / "checkpoint_2048.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    metrics = run / "metrics.jsonl"
    raw = metrics.read_bytes()
    if fault == "mix":
        cfg["pilot"]["order_sha256"] = state["pilot"]["order_sha256"] = "0" * 64
    elif fault == "init":
        cfg["pilot"]["init_sha256"] = state["pilot"]["init_sha256"] = "bad"
    elif fault == "trial":
        cfg["pilot"]["trial"] = state["pilot"]["trial"] = "LC"
    elif fault == "arm":
        cfg["args"]["arm"] = "A"
    elif fault == "source":
        (opts.panels / "fit-color.jsonl").write_bytes(b"changed")
    elif fault == "selector":
        (opts.pilot / "seed-42" / "selector.pt").write_bytes(path.read_bytes())
    elif fault == "tokens":
        cfg["model_config"]["softwhere_topk_patches"] = 73
    elif fault == "identity":
        state["pilot"]["seed"] = 43
    elif fault == "short":
        metrics.write_bytes(b"".join(raw.splitlines(keepends=True)[:-1]))
    elif fault == "extra":
        metrics.write_bytes(raw + raw.splitlines(keepends=True)[-1])
    elif fault == "torn":
        metrics.write_bytes(raw[:-1])
    elif fault == "duplicate":
        metrics.write_bytes(raw.replace(b'{"train/step": 1,', b'{"train/step": 1,"train/step": 1,', 1))
    elif fault == "step":
        state["step"] -= 1
    elif fault == "nan":
        state["resampler"]["head.weight"][0, 0] = float("nan")
    elif fault == "age":
        state["optimizer"]["state"][0]["step"] += 1
    elif fault == "moment":
        state["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif fault == "layout":
        state["resampler"]["project.linear_1.weight"] = state["resampler"]["project.linear_1.weight"].t()
    elif fault == "missing":
        del state["resampler"]["question_projection.weight"]
    elif fault == "scheduler":
        state["lr_scheduler"]["_schedulers"][1]["T_max"] = 128
    elif fault == "schema":
        state["unknown"] = 4
    elif fault == "precision":
        state["schedule"]["dtype"] = "torch.float32"
    elif fault == "first":
        cfg["pilot"]["init_sha256"] = state["pilot"]["init_sha256"] = "a"*64
    elif fault == "peer":
        peer = run.parent / "LC42"
        peer.mkdir()
        _json(peer / "config.json", {"pilot": dict(cfg["pilot"], trial="LC", init_sha256="a"*64)})
    elif fault == "scaler":
        state["scaler"] = {"scale": 2}
    _json(cfg_path, cfg)
    torch.save(state, path)
    with pytest.raises(ValueError):
        checks.audit(opts)


def test_measured_split_counters_and_per_update_digest(bundle):
    opts, run, _ = bundle()
    path = run / "metrics.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    row = json.loads(lines[0])
    ranks = []
    for rank in range(4):
        counters = protocol.RegionPlan.counters("cpu")
        for i in range(64):
            local = i % 4 == 3
            key = (rank // 2, rank % 2) if local else i
            batch = {"labels": torch.tensor([[-100, -100] + [7] * (3 if local else 4)])}
            protocol.RegionPlan.count(counters, batch, key, torch.tensor(1. if local else 3.) / 64,
                                      torch.tensor(.1 if local else .3) / 64)
        ranks.append(counters)
    for key in ranks[0]:
        row["train/" + key] = float(sum(acc[key] for acc in ranks) / 4)
    lines[0] = (json.dumps(row) + "\n").encode()
    path.write_bytes(b"".join(lines))
    first = checks.audit(opts)
    for index, offset in enumerate((1, -1)):
        row = json.loads(lines[index])
        row["train/region_answer_tokens"] += offset
        lines[index] = (json.dumps(row) + "\n").encode()
    path.write_bytes(b"".join(lines))
    other = checks.audit(opts)
    assert first["region_answer_tokens"] == other["region_answer_tokens"]
    assert first["tokens_sha256"] != other["tokens_sha256"]


def test_cli_rejects_nonanonymous_history_without_writing(bundle, capsys):
    _, run, argv = bundle("LA", stop=1)
    metrics = run / "metrics.jsonl"
    row = json.loads(metrics.read_bytes())
    metrics.write_text(json.dumps(dict(row, extra="private-sentinel")) + "\n")
    target = run.parent / "receipt.json"
    assert checks.main([*argv, "--receipt", str(target)]) == 1
    assert not target.exists()
    assert "private-sentinel" not in capsys.readouterr().out
