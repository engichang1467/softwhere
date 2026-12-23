"""Offline boundary checks using synthetic records and a tiny sparse Qwen3 model."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM

from test_ablation_features import weights  # noqa: F401
from test_textaware_qwen3 import tiny_qwen
from textaware import data, pilot, train


def example(i, image=None):
    ids = torch.tensor([11, 5 + i, 9, 12] + [13] * (i % 2))
    labels = ids.clone()
    labels[:3] = -100
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels,
                question_mask=ids.eq(5 + i), pixel_values=image)


def test_fixed_collate():
    items = [example(i, torch.full((3, 4, 4), i)) for i in range(2)]
    batch = train._fixed_collate(items, pad_token_id=17, length=6)
    assert batch["input_ids"].tolist() == [[11, 5, 9, 12, 17, 17], [11, 6, 9, 12, 13, 17]]
    assert batch["labels"].tolist() == [[-100, -100, -100, 12, -100, -100],
                                        [-100, -100, -100, 12, 13, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]]
    assert batch["question_mask"].dtype == torch.bool
    assert batch["question_mask"].nonzero().tolist() == [[0, 1], [1, 1]]
    assert torch.equal(batch["pixel_values"], torch.stack([row["pixel_values"] for row in items]))
    with pytest.raises(ValueError, match="max-seq-len"):
        train._fixed_collate(items, pad_token_id=17, length=4)
    text = example(0)
    del text["question_mask"]
    plain = train._fixed_collate([text], pad_token_id=0, length=4)
    assert "question_mask" not in plain and plain["pixel_values"] is None
    assert torch.equal(plain["input_ids"][0], text["input_ids"])


def test_pilot_limits_are_independent():
    base = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--lookwhere-checkpoint", "teacher", "--arms", "D"]
    default = train.parse_args(base)
    assert not default.fixed_padding and default.check_answer_every is None
    assert default.distill_stop_after_updates is default.stop_after_updates is None
    args = train.parse_args([*base, "--stop-after-updates", "3", "--distill-stop-after-updates", "2"])
    assert (args.distill_steps, args.max_steps) == (600, 2000)
    for option in ("--stop-after-updates", "--distill-stop-after-updates", "--check-answer-every"):
        for value in ("0", "-1"):
            with pytest.raises(SystemExit):
                train.parse_args([*base, option, value])


def assert_identical(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_identical(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            assert_identical(x, y)
    elif torch.is_tensor(a):
        assert a.dtype == b.dtype and torch.equal(a, b)
    else:
        assert a == b


def _synthetic_args(weights, monkeypatch, tmp_path, bf16):
    if bf16:
        # Exercise mixed optimizer state and the production autocast boundary on CPU.
        import device_utils
        monkeypatch.setattr(train, "get_amp_dtype", lambda device: torch.bfloat16)

        def autocast(device):
            return torch.autocast("cpu", dtype=torch.bfloat16)

        monkeypatch.setattr(train, "amp_autocast", autocast)
        monkeypatch.setattr(device_utils, "amp_autocast", autocast)

    def check_logging(**kwargs):
        assert not kwargs["enabled"]
        assert str(tmp_path) not in json.dumps(kwargs["config"])
        return nullcontext(None)

    monkeypatch.setattr(train, "init_wandb_run", check_logging)
    monkeypatch.setattr(pilot, "init_wandb_run", check_logging)
    # Three microbatches per epoch. The second update crosses the epoch boundary.
    images = torch.randn(3, 3, 518, 518, generator=torch.Generator().manual_seed(17))
    monkeypatch.setattr(pilot, "Images", lambda _: images)
    monkeypatch.setattr(pilot, "digest", lambda _: "synthetic")
    tokenizer = SimpleNamespace(pad_token_id=0, add_special_tokens=lambda _: 0,
                                convert_tokens_to_ids=lambda _: 11)
    monkeypatch.setattr(data, "FlamingoProcessor", lambda _: SimpleNamespace(tokenizer=tokenizer))
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **kw: AutoModelForCausalLM.from_config(tiny_qwen()).to(kw["dtype"]))

    def records(processor, root, limit):
        assert limit == 9  # One-token overflow sentinel above the padded length.
        return [example(i, im) for i, im in enumerate(images)]

    monkeypatch.setattr(data, "AlignmentDataset", records)
    args = ["--dataset", "llava-pretrain", "--data-dir", "unused", "--lookwhere-checkpoint", str(weights[0]), "--device", "cpu",
            "--distill-steps", "4", "--max-steps", "4", "--warmup-ratio", "0.5",
            "--batch-size", "1", "--grad-acc-steps", "2", "--num-workers", "0", "--save-steps", "20",
            "--fixed-padding", "--max-seq-len", "8", "--wandb-mode", "disabled",
            "--cross-attn-every-n-layers", "2", "--xattn-head-dim", "8", "--xattn-heads", "2"]

    return args


@pytest.mark.parametrize("bf16", [False, True])
def test_split_pilot_matches_full(weights, monkeypatch, tmp_path, bf16):
    args = _synthetic_args(weights, monkeypatch, tmp_path, bf16)

    def run(name, *options):
        train.main([*args, "--arms", "D", "--check-answer-every", "3", "--output-dir", str(tmp_path / name), *options])

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    whole, split = (tmp_path / name / "seed-42" for name in ("whole", "split"))
    arm = split / "seed-42-D"
    train.main([*args, "--distill-only", "--output-dir", str(tmp_path / "split"), "--distill-stop-after-updates", "1"])
    run("split", "--distill-stop-after-updates", "1")
    distill = load(split / "distill.pt")
    assert distill["step"] == distill["scheduler"]["last_epoch"] == 1
    assert distill["scheduler"]["_milestones"] == [2]
    assert not (split / "selector.pt").exists() and not arm.exists()
    with (split / "distill.jsonl").open("a") as stream:
        stream.write('{"train/step":2}\n{"train')
    run("split", "--stop-after-updates", "1")
    assert (split / "selector.pt").exists()
    first = train.latest_checkpoint(arm)
    assert first.name == "checkpoint_2.pt" and load(first)["step"] == 2
    boundary = load(first)
    assert boundary["lr_scheduler"]["_milestones"] == [2]
    if bf16:
        assert boundary["media_marker_delta"].dtype == torch.float32
        assert all(t.dtype == torch.float32 for t in boundary["xattn_blocks"].values())
        assert boundary["resampler"]["question_projection.weight"].dtype == torch.float32
    assert all(int(state["step"]) == 1 for state in boundary["optimizer"]["state"].values())
    with pytest.raises(ValueError, match="protocol changed"):
        run("split", "--max-steps", "2")
    stamp = first.stat().st_mtime_ns
    with (arm / "metrics.jsonl").open("a") as stream:
        stream.write('{"train/step":2}\n')
    run("split", "--stop-after-updates", "1")
    assert first.stat().st_mtime_ns == stamp and train.latest_checkpoint(arm) == first
    assert len((arm / "metrics.jsonl").read_text().splitlines()) == 1
    run("split")
    run("whole")
    for relative in ("distill.pt", "selector.pt", "seed-42-D/checkpoint_8.pt"):
        assert_identical(load(split / relative), load(whole / relative))
    for root in (whole, split):
        kl = [json.loads(line) for line in (root / "distill.jsonl").read_text().splitlines()]
        assert [r["train/step"] for r in kl] == [1, 2, 3, 4]
        assert all(isinstance(r["train/spatial_kl"], float) for r in kl)
        logs = [json.loads(line) for line in (root / "seed-42-D/metrics.jsonl").read_text().splitlines()]
        assert [r["train/step"] for r in logs] == [1, 2, 3, 4]
        assert all(r["train/decoder_length"] == 8 for r in logs)
        assert [r["train/step"] for r in logs if "probe/answer_head_grad" in r] == [1, 3]
        assert all(logs[i]["probe/answer_question_grad"] > 0 for i in (0, 2))
        assert not list(root.rglob("*.tmp"))


@pytest.mark.parametrize("field", ["padding", "supervision", "question", "no_pad"])
def test_bad_static_masks(field):
    row = example(0)
    if field == "padding":
        row["attention_mask"][0] = 0
    elif field == "supervision":
        row["attention_mask"][-1] = 0
        row["input_ids"][-1] = 0
    elif field == "question":
        row["question_mask"][-1] = True
    with pytest.raises(ValueError):
        train._fixed_collate([row], pad_token_id=None if field == "no_pad" else 0, length=8)


@pytest.mark.parametrize(("seed", "order"), [(42, "ACBD"), (43, "DBCA")])
def test_arm_launch_order(weights, monkeypatch, tmp_path, seed, order):
    args = _synthetic_args(weights, monkeypatch, tmp_path, False)
    args += ["--distill-steps", "1", "--seed", str(seed), "--output-dir", str(tmp_path)]
    calls = []
    monkeypatch.setattr(pilot, "run_alignment", lambda args, ctx: calls.append(args))
    train.main([*args, "--distill-only"])
    assert calls == []
    monkeypatch.setattr(pilot, "distill", lambda *a: pytest.fail("Unexpected repeat of Stage 1"))
    train.main([*args, "--arms", "A", "B", "C", "D"])
    for arm in order:
        train.main([*args, "--arms", arm])
    assert "".join(c.arm for c in calls) == order * 2
    for c in calls:
        assert (c.selection_mode, c.connector_type) == pilot.ARMS[c.arm]
        assert c.resume == f"seed-{seed}-{c.arm}"
    assert len({c.selector_head for c in calls}) == 1
    path = tmp_path / f"seed-{seed}" / "selector.pt"
    torch.save({k: t.double() for k, t in torch.load(path, weights_only=True).items()}, path)
    with pytest.raises(ValueError, match="Selector does not match"):
        train.main([*args, "--arms", "A"])


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Needs CPU DDP")
def test_ddp_answer_checks_across_updates(weights, monkeypatch, tmp_path):
    """One in-process Gloo reducer exercises DDP hooks, mixed dtypes and unused parameters."""
    from device_utils import DistributedContext

    if torch.distributed.is_initialized():
        pytest.skip("An existing process group belongs to the caller")
    args = _synthetic_args(weights, monkeypatch, tmp_path, True)
    ctx = DistributedContext(True, 0, 0, 1, "gloo", torch.device("cpu"))
    monkeypatch.setattr(train, "init_distributed", lambda device: ctx)
    torch.distributed.init_process_group("gloo", store=torch.distributed.HashStore(), world_size=1, rank=0)
    try:
        train.main([*args, "--output-dir", str(tmp_path), "--distill-steps", "2",
                    "--arms", "A", "C", "B", "D", "--check-answer-every", "1", "--stop-after-updates", "2"])
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    for arm in "ACBD":
        root = tmp_path / "seed-42" / f"seed-42-{arm}"
        assert train.latest_checkpoint(root).name == "checkpoint_4.pt"
        logs = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
        assert [r["train/step"] for r in logs] == [1, 2]
        for row in logs:
            assert row["train/decoder_length"] == (79 if arm in "AC" else 8)
            assert row["probe/answer_head_grad"] > 0
            assert ("probe/answer_question_grad" in row) == (arm in "CD")
            assert ("probe/attention_gate" in row) == (arm in "BD")


def test_protocol_shape_and_horizons():
    args = train.parse_args([
        "--dataset", "llava-pretrain", "--data-dir", "unused", "--lookwhere-checkpoint", "lookwhere_dinov2.pt", "--arms", "A",
        "--seed", "43", "--batch-size", "4", "--grad-acc-steps", "64", "--fixed-padding",
        "--max-seq-len", "512", "--check-answer-every", "32", "--stop-after-updates", "128",
        "--distill-steps", "600", "--max-steps", "2000",
    ])
    cfg = train.build_model_config(args)
    assert (cfg.softwhere_topk_patches, cfg.softwhere_nms_min_dist, cfg.num_foveal_tokens) == (72, 2, 4)
    assert args.stop_after_updates * args.grad_acc_steps * args.batch_size == 32768
    for horizon, warmup in ((args.distill_steps, 18), (args.max_steps, 60)):
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=args.lr)
        scheduler = train.build_lr_scheduler(optimizer, horizon, args.warmup_ratio, args.lr)
        assert scheduler.state_dict()["_milestones"] == [warmup]
        assert scheduler.state_dict()["_schedulers"][1]["T_max"] == horizon - warmup
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-8)
    # Rebuilding the sampler after one update resumes the next global sample exactly.
    streams = [train.epoch_indices(1037, 0, rank, 4, args.seed) for rank in range(4)]
    expected = torch.randperm(1037, generator=torch.Generator().manual_seed(args.seed)).tolist()
    start = args.grad_acc_steps
    assert [stream[start] for stream in streams] == expected[256:260]


@pytest.mark.parametrize("fault", ["missing", "age", "lr", "moment"])
def test_reject_inconsistent_adamw_state(fault):
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=1e-4)
    scheduler = train.build_lr_scheduler(optimizer, 600, 0.03, 1e-4)
    parameter.sum().backward()
    optimizer.step()
    scheduler.step()
    state = optimizer.state_dict()
    train.check_pilot_update(state, scheduler.state_dict(), 1)
    if fault == "missing":
        state["state"].clear()
    elif fault == "age":
        state["state"][0]["step"] += 1
    elif fault == "moment":
        del state["state"][0]["exp_avg_sq"]
    else:
        state["param_groups"][0]["lr"] = 0
    with pytest.raises(ValueError, match="pilot"):
        train.check_pilot_update(state, scheduler.state_dict(), 1)


def _metric(step, **values):
    return (json.dumps({"train/step": step, "train/spatial_kl": 0.25, **values}) + "\n").encode()


@pytest.mark.parametrize("name", ["metrics.jsonl", "distill.jsonl"])
def test_trim_requires_committed_history(tmp_path, name):
    path = tmp_path / name
    train.trim_metrics(path, 0)
    with pytest.raises(ValueError, match="Missing"):
        train.trim_metrics(path, 1)
    assert not path.exists()
    path.write_bytes(_metric(1) + b'{"partial":"\xe2')
    train.trim_metrics(path, 0)
    assert path.read_bytes() == b""
    prefix = _metric(1).replace(b"\n", b"\r\n") + _metric(2)
    path.write_bytes(prefix + _metric(3) + b'{"partial":"\xe2')
    train.trim_metrics(path, 2)
    assert path.read_bytes() == prefix
    stamp = path.stat().st_mtime_ns
    train.trim_metrics(path, 2)
    assert path.stat().st_mtime_ns == stamp


@pytest.mark.parametrize("history", [
    b"", _metric(1), _metric(1) + _metric(2)[:-1], _metric(1) + b'{"train/step":',
    _metric(1) + b'\xff\n', _metric(1) + b'{}\n', _metric(1) + b'[]\n',
    _metric(True) + _metric(2), _metric(1) + _metric(2.0), _metric(1) + _metric("2"),
    _metric(1) + b'{"train/step":1,"train/step":2}\n',
    _metric(1) + _metric(2, loss=float("nan")), _metric(1) + _metric(2, loss=float("inf")),
    _metric(1) + _metric(3) + _metric(2), _metric(2) + _metric(1),
    _metric(1) + _metric(1) + _metric(2), _metric(1) + _metric(2) + _metric(2),
    _metric(1) + _metric(2) + _metric(3) + _metric(1),
    _metric(1) + _metric(2) + _metric(2)[:-1],
])
def test_bad_committed_history_is_never_rewritten(tmp_path, history):
    path = tmp_path / "metrics.jsonl"
    path.write_bytes(history)
    before = path.stat()
    with pytest.raises(ValueError):
        train.trim_metrics(path, 2)
    assert path.read_bytes() == history
    assert path.stat().st_ino == before.st_ino and path.stat().st_mtime_ns == before.st_mtime_ns
    assert not path.with_suffix(".jsonl.tmp").exists()


def test_probe_history_before_trimming(tmp_path):
    path = tmp_path / "metrics.jsonl"
    probes = {"probe/answer_head_grad": 0.1, "probe/attention_gate": 0.02,
              "probe/answer_question_grad": 0.01}
    for bad in (_metric(1) + _metric(2), _metric(1, **probes) + _metric(2, **probes)):
        history = bad + _metric(3)
        path.write_bytes(history)
        with pytest.raises(ValueError, match="probe history"):
            train.trim_metrics(path, 2, arm="D", check_answer_every=3)
        assert path.read_bytes() == history
    prefix = _metric(1, **probes) + _metric(2) + _metric(3, **probes)
    path.write_bytes(prefix + _metric(4))
    train.trim_metrics(path, 3, arm="D", check_answer_every=3)
    assert path.read_bytes() == prefix
    # Legacy non-periodic launches checked the first newly resumed update.
    train.trim_metrics(path, 3, arm="D")


@pytest.mark.parametrize("cadence", [None, 3])
def test_restart_binds_cadence_before_any_write(weights, monkeypatch, tmp_path, cadence):
    args = _synthetic_args(weights, monkeypatch, tmp_path, False)
    args += ["--arms", "D", "--output-dir", str(tmp_path), "--distill-steps", "1"]

    def run(stop, interval):
        options = [] if interval is None else ["--check-answer-every", str(interval)]
        train.main([*args, "--stop-after-updates", str(stop), *options])

    run(1, cadence)
    folder = tmp_path / "seed-42" / "seed-42-D"
    config = folder / "config.json"
    history = folder / "metrics.jsonl"
    checkpoint = folder / "checkpoint_2.pt"
    prefix = history.read_bytes()
    history.write_bytes(prefix + _metric(2) + b'{"torn')
    originals = {p: p.read_bytes() for p in (config, history, checkpoint)}
    for stop, wrong in ((1, 2), (2, None if cadence else 3)):
        with pytest.raises(ValueError, match="check-answer-every"):
            run(stop, wrong)
        assert all(p.read_bytes() == before for p, before in originals.items())
    assert train.latest_checkpoint(folder) == checkpoint
    saved = json.loads(originals[config])
    assert saved["args"]["check_answer_every"] == cadence
    state = torch.load(checkpoint, weights_only=True)
    assert "check_answer_every" not in state["schedule"]

    config.unlink()
    with pytest.raises(ValueError, match="check-answer-every"):
        run(2, cadence)
    assert not config.exists() and history.read_bytes() == originals[history]
    config.write_bytes(originals[config])
    history.write_bytes(b"")
    with pytest.raises(ValueError, match="committed"):
        run(2, cadence)
    assert config.read_bytes() == originals[config] and history.read_bytes() == b""

    history.write_bytes(originals[history])
    run(2, cadence)
    rows = [json.loads(line) for line in history.read_bytes().splitlines()]
    assert history.read_bytes().startswith(prefix)
    assert [r["train/step"] for r in rows] == [1, 2]
    assert ("probe/answer_head_grad" in rows[1]) == (cadence is None)
    assert train.latest_checkpoint(folder).name == "checkpoint_4.pt"


@pytest.mark.parametrize("config", [
    b"{", b"{}", b'{"args":{"arm":"D","seed":42,"fixed_padding":true}}',
    b'{"args":{"arm":"D","seed":42,"fixed_padding":true,"check_answer_every":true}}',
    b'{"args":{"arm":"D","seed":42,"fixed_padding":true,"check_answer_every":2,"check_answer_every":1}}',
])
def test_invalid_cadence_config_is_not_a_fresh_start(tmp_path, config):
    path = tmp_path / "config.json"
    path.write_bytes(config)
    args = SimpleNamespace(arm="D", seed=42, check_answer_every=1)
    with pytest.raises(ValueError, match="check-answer-every"):
        train._check_answer_cadence(tmp_path, args, resuming=True)
    assert path.read_bytes() == config
