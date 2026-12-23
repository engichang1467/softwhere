"""Tiny CPU state only. No model downloads, training examples or run credentials."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")

from textaware import train
from textaware.config import QWEN3_REVISION
from tools import textaware_recovery_audit as recovery


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj))


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


@pytest.fixture
def root():
    with TemporaryDirectory(dir=Path(__file__).parent) as name:
        path = Path(name)
        (path / "manifest.json").write_text("[]")
        yield path


def advance(optimizer, scheduler):
    for param in optimizer.param_groups[0]["params"]:
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()


def fixture(root, arm="D", *, seed=42, distill=4, ratio=0.5):
    folder = root / f"seed-{seed}"
    folder.mkdir()
    study = "f" * 32
    p = dict(manifest=sha((root / "manifest.json").read_bytes()), teacher="1" * 64, seed=seed,
             examples=26, batch_size=8, world_size=4, grad_acc_steps=2, effective_batch=16,
             device_type="cpu", llm_revision=QWEN3_REVISION, max_steps=6, distill_steps=4,
             lr=1e-4, weight_decay=0., warmup_ratio=ratio, max_grad_norm=1., max_seq_len=512,
             cross_attn_every_n_layers=4, xattn_heads=8, xattn_head_dim=64, sites=72, maps=4,
             distance=2, variant="v10", aggregation="max")
    write(folder / "protocol.json", dict(**p, study_id=study))
    head = nn.Linear(3, 4)
    optimizer = torch.optim.AdamW(head.parameters(), lr=p["lr"], weight_decay=0.)
    scheduler = train.build_lr_scheduler(optimizer, 4, ratio, p["lr"])
    for step in range(1, distill + 1):
        advance(optimizer, scheduler)
        torch.save(dict(step=step, head=head.state_dict(), protocol=p, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict()), folder / "distill.pt")
        if step == 1:
            (root / "previous.pt").write_bytes((folder / "distill.pt").read_bytes())
    if distill < 4:
        return folder
    torch.save(head.state_dict(), folder / "selector.pt")
    if arm == "S":
        return folder
    digest = sha((folder / "selector.pt").read_bytes())
    run = folder / f"seed-{seed}-{arm}"
    run.mkdir()
    args = train.parse_args(["--dataset", "llava-pretrain", "--data-dir", "private-placeholder", "--lookwhere-checkpoint",
                             "lookwhere_dinov2.pt", "--arms", arm, "--fixed-padding", "--max-seq-len", "512",
                             "--seed", str(seed), "--grad-acc-steps", "2", "--distill-steps", "4",
                             "--max-steps", "6", "--warmup-ratio", str(ratio), "--stop-after-updates", "3"])
    args.arm, args.head_digest, args.wandb_id = arm, digest, f"{study}-{arm}"
    args.selection_mode = "question_aware" if arm in "CD" else "image_only"
    args.connector_type = "gated" if arm in "BD" else "mlp"
    cfg = train.build_model_config(args)
    cfg.dtype = torch.bfloat16
    write(run / "config.json", dict(args=vars(args), model_config=cfg.to_dict()))
    net = SimpleNamespace(config=cfg, resampler=nn.Module(), xattn_blocks=nn.ModuleList(), media_marker_delta=None,
                          pilot=dict(arm=arm, selector_sha256=digest, seed=seed))
    net.resampler.head = head
    net.resampler.project = nn.Linear(4, 2)
    if arm in "CD":
        net.resampler.question_projection = nn.Linear(3, 3, bias=False)
    if arm in "BD":
        net.xattn_blocks.append(nn.Linear(2, 2).bfloat16())
        net.media_marker_delta = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    params = list(net.resampler.parameters()) + list(net.xattn_blocks.parameters())
    if net.media_marker_delta is not None:
        params.append(net.media_marker_delta)
    opt = torch.optim.AdamW(params, lr=p["lr"], weight_decay=0.)
    sched = train.build_lr_scheduler(opt, 6, ratio, p["lr"])
    schedule = dict(updates=6, dtype="torch.bfloat16", fixed_padding=True, diversity_loss_weight=0.,
                    **{k: p[k] for k in ("seed", "max_seq_len", "world_size", "batch_size", "grad_acc_steps",
                                         "lr", "weight_decay", "warmup_ratio", "max_grad_norm")})
    for update in range(1, 4):
        advance(opt, sched)
        train.save_trainable(run / f"checkpoint_{2*update}.pt", net, opt, sched, 2*update, grad_acc_steps=2,
                             scaler=torch.amp.GradScaler("cpu", enabled=False), schedule=schedule)
    return run


@pytest.mark.parametrize("arm, seed", [("A", 42), ("B", 43), ("C", 43), ("D", 42)])
def test_arm_checkpoints_and_cross_epoch_routing(root, arm, seed):
    run = fixture(root, arm, seed=seed)
    receipt = recovery.audit(root, seed, arm, 1, manifest=root / "manifest.json")
    assert receipt["microbatches"] == 2 and receipt["update"] == 1
    assert receipt["manifest_bytes_checked"] and not receipt["manifest_digest_checked"]
    expected = []
    for epoch, start in [(0, 16), (1, 0)]:
        perm = torch.randperm(26, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        expected += perm[start:start+8]
    fingerprint = lambda v: sha(json.dumps(v, separators=(",", ":")).encode())
    cursor = receipt["next_update"]
    assert cursor["rank_sha256"] == [fingerprint(expected[r::4]) for r in range(4)]
    assert cursor["global_sha256"] == fingerprint(expected)
    assert cursor["first_microbatch_sha256"] == fingerprint(expected[:8])
    assert cursor["microbatch_in_epoch"] == 2
    current = recovery.audit(root, seed, arm, 3, run / "checkpoint_2.pt")
    prev = current["previous"]
    assert prev["update"] == 1 and prev["tensors_sha256"] == receipt["tensors_sha256"]
    assert prev["changed_tensors"] > 0 and prev["delta_l2"] > 0
    assert prev["changed_elements"] == sum(prev["changed_by_part"].values())
    assert ("question_projection" in prev["changed_by_part"]) == (arm in "CD")
    assert ("xattn_blocks" in prev["changed_by_part"]) == (arm in "BD")
    assert current["optimizer_states"] == current["tensors"]
    assert current["head_vs_shared"]["changed_elements"] > 0
    assert current["next_lr"] == 1e-4
    assert "private-placeholder" not in json.dumps(current, allow_nan=False)


@pytest.mark.parametrize("update", [2, 4])
def test_distill_both_sides_of_publication(root, update):
    folder = fixture(root, "S", distill=update, ratio=0)
    result = recovery.audit(root, 42, "S", update, root / "previous.pt")
    assert result["microbatches"] == 2 * update
    assert (result["next_update"] is None) == (update == 4)
    assert (result["selector_sha256"] is None) == (update < 4)
    assert result["previous"]["changed_by_part"]["head"] > 0
    if update < 4:
        torch.save(load(folder / "distill.pt")["head"], folder / "selector.pt")
        with pytest.raises(ValueError, match="premature"):
            recovery.audit(root, 42, "S", update)


@pytest.mark.parametrize("fault", ["step", "seed", "selector", "adam_age", "nan", "negative", "shape",
                                   "scheduler", "matched_fake_lr", "wrong_arm", "scaler", "gate", "padding",
                                   "projection", "partial", "qwen", "dtype", "config"])
def test_tampering(root, fault):
    run = fixture(root)
    path = run / "checkpoint_6.pt"
    state = load(path)
    opt = state["optimizer"]
    moment = opt["state"][0]
    if fault == "step":
        state["step"] = 4
    if fault == "seed":
        state["pilot"]["seed"] = 43
    if fault == "selector":
        shared = run.parent / "selector.pt"
        torch.save({k: t.double() for k, t in load(shared).items()}, shared)
    if fault == "adam_age":
        moment["step"] += 1
    if fault == "nan":
        state["resampler"]["head.bias"][0] = float("nan")
    if fault == "negative":
        moment["exp_avg_sq"].fill_(-0.1)
    if fault == "shape":
        moment["exp_avg"] = moment["exp_avg"].flatten()
    if fault == "scheduler":
        state["lr_scheduler"]["_schedulers"][1]["T_max"] = 9
    if fault == "matched_fake_lr":
        state["lr_scheduler"]["_last_lr"] = [0.]
        opt["param_groups"][0]["lr"] = 0.
    if fault == "wrong_arm":
        state["pilot"]["arm"] = "B"
    if fault == "scaler":
        state["scaler"] = {"scale": float("inf")}
    if fault == "gate":
        state["media_marker_delta"][0] = float("inf")
    if fault == "padding":
        state["schedule"]["fixed_padding"] = False
    if fault == "projection":
        del state["resampler"]["question_projection.weight"]
    if fault == "partial":
        state["step"] -= 1
    if fault == "qwen":
        state["llm_revision"] = "0" * 40
    if fault == "dtype":
        moment["exp_avg"] = moment["exp_avg"].bfloat16()
    if fault == "config":
        config = json.loads((run / "config.json").read_bytes())
        config["args"]["selection_mode"] = "image_only"
        write(run / "config.json", config)
    torch.save(state, path)
    with pytest.raises(ValueError):
        recovery.audit(root, 42, "D", 3)


def test_manifest_and_protocol(root):
    folder = fixture(root, "S")
    with pytest.raises(ValueError, match="manifest_digest"):
        recovery.audit(root, 42, "S", 4, manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="manifest_bytes"):
        recovery.audit(root, 42, "S", 4, manifest=folder / "protocol.json")
    p = json.loads((folder / "protocol.json").read_bytes())
    p["manifest"] = "0" * 64
    write(folder / "protocol.json", p)
    with pytest.raises(ValueError, match="distillation_protocol"):
        recovery.audit(root, 42, "S", 4)


def test_prior_must_be_earlier_and_weights_must_change(root):
    run = fixture(root)
    with pytest.raises(ValueError, match="previous_order"):
        recovery.audit(root, 42, "D", 2, run / "checkpoint_6.pt")
    old = load(run / "checkpoint_2.pt")
    new = load(run / "checkpoint_6.pt")
    for k in ("resampler", "xattn_blocks", "media_marker_delta"):
        new[k] = old[k]
    torch.save(new, run / "checkpoint_6.pt")
    with pytest.raises(ValueError, match="unchanged_weights"):
        recovery.audit(root, 42, "D", 3, run / "checkpoint_2.pt")


def test_private_cli(root, capsys):
    run = fixture(root, "A")
    args = ["--root", str(root), "--stage", "A", "--seed", "42", "--update", "2",
            "--previous", str(run / "checkpoint_2.pt"), "--manifest-sha256", sha(b"[]")]
    assert recovery.main(args) == 0
    output = capsys.readouterr().out
    assert str(root) not in output and "private-placeholder" not in output
    assert json.loads(output)["manifest_digest_checked"]
    assert recovery.main([*args, "--previous", str(root / "missing-private")]) == 1
    output = capsys.readouterr().out
    assert "missing-private" not in output and "error" in json.loads(output)


def test_optional_input_audit(root):
    fixture(root, "S")
    summary = root / "summary.json"
    record = dict(valid_sha256=sha(b"[]"), valid=26, tokenizer_revision=QWEN3_REVISION,
                  lengths={"valid_full": {"max": 512, "count": 26}})
    write(summary, record)
    assert recovery.audit(root, 42, "S", 4, input_summary=summary)["input_summary_checked"]
    for field, value in (("valid_sha256", "4" * 64), ("valid", 25), ("tokenizer_revision", "bad")):
        write(summary, {**record, field: value})
        with pytest.raises(ValueError, match="input_summary"):
            recovery.audit(root, 42, "S", 4, input_summary=summary)
    record["lengths"]["valid_full"]["max"] = 513
    write(summary, record)
    with pytest.raises(ValueError, match="input_summary"):
        recovery.audit(root, 42, "S", 4, input_summary=summary)


def test_production_cursor_shape_and_scheduler():
    p = dict(batch_size=4, world_size=4, examples=558128, grad_acc_steps=64, effective_batch=256, seed=43)
    receipt = recovery._indices(p, 128)
    order = torch.randperm(p["examples"], generator=torch.Generator().manual_seed(43)).tolist()
    assert receipt["global_sha256"] == sha(json.dumps(order[32768:33024], separators=(",", ":")).encode())
    params = nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([params], lr=1e-4, weight_decay=0.)
    sched = train.build_lr_scheduler(opt, 2000, .03, 1e-4)
    for _ in range(128):
        advance(opt, sched)
    state = dict(optimizer=opt.state_dict(), lr_scheduler=sched.state_dict())
    result = recovery._optimizer(dict(lr=1e-4, weight_decay=0., warmup_ratio=.03), state,
                                 128, 2000, {"weight": params})
    assert result["next_lr"] == sched.get_last_lr()[0]


def test_cli_bad_arguments_private(capsys):
    assert recovery.main(["--seed", "private-placeholder"]) == 1
    stream = capsys.readouterr()
    assert json.loads(stream.out) == {"error": "arguments"} and not stream.err
