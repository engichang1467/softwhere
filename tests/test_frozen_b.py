import json
from types import SimpleNamespace

import pytest
import torch

from tools import frozen_b as fb
from tools import reader_fit_only as staging


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(selection_mode="image_only", connector_type="gated")
        self.vision_encoder = torch.nn.Linear(2, 2)
        self.resampler = torch.nn.Module()
        self.resampler.head = torch.nn.Linear(2, 2)
        self.resampler.project = torch.nn.Linear(2, 2)
        self.resampler.question_projection = None
        self.language_model = torch.nn.Module()
        self.language_model.embedding = torch.nn.Embedding(7, 2)
        self.language_model.get_input_embeddings = lambda: self.language_model.embedding
        self.xattn_blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        self.media_marker_delta = torch.nn.Parameter(torch.zeros(2))

    def forward(self, x):
        chosen = self.resampler.head(self.vision_encoder(x))
        return self.xattn_blocks[0](self.resampler.project(chosen)) + self.media_marker_delta


def tiny():
    model = Tiny()
    named = fb.bind(model)
    opt = torch.optim.AdamW(named.values(), lr=1e-4, weight_decay=0.0)
    schedule = fb.train.build_lr_scheduler(opt, 128, 0.03, 1e-4)
    return model, named, opt, schedule


def fixture():
    model, named, opt, sched = tiny()
    before = fb.fingerprint(model.resampler.head)
    model(torch.ones(1, 2)).sum().backward()
    fb.boundary(model, named, opt)
    opt.step()
    sched.step()
    fb.boundary(model, named, opt)
    assert not model.vision_encoder.training and not model.resampler.head.training
    assert before == fb.fingerprint(model.resampler.head)
    state = fb.state_for(
        named,
        opt,
        sched,
        42,
        before,
        1,
        [
            dict(
                update=1,
                loss=1.0,
                seconds=1.0,
                lr=sched.get_last_lr()[0],
                grad_norm=1.0,
                projector_grad_after_clip=0.0,
            )
        ],
    )
    return model, named, opt, sched, state


def test_exact_optimizer_no_selector_or_lm():
    model, named, opt, _, _ = fixture()
    assert set(named) == {
        "resampler.project.weight",
        "resampler.project.bias",
        "xattn_blocks.0.weight",
        "xattn_blocks.0.bias",
        "media_marker_delta",
    }
    for frozen in (model.vision_encoder, model.resampler.head, model.language_model):
        for p in frozen.parameters():
            assert p.grad is None and p not in opt.state and not p.requires_grad
    opt.add_param_group({"params": model.resampler.head.parameters()})
    with pytest.raises(ValueError, match="optimizer drift"):
        fb.boundary(model, named, opt)


def test_unexpected_gradient_or_head_mode():
    m, n, opt, _ = tiny()
    next(m.resampler.head.parameters()).grad = torch.zeros_like(m.resampler.head.weight)
    with pytest.raises(ValueError):
        fb.boundary(m, n, opt)


def test_no_distillation_or_legacy_dispatch(monkeypatch, capsys):
    from textaware import pilot

    for owner, key in (
        (pilot, "distill"),
        (pilot, "run_pilot"),
        (fb.train, "run_alignment"),
        (fb.train, "init_distributed"),
    ):
        monkeypatch.setattr(owner, key, lambda *a: pytest.fail("unexpected dispatch"))
    fb.main(["--seed", "42"])
    item = json.loads(capsys.readouterr().out)
    assert item["recipe"]["distill_steps"] == 0 and item["recipe"]["objective"] == "answer-ce"
    assert fb.sha(fb.policy(43)) != item["commitment"]
    with pytest.raises(ValueError):
        fb.main(["fit", "--seed", "43", "--expected-recipe", item["commitment"]])
    with pytest.raises(ValueError):
        fb.policy(44)


def test_recovery_seals_and_order(tmp_path):
    m, n, opt, sched, state = fixture()
    head = fb.fingerprint(m.resampler.head)
    fb.validate(state, n, 42, head)
    folder = tmp_path.resolve()
    pointer = fb.save(folder, state)
    proof = {"start": 1, "pointer": fb.digest(folder / "latest.json"), "checkpoint": pointer["sha256"]}
    fresh, params, _, _ = tiny()
    fresh.resampler.head.load_state_dict(m.resampler.head.state_dict())
    saved, received = fb.read_checkpoint(folder, params, 42, fb.fingerprint(fresh.resampler.head), proof)
    assert received == pointer and saved["step"] == 64
    assert all(torch.equal(w, params[k]) for k, w in n.items())
    assert fb.fingerprint(fresh.resampler.head) == head
    with pytest.raises(ValueError):
        fb.read_checkpoint(folder, params, 43, head, proof)
    with pytest.raises(ValueError):
        fb.read_checkpoint(folder, params, 42, "0" * 64, proof)
    with pytest.raises(ValueError):
        fb.save(folder, state)
    with (folder / "reader-1.pt").open("ab") as f:
        f.write(b"bad")
    with pytest.raises(ValueError):
        fb.read_checkpoint(folder, params, 42, head, proof)


@pytest.mark.parametrize(
    "mutation", ["joint", "optimizer", "step", "order", "old_source", "loss", "shape"]
)
def test_reject_joint_or_inconsistent(mutation):
    m, n, _, _, state = fixture()
    frozen = state["head_hash"]
    if mutation == "joint":
        state["resampler"]["head.weight"] = torch.ones(1)
    elif mutation == "optimizer":
        state["optimizer"]["param_groups"][0]["weight_decay"] = 0.01
    elif mutation == "step":
        state["step"] = 65
    elif mutation == "order":
        state["trainable_precision"]["names"].reverse()
    elif mutation == "old_source":
        state["recipe"]["frozen_head"] = fb.SOURCES[43][1]
    elif mutation == "loss":
        state["journal"][0]["loss"] = float("nan")
    elif mutation == "shape":
        state["resampler"]["project.weight"] = torch.ones(1)
    with pytest.raises(ValueError):
        fb.validate(state, n, 42, frozen)


def test_wrong_sites():
    assert fb.validate_sites(torch.arange(72)[None]) == list(range(72))
    for ids in (torch.arange(73), torch.arange(72).float()[None], torch.zeros(1, 72, dtype=torch.long)):
        with pytest.raises(ValueError):
            fb.validate_sites(ids)


def test_only_fit_downloads(tmp_path):
    for role in ("val", "testA", "testB", "development", "engineering"):
        with pytest.raises(ValueError, match="role"):
            staging.recover(
                [dict(image_id=42, split=role, image="images/COCO_train2014_000000000042.jpg")],
                tmp_path,
                download=False,
            )
    with pytest.raises(ValueError):
        fb.check_rows([dict(image_id=42, split="engineering", image="other")])


def test_digest_alone_cannot_open_fit(tmp_path):
    ns = SimpleNamespace(mode="fit", clearance=None, seed=42, expected_recipe=fb.sha(fb.policy(42)))
    with pytest.raises(ValueError, match="independent"):
        fb.train_reader(ns, None)


def test_orphan_and_stale_recovery_rejected(tmp_path):
    m, n, opt, sched, state = fixture()
    folder = tmp_path.resolve()
    pointer = fb.save(folder, state)
    head = fb.fingerprint(m.resampler.head)
    pins = {"start": 1, "pointer": fb.digest(folder / "latest.json"), "checkpoint": pointer["sha256"]}
    with pytest.raises(ValueError):
        fb.read_checkpoint(folder, n, 42, head, dict(pins, checkpoint="0" * 64))
    (folder / "reader-32.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="orphan"):
        fb.read_checkpoint(folder, n, 42, head, pins)


def test_real_digest_cannot_skip_first_boundary(tmp_path, monkeypatch):
    out = tmp_path / "out"
    root = out / "seed-42"
    root.mkdir(parents=True)
    (root / "tokens.json").write_text("{}")
    (root / "smoke.json").write_text(
        json.dumps(
            dict(
                code="1" * 64,
                policy=fb.sha(fb.policy(42)),
                reader_update=0,
                gradients_ok=True,
                selector_updates=0,
                parity=True,
                scalar_checks=6,
                trainables=120,
            )
        )
    )
    monkeypatch.setattr(fb, "source_digest", lambda: "1" * 64)
    approval = tmp_path / "approve.json"
    ns = SimpleNamespace(
        mode="fit",
        clearance=approval,
        output=out,
        seed=42,
        until=128,
        clearance_sha256="",
        expected_recipe=fb.sha(fb.policy(42)),
    )

    def update(start):
        approval.write_text(
            json.dumps(
                dict(
                    registration="8275132746",
                    seed=42,
                    mode="fit",
                    code="1" * 64,
                    recipe=ns.expected_recipe,
                    start=start,
                    until=ns.until,
                    root=str(root),
                    tokens=fb.digest(root / "tokens.json"),
                    smoke=fb.digest(root / "smoke.json"),
                    revision="f" * 40,
                    selector_updates=0,
                )
            )
        )
        ns.clearance_sha256 = fb.digest(approval)

    update(0)
    with pytest.raises(ValueError, match="launch boundary"):
        fb.pin_reader(ns)
    ns.until = 1
    update(0)
    assert fb.pin_reader(ns)["start"] == 0
    ns.seed = 43
    with pytest.raises(ValueError):
        fb.pin_reader(ns)


def test_learning_rate_and_readback():
    m, n, opt, sched, state = fixture()
    state["journal"][0]["lr"] = 0.0
    with pytest.raises(ValueError, match="journal"):
        fb.validate(state, n, 42, fb.fingerprint(m.resampler.head))
    with pytest.raises(ValueError):
        fb.parameter_digest(dict(missing=torch.nn.Parameter(torch.ones(1))), gradients=True)


def test_ordered_optimizer_moments(monkeypatch):
    from copy import deepcopy

    _, named, opt, scheduler, state = fixture()
    reference = deepcopy(state)
    monkeypatch.setattr(fb.d3, "consensus", lambda ctx, payload: None)
    fb.verify_moments(named, opt, scheduler, reference, None)
    first, second = [p for p in named.values() if p.shape == (2, 2)]
    opt.state[first]["exp_avg"].fill_(3.0)
    opt.state[second]["exp_avg"].fill_(9.0)
    reference = deepcopy(
        fb.state_for(named, opt, scheduler, 42, state["head_hash"], 1, state["journal"])
    )
    opt.state[first], opt.state[second] = opt.state[second], opt.state[first]
    with pytest.raises(ValueError, match="moment drift"):
        fb.verify_moments(named, opt, scheduler, reference, None)


def test_fit_digest_is_independent_of_caller_rows(tmp_path):
    photo = dict(image_id=12, image="images/COCO_train2014_000000000012.jpg", split="fit")
    with pytest.raises(ValueError, match="allowlist"):
        staging.recover([photo], tmp_path, download=False)
    with pytest.raises(ValueError, match="role"):
        staging.recover([photo, photo], tmp_path, download=False)
    with pytest.raises(ValueError, match="role"):
        staging.recover([dict(photo, image="../x.jpg")], tmp_path, download=False)


def test_sequence_parity_includes_stops_and_raw_logits():
    prefix = torch.tensor([[31, 32]])
    anchor = SimpleNamespace(
        sequences=torch.tensor([[31, 32, 4, 9]]),
        logits=[torch.tensor([[1.0, 2.0]]), torch.tensor([[1.0, 3.0]])],
    )
    assert fb.compare_sequence(anchor, anchor, prefix, {9, 11}, {9}) == [4, 9]
    with pytest.raises(ValueError, match="logit drift"):
        fb.compare_sequence(
            anchor,
            SimpleNamespace(
                sequences=anchor.sequences, logits=[anchor.logits[0], torch.tensor([[1.0, 3.5]])]
            ),
            prefix,
            {9},
            {9},
        )
    with pytest.raises(ValueError, match="boundary"):
        fb.compare_sequence(anchor, anchor, prefix, {4, 9}, {9})
    with pytest.raises(ValueError, match="token drift"):
        fb.compare_sequence(
            anchor,
            SimpleNamespace(sequences=torch.tensor([[31, 32, 5, 9]]), logits=anchor.logits),
            prefix,
            {9},
            {9},
        )


def test_collective_peer_abort(monkeypatch):
    ctx = SimpleNamespace(device="cpu", world_size=4)
    monkeypatch.setattr(fb.train, "all_reduce_sum", lambda x: x.new_tensor(3))
    with pytest.raises(ValueError, match="other worker"):
        fb.coordinated(ctx, "checkpoint", lambda: True)
    with pytest.raises(ValueError, match="ValueError"):
        fb.coordinated(ctx, "checkpoint", lambda: int("bad"))


def test_synthetic_two_update_restart(tmp_path):
    torch.manual_seed(42)
    m, named, opt, sched, state = fixture()
    path = tmp_path.resolve()
    pointer = fb.save(path, state)
    pins = {"start": 1, "checkpoint": pointer["sha256"], "pointer": fb.digest(path / "latest.json")}
    torch.manual_seed(42)
    r, other, opt_r, sched_r = tiny()
    loaded, _ = fb.read_checkpoint(path, other, 42, fb.fingerprint(r.resampler.head), pins)
    opt_r.load_state_dict(loaded["optimizer"])
    sched_r.load_state_dict(loaded["lr_scheduler"])
    assert fb.moment_digest(named, opt, sched, state) == fb.moment_digest(other, opt_r, sched_r, loaded)
    assert fb.parameter_digest(named) == fb.parameter_digest(other)
    before = fb.parameter_digest(named)
    for model, params, o, s in [(m, named, opt, sched), (r, other, opt_r, sched_r)]:
        o.zero_grad(set_to_none=True)
        model(torch.tensor([[2.0, 1.0]])).sum().backward()
        fb.boundary(model, params, o)
        o.step()
        s.step()
        assert fb.fingerprint(model.resampler.head) == state["head_hash"]
    assert before != fb.parameter_digest(named) == fb.parameter_digest(other)
    assert sched.state_dict() == sched_r.state_dict()
    for name, p in named.items():
        assert all(torch.equal(v, opt_r.state[other[name]][k]) for k, v in opt.state[p].items())


def test_suffix_and_token_lock():
    tok = SimpleNamespace(
        eos_token_id=3, encode=lambda text, **kw: [2, 3, 4], decode=lambda target, **kw: "answer"
    )
    target = torch.tensor([2, 3, 4])
    item = dict(input_ids=torch.tensor([0, 2, 3, 4]), labels=torch.tensor([-100, 2, 3, 4]))
    fb.check_suffix(item, target, "answer", tok)
    with pytest.raises(ValueError):
        fb.check_suffix(item, target, "another", tok)
    with pytest.raises(ValueError):
        fb.check_suffix(item, torch.tensor([2, 4]), "answer", tok)


def test_rank_local_setup_failure_is_collective(monkeypatch):
    monkeypatch.setattr(fb.train, "all_reduce_sum", lambda value: value * 4)
    ctx = SimpleNamespace(device="cpu", world_size=4)

    def corrupt():
        raise RuntimeError("fixture")

    with pytest.raises(ValueError, match="setup failed"):
        fb.coordinated(ctx, "setup", corrupt)


def test_controller_record_is_independent():
    ns = SimpleNamespace(mode="fit", clearance=None)
    with pytest.raises(ValueError, match="independent"):
        fb.pin_reader(ns)
