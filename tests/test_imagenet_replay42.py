import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from tools import imagenet_replay42 as replay
from tpu.rank_checkpoint import state_digest


def test_replay_requires_completed_study(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        replay.inputs(tmp_path, tmp_path)


def test_replay_requires_four_tpus():
    ctx = SimpleNamespace(backend="gloo", world_size=4, device=torch.device("cpu"))
    with pytest.raises(RuntimeError, match="four-rank TPU"):
        replay.execute(None, ctx)


def test_model_loading_checks_bytes_keys_and_sampler(tmp_path):
    model = torch.nn.Linear(3, 2)
    expected = model.weight.detach().clone()
    path = tmp_path / "final.pt"
    torch.save(model.state_dict(), path)
    with torch.no_grad():
        model.weight.zero_()
    desc = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), logit_offset=-2.4, temperature=.8)
    replay.restore(model, tmp_path, "final", desc)
    assert torch.equal(model.weight, expected)
    assert model.logit_offset == -2.4 and model.temperature == .8
    with pytest.raises(ValueError, match="Invalid LookThere weight"):
        replay.restore(torch.nn.Linear(3, 4), tmp_path, "final", desc)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        replay.restore(model, tmp_path, "final", desc)


@pytest.fixture
def fit(tmp_path, monkeypatch):
    cfg = {"code_sha256": "a" * 64, "val_digest": "d" * 64}
    monkeypatch.setattr(replay.fit, "config", lambda *args, **kwargs: cfg)
    rows = [dict(epoch=e, step=e*10010) for e in range(36)]

    def finished(group, *, strict):
        assert strict
        return {"validation": rows}

    monkeypatch.setattr(replay, "summarize", finished)
    (tmp_path / "commit").write_text(replay.FIT_COMMIT)
    train = tmp_path / "train"
    (train / "recovery").mkdir(parents=True)
    (train / "config.json").write_text(json.dumps(cfg))
    weights = {name: dict(sha256=digit * 64, temperature=1. if name == "warmup" else .3, logit_offset=3.)
               for name, digit in (("warmup", "1"), ("final", "2"))}
    index = dict(completed=350350, milestones=weights)
    index["index_sha256"] = state_digest(index)
    (train / "recovery/latest.json").write_text(json.dumps(index))
    acks = dict(warmup=dict(**weights["warmup"], step=150150), final=dict(**weights["final"], step=350350))
    (train / "telemetry.json").write_text(json.dumps(dict(confirmed_milestones=acks)))
    return tmp_path


def test_metadata_reader_checks_signed_source_and_milestones(fit):
    commit, config, models = replay.inputs(fit, fit)
    assert commit == replay.FIT_COMMIT and config["val_digest"] == "d"*64
    assert models["final"][1]["step"] == 350350
    assert models["warmup"][0]["sha256"] == "1"*64
    (fit / "train/config.json").write_text("{}")
    with pytest.raises(ValueError, match="signed code"):
        replay.inputs(fit, fit)


@pytest.mark.parametrize("bad", ["step", "logit_offset", "temperature", "sha256"])
def test_metadata_reader_checks_sampling_and_step(fit, bad):
    receipt = fit / "train/telemetry.json"
    data = json.loads(receipt.read_bytes())
    data["confirmed_milestones"]["final"][bad] = None
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="receipt"):
        replay.inputs(fit, fit)


def test_index_tampering(fit):
    pointer = fit / "train/recovery/latest.json"
    index = json.loads(pointer.read_bytes())
    index["milestones"]["warmup"]["temperature"] = 0.3
    pointer.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="index digest"):
        replay.inputs(fit, fit)


@pytest.mark.parametrize("metric", ["disjoint_top1_pct", "correct5", "mean_capacity", "fallback", "ce"])
def test_measurements_are_strict_but_durations_can_differ(metric):
    actual = dict(images=50_000, disjoint_images=49_201, batches=1563, correct=40_000, correct5=47_000,
                  top1_pct=80., top5_pct=94., ce=.9, mean_k=200., mean_capacity=512., fallback=0,
                  disjoint_top1_pct=81., disjoint_top5_pct=94., disjoint_ce=.87, sparsity_pct=85.,
                  disjoint_sparsity_pct=84., seconds=55.)
    expected = dict(actual, epoch=35, seconds=60.)
    replay.check_replay(actual, expected)
    actual[metric] += .001
    with pytest.raises(ValueError, match=metric):
        replay.check_replay(actual, expected)


@pytest.fixture
def replay_receipt(fit):
    folder = fit / "paired"
    folder.mkdir()
    table = [[[0, 0, 0], [0, 0, 0], [0, 0, n]] for n in (49_201, 799)]
    expected = dict(images=50_000, disjoint_images=49_201, batches=1563, correct=50_000, correct5=50_000,
                    top1_pct=100., top5_pct=100., ce=.01, mean_k=1369., mean_capacity=1369., fallback=0,
                    disjoint_top1_pct=100., disjoint_top5_pct=100., disjoint_ce=.01, sparsity_pct=0.,
                    disjoint_sparsity_pct=0.)
    endpoints = {}
    validations = [None] * 36
    for name, epoch, digit in (("warmup", 15, "1"), ("final", 35, "2")):
        endpoints[name] = dict(sha256=digit * 64, epoch=epoch, metrics=expected.copy())
        validations[epoch] = dict(expected, epoch=epoch)
    receipt = dict(commit=replay.FIT_COMMIT, code_sha256="a"*64, val_digest="d"*64, seed=42, resamples=20_000,
                   endpoints=endpoints, contingency=table, comparisons=replay.paired_counts(table),
                   replay_seconds=122., private="never-publish")
    config = fit / "train/config.json"
    config.write_text(json.dumps(dict(json.loads(config.read_bytes()), seed=42)))
    return folder, receipt, dict(status="complete", validation=validations)


def _write(folder, receipt):
    payload = json.dumps(receipt).encode()
    (folder / "pairs.json").write_bytes(payload)
    (folder / "pairs.ok").write_text(hashlib.sha256(payload).hexdigest() + "\n")


def test_only_verified_aggregate_fields_are_exported(replay_receipt):
    folder, receipt, summary = replay_receipt
    _write(folder, receipt)
    output = replay.verified_pairs(folder, folder.parent, summary)
    assert output["contingency"] == receipt["contingency"]
    assert output["comparisons"]["official"]["top1"]["n"] == 50_000
    assert "never-publish" not in json.dumps(output)
    assert output["checkpoint_sha256"]["final"] == "2"*64


@pytest.mark.parametrize("fault", ["failed", "partial", "changed-index", "wrong-model", "other-run",
                                    "wrong-table", "wrong-interval", "loss-drift", "duration"])
def test_pair_publication_gate(replay_receipt, fault):
    folder, receipt, summary = replay_receipt
    if fault == "partial":
        summary["status"] = "partial"
    elif fault == "changed-index":
        pointer = folder.parent / "train/recovery/latest.json"
        pointer.write_text(json.dumps(dict(json.loads(pointer.read_bytes()), completed=1)))
    elif fault == "wrong-model":
        receipt["endpoints"]["warmup"]["sha256"] = "3"*64
    elif fault == "other-run":
        receipt["code_sha256"] = "z"*64
    elif fault == "wrong-table":
        receipt["contingency"][0][2][2] -= 1
        receipt["contingency"][0][2][1] += 1
        receipt["comparisons"] = replay.paired_counts(receipt["contingency"])
    elif fault == "wrong-interval":
        receipt["comparisons"]["official"]["top1"]["low_pp"] = -.5
    elif fault == "loss-drift":
        receipt["endpoints"]["final"]["metrics"]["ce"] += .1
    elif fault == "duration":
        receipt["replay_seconds"] = 0.
    _write(folder, receipt)
    if fault == "failed":
        (folder / "pairs.ok").unlink()
    with pytest.raises(ValueError):
        replay.verified_pairs(folder, folder.parent, summary)


def test_digest_blocks_changed_bytes(replay_receipt):
    folder, receipt, summary = replay_receipt
    _write(folder, receipt)
    with (folder / "pairs.json").open("ab") as out:
        out.write(b" ")
    with pytest.raises(ValueError, match="digest"):
        replay.verified_pairs(folder, folder.parent, summary)


def test_asymmetric_checkpoint_margins_and_population_order(replay_receipt):
    folder, receipt, summary = replay_receipt
    # Native gains seven top-1 hits and loses four among disjoint rows. Only
    # dense gets the two overlapping images right, including in its top five.
    table = [[[0, 0, 7], [0, 0, 0], [0, 4, 49_190]], [[0, 0, 0], [0, 0, 0], [2, 0, 797]]]
    receipt.update(contingency=table, comparisons=replay.paired_counts(table))
    for name, epoch, missed, top5, excluded in (("warmup", 15, 7, 7, 0), ("final", 35, 6, 2, 2)):
        scores = dict(correct=50_000-missed, correct5=50_000-top5, top1_pct=100*(50_000-missed)/50_000,
                      top5_pct=100*(50_000-top5)/50_000, disjoint_top1_pct=100*(49_201-missed+excluded)/49_201,
                      disjoint_top5_pct=100*(49_201-top5+excluded)/49_201)
        receipt["endpoints"][name]["metrics"].update(scores)
        summary["validation"][epoch].update(scores)
    _write(folder, receipt)
    stats = replay.verified_pairs(folder, folder.parent, summary)["comparisons"]
    assert stats["official"]["top1"]["gained"] == 7 and stats["official"]["top1"]["lost"] == 6
    assert stats["disjoint"]["top5"]["gained"] == 7 and stats["disjoint"]["top5"]["lost"] == 0


@pytest.mark.parametrize("key", ["temperature", "logit_offset"])
def test_consistent_but_off_schedule_sampler(fit, key):
    pointer = fit / "train/recovery/latest.json"
    index = json.loads(pointer.read_bytes())
    index["milestones"]["final"][key] = .8
    del index["index_sha256"]
    index["index_sha256"] = state_digest(index)
    pointer.write_text(json.dumps(index))
    ack = fit / "train/telemetry.json"
    receipt = json.loads(ack.read_bytes())
    receipt["confirmed_milestones"]["final"][key] = .8
    ack.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="receipt"):
        replay.inputs(fit, fit)


@pytest.mark.parametrize("invalid", ["dtype", "nonfinite"])
def test_signed_invalid_weight_fails_closed(tmp_path, invalid):
    model = torch.nn.Linear(3, 2)
    state = model.state_dict()
    state["weight"] = state["weight"].half() if invalid == "dtype" else torch.full_like(state["weight"], torch.inf)
    path = tmp_path / "warmup.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="Invalid LookThere weight"):
        replay.restore(model, tmp_path, "warmup", {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})


def test_replay_round_trip_no_predictions_and_no_overwrite(monkeypatch, replay_receipt):
    folder, receipt, summary = replay_receipt
    group = folder.parent
    args = SimpleNamespace(group=group, output=folder, weights=None, data=None)
    ctx = SimpleNamespace(backend="tpu_dist", world_size=4, device=SimpleNamespace(type="tpu"), is_main=True)
    monkeypatch.setattr(replay.fit, "get_amp_dtype", lambda _: torch.bfloat16)
    monkeypatch.setattr(replay.fit, "seed_all", lambda seed, device: None)
    monkeypatch.setattr(replay.fit, "collectively", lambda ctx, fn: fn())
    monkeypatch.setattr(replay.fit, "make_loader", lambda *args: object())
    monkeypatch.setattr(replay.fit, "validation_overlap", lambda root: torch.arange(50_000) < 799)
    monkeypatch.setattr(replay.fit, "build_model", lambda weights: SimpleNamespace(to=lambda device: object()))
    cfg = json.loads((group / "train/config.json").read_bytes())
    index = json.loads((group / "train/recovery/latest.json").read_bytes())
    endpoints = {k: (index["milestones"][k], summary["validation"][r["epoch"]])
                 for k, r in receipt["endpoints"].items()}
    monkeypatch.setattr(replay, "inputs", lambda group, data: (replay.FIT_COMMIT, cfg, endpoints))
    calls = []
    monkeypatch.setattr(replay, "restore", lambda model, folder, name, desc: calls.append(name))

    def score(model, loader, ctx, *, dense, overlap):
        assert calls[-1] == ("warmup" if dense else "final")
        return receipt["endpoints"][calls[-1]]["metrics"], torch.ones((50_000, 2), dtype=torch.bool)

    monkeypatch.setattr(replay, "score", score)
    replay.execute(args, ctx)
    assert calls == ["warmup", "final"]
    payload = (folder / "pairs.json").read_bytes()
    assert len(payload) < 10_000
    (folder / "pairs.ok").write_text(hashlib.sha256(payload).hexdigest() + "\n")
    assert replay.verified_pairs(folder, group, summary)["comparisons"] == receipt["comparisons"]
    with pytest.raises(FileExistsError):
        replay.execute(args, ctx)
    assert (folder / "pairs.json").read_bytes() == payload
