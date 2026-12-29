"""Synthetic localized receipt and completion checks. No model or process group."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from tools import audit_textaware_regions as audit
from tools import replay_textaware_regions as replay


@pytest.fixture
def verified_inputs(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder)
        opts = SimpleNamespace(trial="LX", seed=42, stop=128, output=root, receipt=root / "receipt.json")
        checkpoint = root / "LX42" / "checkpoint_8192.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"synthetic checkpoint")
        expected = dict(pilot=dict(trial="LX", seed=42), microbatches=8192, updates=128,
                        checkpoint_sha256=replay.digest(checkpoint), metrics_sha256="1"*64,
                        settings_sha256="2"*64, tokens_sha256="3"*64, control_sha256="4"*64,
                        head_vs_shared=dict(changed_elements=1))
        monkeypatch.setattr(audit, "audit", lambda args: expected)
        opts.receipt.write_text(json.dumps(expected, indent=2, sort_keys=True))
        yield opts, expected, checkpoint


def test_restore_localized_uses_verified_steps_and_real_protocol(verified_inputs, monkeypatch):
    import torch
    from textaware import evaluate

    opts, _, _ = verified_inputs
    report, path = replay.verified(opts)
    settings = SimpleNamespace(dataset="llava-pretrain", engineering=False)
    model = torch.nn.Identity()
    model.setup_tokenizer = lambda tokenizer: None
    monkeypatch.setattr(replay.train, "build_model_config", lambda args: SimpleNamespace())
    monkeypatch.setattr(evaluate, "TextAwareForConditionalGeneration", lambda cfg: model)
    monkeypatch.setattr(evaluate, "FlamingoProcessor", lambda cfg: SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(evaluate, "load_state_dict_cpu", lambda ckpt: {"step": 8192})
    def check_precision(model, state, *, precision):
        assert precision == "auto" and state["step"] == 8192

    monkeypatch.setattr(evaluate, "load_trainable", check_precision)
    device = torch.device("cpu")
    restored, _ = replay.restore_localized(settings, path, report, device)
    assert restored.pilot == report["pilot"] and not restored.training
    with pytest.raises(ValueError, match="Incomplete pilot"):
        replay.restore_localized(settings, path, dict(report, microbatches=64), device)
    settings.dataset = "refcoco"
    with pytest.raises(ValueError, match="LLaVA"):
        replay.restore_localized(settings, path, report, device)


def test_verified_canonical_receipt_and_checkpoint(verified_inputs):
    opts, expected, path = verified_inputs
    assert replay.verified(opts) == (expected, path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint or receipt"):
        replay.verified(opts)


@pytest.mark.parametrize("change", ["tokens", "settings", "missing", "extra", "nested", "duplicate"])
def test_reject_partial_receipt_match(verified_inputs, change):
    opts, _, _ = verified_inputs
    rec = json.loads(opts.receipt.read_text())
    if change in ("tokens", "settings"):
        rec[change + "_sha256"] = "5"*64
    elif change == "missing":
        del rec["control_sha256"]
    elif change == "extra":
        rec["unexpected"] = 1
    elif change == "nested":
        rec["head_vs_shared"]["changed_elements"] = True  # True == 1 under dict equality.
    text = json.dumps(rec)
    if change == "duplicate":
        text = '{"updates":128,' + text[1:]
    opts.receipt.write_text(text)
    with pytest.raises(ValueError, match="Checkpoint or receipt|duplicate_json_key"):
        replay.verified(opts)


@pytest.mark.parametrize("trial,arm", [("LA", "A"), ("LC", "C"), ("LX", "C")])
def test_score_seals_verified_shards(verified_inputs, monkeypatch, trial, arm):
    opts, report, checkpoint = verified_inputs
    opts.trial = report["pilot"]["trial"] = trial
    opts.panels = opts.root = opts.result = opts.output
    opts.lookwhere_checkpoint = checkpoint
    opts.panel = "relation"
    manifest = opts.panels / "relation.jsonl"
    manifest.write_bytes(b"synthetic panel")
    monkeypatch.setitem(replay.PANELS, opts.panel, replay.digest(manifest))
    monkeypatch.setattr(replay, "_panel", lambda args: [None]*4)
    monkeypatch.setattr(replay.train, "build_model_config", lambda settings: None)
    model = SimpleNamespace(language_model=SimpleNamespace(to=lambda **kw: None), eval=lambda: None)
    monkeypatch.setattr(replay, "restore", lambda *args: (model, None))
    monkeypatch.setattr(replay, "_consensus", lambda *args: None)
    monkeypatch.setattr(replay.dist, "barrier", lambda: None)
    monkeypatch.setattr(replay, "_score", lambda *args: None)
    shards = [dict(sha256=hashlib.sha256(bytes([r])).hexdigest(), wall_s=r+1., decodes=8)
              for r in range(4)]
    monkeypatch.setattr(replay, "verify", lambda *args: (shards, []))
    settings = SimpleNamespace(arm=arm, dataset="llava-pretrain", engineering=False)
    replay.score(opts, report, checkpoint, settings, SimpleNamespace(is_main=True, device="cpu"))
    reg = json.loads((opts.result / "registration.json").read_text())
    done = json.loads((opts.result / "complete.json").read_text())
    assert reg["trial"] == trial and reg["checkpoint_sha256"] == report["checkpoint_sha256"]
    assert "rank_bindings_sha256" not in reg
    for rank, binding in enumerate(done["rank_bindings_sha256"]):
        payload = dict(registration=reg, rank=rank, receipt=shards[rank])
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        assert binding == hashlib.sha256(encoded).hexdigest()
    assert len(done["rank_bindings_sha256"]) == 4
    for key in ("trial", "checkpoint_sha256"):
        other = dict(reg, **{key: "changed"})
        assert all(x != y for x, y in zip(done["rank_bindings_sha256"],
                                          replay._rank_bindings(other, shards), strict=True))
