"""CPU-only, synthetic precision sentinels for the train/eval/profile boundary."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from transformers import AutoModelForCausalLM

from test_ablation_features import weights  # noqa: F401
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_qwen3 import tiny_qwen
from textaware import evaluate, train
from textaware.config import LLM_NAMES
from textaware.model import TextAwareForConditionalGeneration
from tools import profile_textaware


def _patch(monkeypatch):
    calls = []

    def pretrained(*args, **kw):
        calls.append(kw["dtype"])
        return AutoModelForCausalLM.from_config(tiny_qwen()).to(kw["dtype"])

    tokenizer = SimpleNamespace(add_special_tokens=lambda _: 0, convert_tokens_to_ids=lambda _: IMAGE_TOKEN_ID)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", pretrained)
    monkeypatch.setattr(evaluate, "get_amp_dtype", lambda _: torch.bfloat16)
    monkeypatch.setattr(evaluate, "FlamingoProcessor", lambda _: SimpleNamespace(tokenizer=tokenizer))
    return calls


def _cfg(sparse=None, **kw):
    return build_config(llm_model_name=LLM_NAMES["qwen3"], text_config=None,
                        torch_dtype="bfloat16", lookwhere_checkpoint=sparse,
                        softwhere_topk_patches=72 if sparse else 8, **kw)


def _net(cfg):
    torch.manual_seed(42)
    net = TextAwareForConditionalGeneration(deepcopy(cfg)).eval()
    net.pilot = {"arm": "B"}
    return net


def _payload(net):
    return dict(llm_model_name=net.config.llm_model_name, llm_revision=net.config.llm_revision,
                resampler=net.resampler.state_dict(), xattn_blocks=net.xattn_blocks.state_dict(),
                media_marker_delta=net.media_marker_delta.detach().clone(), pilot=net.pilot, step=32)


def _assert_same(a, b):
    for first, second in zip(a, b, strict=True):
        assert first.dtype == second.dtype and torch.equal(first, second)


def _stack(net):
    return [*net.resampler.parameters(), *net.xattn_blocks.parameters(), net.media_marker_delta]


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("mixed", [True, False])
@torch.no_grad()
def test_cold_restore_preserves_storage_logits_and_decoder_aliases(weights, monkeypatch, tmp_path, sparse, mixed):
    calls = _patch(monkeypatch)
    cfg = _cfg(weights[0] if sparse else None)
    net = _net(cfg)
    if not mixed:
        net.configure_trainable_parameters()
    net.xattn_blocks[0].attn_gate.fill_(0.0626)
    net.xattn_blocks[0].ff_gate.fill_(0.0829)
    net.media_marker_delta[0] = 1.0001
    state = _payload(net)
    path = tmp_path / "saved.pt"
    torch.save(state, path)
    spec = (cfg, path, net.pilot, 32, {})
    inputs = dict(input_ids=torch.tensor([[IMAGE_TOKEN_ID, 12, 7]]), use_cache=False,
                  pixel_values=torch.randn(1, 3, cfg.image_size, cfg.image_size))
    for amp in (False, True):
        torch.manual_seed(42)
        other, _ = evaluate.restore(spec, torch.device("cpu"))
        _assert_same(_stack(other), _stack(net))
        assert other.get_input_embeddings().weight.dtype == torch.bfloat16
        assert other.language_model.model.layers[0].gated_xattn is other.xattn_blocks[0]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=amp):
            original, restored = net(**inputs), other(**inputs)
        _assert_same([original.logits, original.patch_indices], [restored.logits, restored.patch_indices])
    assert calls == [torch.bfloat16] * 3 and cfg.text_config is None
    if not mixed:
        with pytest.warns(RuntimeWarning, match="legacy"):
            old, _ = evaluate.restore(spec, torch.device("cpu"), precision="legacy")
        assert old.media_marker_delta[0].item() == 1.0
        assert old.xattn_blocks[0].attn_gate.item() == 0.0625
        assert other.xattn_blocks[0].attn_gate.item() != 0.0625


def test_opt_in_retains_fp32_initial_draws(monkeypatch):
    _patch(monkeypatch)
    args = ["--data-dir", "unused", "--dataset", "llava-pretrain"]
    assert not hasattr(train.parse_args(args), "trainable_precision")
    opt = train.parse_args([*args, "--trainable-precision", "fp32"])
    assert train.build_model_config(opt).trainable_precision == "fp32"
    old = _net(_cfg())
    new = _net(_cfg(trainable_precision="fp32"))
    _assert_same(old.language_model.parameters(), new.language_model.parameters())
    _assert_same(old.vision_encoder.parameters(), new.vision_encoder.parameters())
    assert new.get_input_embeddings().weight.dtype == torch.bfloat16
    assert all(t.dtype == torch.float32 for t in _stack(new))
    for first, second in ((old.resampler, new.resampler), (old.xattn_blocks, new.xattn_blocks)):
        pairs = list(zip(first.parameters(), second.parameters(), strict=True))
        assert all(torch.equal(a, b.bfloat16()) for a, b in pairs)
        assert any(not torch.equal(a.float(), b) for a, b in pairs)


class _Mini(nn.Module):
    def __init__(self, *, versioned=True, mixed=False):
        super().__init__()
        self.pilot = {"arm": "B"}
        self.config = SimpleNamespace(llm_model_name="toy", llm_revision="one", dtype=torch.bfloat16,
                                      lookwhere_checkpoint=True, trainable_precision="fp32" if versioned else None)
        self.resampler = nn.Linear(3, 2)
        self.xattn_blocks = nn.ModuleList([nn.Linear(2, 2)])
        self.media_marker_delta = nn.Parameter(torch.tensor([1.0001, 0.0626]))
        if mixed:
            self.xattn_blocks.bfloat16()
            self.media_marker_delta = nn.Parameter(self.media_marker_delta.detach().bfloat16())

    def configure_trainable_parameters(self):
        return self.float().parameters()


def _optim(net):
    opt = torch.optim.AdamW(_stack(net), lr=1e-4, weight_decay=0.)
    return opt, torch.optim.lr_scheduler.StepLR(opt, 3)


def _advance(net, opt, sched):
    for i, p in enumerate(_stack(net)):
        p.grad = torch.full_like(p, (i + 1) / 10.)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)


def _checkpoint(net, path):
    opt, scheduler = _optim(net)
    _advance(net, opt, scheduler)
    train.save_trainable(path, net, opt, scheduler, 32, grad_acc_steps=32)
    return torch.load(path, map_location="cpu", weights_only=True), opt, scheduler


@pytest.mark.parametrize("origin", ["fresh", "promoted", "unversioned-fp32"])
def test_next_adamw_step_and_provenance(tmp_path, origin):
    old = _Mini(versioned=origin == "fresh", mixed=origin == "promoted")
    state, opt, scheduler = _checkpoint(old, tmp_path / "previous.pt")
    assert ("trainable_precision" in state) == (origin == "fresh")
    new = _Mini()
    resume, clock = _optim(new)
    before = list(map(id, _stack(new)))
    train.check_pilot_update(state["optimizer"], state["lr_scheduler"], 1)
    train.load_trainable(new, state, precision="fp32", optimizer=resume)
    resume.load_state_dict(deepcopy(state["optimizer"]))
    clock.load_state_dict(state["lr_scheduler"])
    assert list(map(id, _stack(new))) == before
    # Independent reference lifts leaves and moments explicitly at the same
    # boundary. Promotion cannot undo any rounding on the earlier steps.
    old.float()
    for row in opt.state.values():
        for name in ("exp_avg", "exp_avg_sq"):
            row[name] = row[name].float()
    for a, b in zip(_stack(old), _stack(new), strict=True):
        _assert_same([a, *opt.state[a].values()], [b, *resume.state[b].values()])
    _advance(old, opt, scheduler)
    _advance(new, resume, clock)
    _assert_same(_stack(new), _stack(old))
    assert scheduler.state_dict() == clock.state_dict()
    train.save_trainable(tmp_path / "next.pt", new, resume, clock, 64, grad_acc_steps=32)
    result = torch.load(tmp_path / "next.pt", weights_only=True, map_location="cpu")
    assert result["trainable_precision"]["origin"] == origin
    assert result["trainable_precision"]["names"][-1] == "media_marker_delta"
    assert result["trainable_precision"]["version"] == 1
    with pytest.raises(ValueError, match="downgrade"):
        train.load_trainable(_Mini(), result, precision="legacy")
    untagged = _Mini(versioned=False)
    with pytest.raises(ValueError, match="--trainable-precision"):
        train.load_trainable(untagged, result, precision="fp32", optimizer=_optim(untagged)[0])


@pytest.mark.parametrize("fault", ["version", "names", "dtype", "gate", "marker", "absent", "shape", "order",
                                  "missing", "wrong_moment", "negative", "nan", "unknown",
                                  "beta", "clock", "keys", "mixed_block"])
def test_reject_before_copy(tmp_path, fault):
    state, _, _ = _checkpoint(_Mini(), tmp_path / "src.pt")
    new = _Mini()
    opt, _ = _optim(new)
    original = deepcopy(new.state_dict())
    group = state["optimizer"]["param_groups"][0]
    moments = state["optimizer"]["state"][0]
    if fault == "beta":
        group["betas"] = (0.8, 0.99)
    elif fault == "clock":
        moments["step"] = torch.tensor(True)
    elif fault == "keys":
        state["resampler"] = dict(reversed(list(state["resampler"].items())))
    elif fault == "mixed_block":
        state["xattn_blocks"]["0.bias"] = state["xattn_blocks"]["0.bias"].bfloat16()
    elif fault == "version":
        state["trainable_precision"]["version"] = True
    elif fault == "names":
        state["trainable_precision"]["names"].reverse()
    elif fault == "dtype":
        state["media_marker_delta"] = state["media_marker_delta"].bfloat16()
    elif fault == "gate":
        state["xattn_blocks"]["0.weight"].fill_(float("nan"))
    elif fault == "marker":
        state["media_marker_delta"] = torch.ones(1)
    elif fault == "absent":
        del state["media_marker_delta"]
    elif fault == "shape":
        moments["exp_avg"] = torch.zeros(1)
    elif fault == "order":
        group["params"].reverse()
    elif fault == "missing":
        del state["optimizer"]["state"][0]
    elif fault == "wrong_moment":
        moments["exp_avg"] = moments["exp_avg"].bfloat16()
    elif fault == "negative":
        moments["exp_avg_sq"].fill_(-1)
    elif fault == "nan":
        moments["exp_avg_sq"].fill_(float("inf"))
    with pytest.raises(ValueError):
        train.load_trainable(new, state, precision="unknown" if fault == "unknown" else "fp32", optimizer=opt)
    _assert_same(original.values(), new.state_dict().values())


@pytest.mark.parametrize("mode", ["auto", "fp32"])
def test_profile_restores_legacy_mixed_after_configure(monkeypatch, mode):
    from textaware import data, model

    old = _Mini(versioned=False, mixed=True)
    old.pilot = dict(arm="B", seed=42, selector_sha256="toy")
    state = _payload(old)
    info = dict(selector_sha256="toy", fixed_padding=False, max_seq_len=128)
    raw = _Mini(versioned=False)
    raw.language_model = nn.Linear(1, 1)
    raw.language_model.activation_checkpointing_enable = lambda **kw: None
    raw.setup_tokenizer = lambda tok: None
    monkeypatch.setattr(model, "TextAwareForConditionalGeneration", lambda _: raw)
    monkeypatch.setattr(data, "FlamingoProcessor", lambda _: SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(data, "AlignmentDataset", lambda *_: [None])
    monkeypatch.setattr(profile_textaware, "_checkpoint", lambda *_: (raw.config, state, None, 1, info))
    monkeypatch.setattr(profile_textaware, "_batches", lambda *_: [])
    args = SimpleNamespace(arm="B", seed=42, trainable_precision=mode, data_dir=None)
    restored, _, record = profile_textaware._prepare(args, SimpleNamespace(device=torch.device("cpu"), rank=0))
    if mode == "fp32":
        old.float()
    _assert_same(_stack(restored), _stack(old))
    assert record["restored_precision"]["media_marker_delta"] == str(old.media_marker_delta.dtype)
    assert record["trainable_precision"] == mode


@pytest.mark.parametrize("connector,sparse", [("gated", False), ("gated", True), ("mlp", True)])
def test_master_export_constructor(weights, monkeypatch, tmp_path, connector, sparse):
    _patch(monkeypatch)
    cfg = _cfg(weights[0] if sparse else None, connector_type=connector, trainable_precision="fp32")
    net = _net(cfg)
    if connector == "gated":
        with torch.no_grad():
            net.xattn_blocks[0].attn_gate.fill_(0.0626)
            net.media_marker_delta.fill_(1.0001)
    net.save_pretrained(tmp_path)
    other = TextAwareForConditionalGeneration.from_pretrained(tmp_path, dtype=torch.bfloat16).eval()
    assert other.get_input_embeddings().weight.dtype == torch.bfloat16
    _assert_same(net.resampler.parameters(), other.resampler.parameters())
    _assert_same(net.xattn_blocks.parameters(), other.xattn_blocks.parameters())
    if connector == "gated":
        _assert_same([net.media_marker_delta], [other.media_marker_delta])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cold_load_handles_partially_promoted_destination(dtype):
    net = _Mini(versioned=False)
    source = _Mini(versioned=False)
    with torch.no_grad():
        source.xattn_blocks[0].bias.fill_(1.0001)
    layer = net.xattn_blocks[0]
    layer.bias = nn.Parameter(layer.bias.detach().to(dtype))
    train.load_trainable(net, _payload(source))
    _assert_same(_stack(net), _stack(source))


def test_no_lossy_or_nonfinite_legacy_conversion():
    net = _Mini(versioned=False)
    net.config.dtype = torch.float16
    state = _payload(net)
    state["media_marker_delta"][0] = 1e6
    with pytest.warns(RuntimeWarning), pytest.raises(ValueError, match="overflow"):
        train.load_trainable(net, state, precision="legacy")
    assert net.media_marker_delta.dtype == torch.float32
