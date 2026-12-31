"""Offline contracts for the text-only 2507 Instruct checkpoint."""

import hashlib
import json
import math
from pathlib import Path
import subprocess

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, Qwen3Config

from test_ablation_features import weights
from test_textaware_model import build_config
from test_textaware_refcoco import prepared, tokenizer
from textaware import config, data, model, train
from textaware.config import LLM_NAMES, QWEN4B, QWEN4B_REVISION
from textaware.evaluate import checkpoint_spec, restore
from textaware.flamingo import FlamingoLayer
from textaware.refcoco import Frame, digest
from tools.verify_refcoco_tokens import main as verify


NAME = LLM_NAMES[QWEN4B]


@pytest.fixture
def instruct(monkeypatch, tmp_path):
    tok = tokenizer()
    tok.add_tokens([Frame(80, 40).encode([x, 0, x+30, 40]) for x in (0, 50)])
    tok.add_special_tokens({"eos_token": "<|im_end|>"})
    tok.add_special_tokens({"additional_special_tokens": ["<image>", "<|im_start|>"]})
    tok.chat_template = (
        "<|im_start|>user\n{{ messages[0]['content'] }}<|im_end|>\n<|im_start|>assistant\n"
        "{% if messages|length > 1 %}{{ messages[1]['content'] }}<|im_end|>\n{% endif %}"
    )
    stops = (tok.eos_token_id, tok.pad_token_id)
    monkeypatch.setitem(config.REFCOCO_STOPS, NAME, stops)
    monkeypatch.setattr(config, "QWEN4B_MARKER", tok.convert_tokens_to_ids("<image>"))
    monkeypatch.setattr(config, "QWEN4B_TEMPLATE_SHA256", hashlib.sha256(tok.chat_template.encode()).hexdigest())

    def load_tokenizer(name, **kwargs):
        assert name == NAME and kwargs["revision"] == QWEN4B_REVISION
        return tok

    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", load_tokenizer)
    cfg = Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=36, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, vocab_size=208, tie_word_embeddings=True,
                      eos_token_id=stops[0], pad_token_id=stops[1])
    reference = AutoModelForCausalLM.from_config(cfg).eval()
    reference.generation_config.eos_token_id = list(stops)
    reference.generation_config.do_sample = True
    folder = tmp_path/"tiny"
    reference.save_pretrained(folder)
    original = AutoModelForCausalLM.from_pretrained

    def load(name, **kwargs):
        assert name == NAME and kwargs.pop("revision") == QWEN4B_REVISION
        return original(folder, local_files_only=True, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(model, "_INSTRUCT_SHAPE", ("qwen3", 36, 32))
    return reference, tok


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_instruct_connectors(instruct, weights, connector):
    stock, tok = instruct
    cfg = build_config(llm_model_name=NAME, text_config=None, connector_type=connector,
                       lookwhere_checkpoint=weights[0], selection_mode="question_aware",
                       cross_attn_every_n_layers=4, softwhere_topk_patches=72)
    vlm = model.TextAwareForConditionalGeneration(cfg).eval()
    vlm.setup_tokenizer(tok)
    vlm.configure_trainable_parameters()
    assert cfg.llm_hidden_size == 32
    assert vlm.get_input_embeddings().weight is vlm.get_output_embeddings().weight
    assert not vlm.generation_config.do_sample
    ids = torch.tensor([[5, vlm.image_token_id, 7, 8, 0]])
    inputs = dict(input_ids=ids, attention_mask=ids.ne(0).long(), use_cache=False)
    image = dict(pixel_values=torch.randn(1, 3, 518, 518), question_mask=ids.eq(7))
    labels = torch.tensor([[-100, -100, -100, 8, -100]])
    wrapped = [i for i, layer in enumerate(vlm.language_model.model.layers) if isinstance(layer, FlamingoLayer)]
    if connector == "gated":
        assert wrapped == list(range(0, 36, 4))
        torch.testing.assert_close(vlm(**inputs, **image).logits, stock(**inputs).logits)
        with torch.no_grad():
            for block in vlm.xattn_blocks:
                block.attn_gate.fill_(.5)
    else:
        assert not wrapped
    output = vlm(**inputs, **image, labels=labels)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in vlm.language_model.parameters())
    assert vlm.resampler.question_projection.weight.grad.norm() > 0
    assert vlm.resampler.head.sr_refine[-1].weight.grad.norm() > 0
    media = output.image_hidden_states.detach()
    assert media.shape == (1, 72, 32)
    if connector == "mlp":
        text = stock.get_input_embeddings()(ids)
        expanded = torch.cat([text[:, :1], media, text[:, 2:]], dim=1)
        mask = torch.ones((1, 76), dtype=torch.long)
        mask[:, -1] = 0
        expected = stock(inputs_embeds=expanded, attention_mask=mask, position_ids=mask.cumsum(1)-1, use_cache=False)
        torch.testing.assert_close(output.logits, expected.logits)
    torch.testing.assert_close(vlm(**inputs, visual_tokens=media).logits, output.logits)
    assert not torch.equal(vlm(**inputs, visual_tokens=-media).logits, output.logits)
    generate = dict(input_ids=ids[:, :-1], attention_mask=inputs["attention_mask"][:, :-1],
                    visual_tokens=media, use_cache=False, do_sample=False, max_new_tokens=2)
    assert torch.equal(vlm.generate(**generate), vlm.generate(**generate))
    if connector == "gated":
        vlm(**inputs, visual_tokens=media)
        assert vlm._media_state is None
        with pytest.raises((ValueError, RuntimeError)):
            vlm(**inputs, visual_tokens=media, labels=labels[:, :-2])
        assert vlm._media_state is None
        assert all(layer.media is layer.media_valid is layer.text_time is layer.media_bias is None
                   for layer in vlm.language_model.model.layers if isinstance(layer, FlamingoLayer))


def test_instruct_resume(instruct, weights, prepared, tmp_path, monkeypatch):
    from argparse import Namespace
    from copy import deepcopy

    from textaware.refcoco import Alignment

    args = ["--data-dir", str(prepared), "--lookwhere-checkpoint", str(weights[0]), "--engineering",
            "--device", "cpu", "--llm", QWEN4B, "--arms", *"ABCDX", "--distill-steps", "2",
            "--max-steps", "2", "--seed", "42", "--num-workers", "0", "--batch-size", "1",
            "--grad-acc-steps", "1", "--wandb-mode", "disabled", "--max-seq-len", "128",
            "--xattn-heads", "2", "--xattn-head-dim", "8", "--cross-attn-every-n-layers", "1"]
    output = tmp_path/"stopped"
    run = [*args, "--output-dir", str(output)]
    boundaries = {}
    original = train._check_frozen

    def compare_restart(raw, optimizer):
        arm = raw.pilot["arm"]
        if optimizer.state and next(iter(optimizer.state.values()))["step"].item() == 1:
            boundary = (raw.state_dict(), optimizer.state_dict())
            if arm in boundaries:
                torch.testing.assert_close(boundary, boundaries.pop(arm), rtol=0, atol=0)
            else:
                boundaries[arm] = deepcopy(boundary)
        return original(raw, optimizer)

    monkeypatch.setattr(train, "_check_frozen", compare_restart)
    train.main([*run, "--stop-after-updates", "1"])
    assert set(boundaries) == set("ABCDX")
    folder = output/"seed-42"
    distillation = (folder/"distill.pt").stat().st_mtime_ns
    train.main(run)
    assert not boundaries
    assert (folder/"distill.pt").stat().st_mtime_ns == distillation
    request = Namespace(pilot=output, lookwhere_checkpoint=weights[0], cache_dir=None)
    for arm in "ABCDX":
        directory = folder/f"seed-42-{arm}"
        assert sorted(x.name for x in directory.glob("checkpoint*.pt")) == ["checkpoint_1.pt", "checkpoint_2.pt"]
        metrics = [json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
        assert [row["train/step"] for row in metrics] == [1, 2]
        assert all(math.isfinite(row["train/loss"]) and math.isfinite(row["train/grad_norm"])
                   and row["train/grad_norm"] > 0 for row in metrics)
        assert all(row["train/frozen_parameters_checked"] > 0 and row["train/parameter_delta_l2"] > 0
                   and row["probe/answer_head_grad"] > 0 for row in metrics)
        spec = checkpoint_spec(request, 42, arm, digest(weights[0]), update=2)
        model, processor = restore(spec, torch.device("cpu"))
        assert model.config.llm_revision == QWEN4B_REVISION
        assert processor.chat_options == {}
        assert bool(model.xattn_blocks) == (arm in "BD")
        example = Alignment(processor, prepared, 128, split="engineering")[0]
        prompt_length = int(example["labels"].eq(-100).sum())
        inputs = {k: example[k][None, :prompt_length] for k in ("input_ids", "attention_mask", "question_mask")}
        with torch.inference_mode():
            native = model(**inputs, pixel_values=example["pixel_values"][None], use_cache=False)
            replay = model(**inputs, visual_tokens=native.image_hidden_states, use_cache=False)
            torch.testing.assert_close(native.logits, replay.logits, rtol=0, atol=0)
        state = torch.load(spec[1], weights_only=True, map_location="cpu")
        for part in ("xattn_blocks", "resampler"):
            torch.testing.assert_close(getattr(model, part).state_dict(), state[part], rtol=0, atol=0)
        torch.save(dict(state, llm_revision="wrong"), spec[1])
        with pytest.raises(ValueError, match="revision"):
            restore(spec, torch.device("cpu"))
        state["schedule"]["tokenizer"]["revision"] = "wrong"
        torch.save(state, spec[1])
        with pytest.raises(ValueError, match="Mismatched RefCOCO"):
            restore(spec, torch.device("cpu"))
    with pytest.raises(ValueError, match="protocol changed"):
        train.main([*run, "--llm", "qwen3"])


def test_instruct_tokens(instruct, prepared, capsys):
    args = ["--data-dir", str(prepared), "--engineering", "--llm", QWEN4B]
    verify(args)
    result = json.loads(capsys.readouterr().out)
    assert result["donor_checks"] == 4 and result["tokenizer"] == QWEN4B_REVISION
    with pytest.raises(ValueError, match="exceeds"):
        verify([*args, "--max-seq-len", "3"])
    instruct[1].chat_template += "<think>"
    with pytest.raises(ValueError, match="chat template"):
        verify(args)


def test_answer_budget(instruct, prepared, monkeypatch):
    tok = instruct[1]
    tok.chat_template = tok.chat_template.replace("<|im_end|>\n{% endif %}", " x"*24+"<|im_end|>\n{% endif %}")
    monkeypatch.setattr(config, "QWEN4B_TEMPLATE_SHA256", hashlib.sha256(tok.chat_template.encode()).hexdigest())
    with pytest.raises(ValueError, match="generation budget"):
        verify(["--data-dir", str(prepared), "--engineering", "--llm", QWEN4B])


def test_instruct_resize(instruct, weights, monkeypatch):
    _, tok = instruct
    cfg = build_config(llm_model_name=NAME, text_config=None, lookwhere_checkpoint=weights[0])
    vlm = model.TextAwareForConditionalGeneration(cfg).eval()
    # Simulate an unpadded vocabulary with a new marker just beyond the existing rows.
    marker = len(tok)
    monkeypatch.setattr(config, "QWEN4B_MARKER", marker)
    cfg.image_token = "<fresh>"
    vlm.language_model.resize_token_embeddings(marker, mean_resizing=False)
    original = vlm.get_input_embeddings().weight.detach().clone()
    vlm.setup_tokenizer(tok)
    assert vlm.get_input_embeddings().weight is vlm.get_output_embeddings().weight
    assert vlm.get_input_embeddings().num_embeddings == marker + 1
    torch.testing.assert_close(vlm.get_input_embeddings().weight[marker], original.mean(0))


def test_mixed_report_rejected(prepared, tmp_path, weights, monkeypatch):
    from textaware import evaluate_refcoco as replay

    def spec(args, seed, arm, teacher, update):
        alias = "qwen3" if arm == "A" else QWEN4B
        cfg = config.TextAwareConfig(llm_model_name=LLM_NAMES[alias])
        return (cfg, None, {"selector_sha256": "shared"}, update,
                dict(dataset="refcoco", manifest=digest(prepared/"audit.json"), engineering=True))

    monkeypatch.setattr(replay, "checkpoint_spec", spec)
    monkeypatch.setattr(replay, "restore", lambda *_: pytest.fail("restored a mixed report"))
    with pytest.raises(ValueError, match="Incompatible training protocols"):
        replay.main(["--data-dir", str(prepared), "--pilot", "unused", "--lookwhere-checkpoint", str(weights[0]),
                     "--device", "cpu", "--update", "2", "--arms", *"ABCDX", "--seeds", "42",
                     "--split", "engineering", "--limit", "1", "--output", str(tmp_path/"report")])


def test_engineering_thinking_tag():
    from types import SimpleNamespace

    from textaware.evaluate_refcoco import decode
    from textaware.refcoco import Frame

    model = SimpleNamespace(generate=lambda **kw: torch.tensor([[4, 5, 6]]))
    tok = SimpleNamespace(decode=lambda ids, skip_special_tokens: "" if skip_special_tokens else "<think>")
    args = (model, tok, {"input_ids": torch.tensor([[4]])}, None, Frame(80, 40), [0, 0, 30, 40])
    assert "thinking_tag" not in decode(*args)
    result = decode(*args, track_thinking=True)
    assert result["thinking_tag"] and not result["valid"] and not result["at_limit"]


def test_pinned_identity():
    assert config.REFCOCO_LLMS == ("qwen3", QWEN4B, config.NEMOTRON)
    assert NAME == "Qwen/Qwen3-4B-Instruct-2507"
    assert config.REFCOCO_STOPS[NAME] == config.REFCOCO_STOPS[LLM_NAMES["qwen3"]] == (151645, 151643)
    with pytest.raises(ValueError, match="revision"):
        config.TextAwareConfig(llm_model_name=NAME, llm_revision=config.QWEN3_REVISION)
    with pytest.raises(SystemExit):
        train.parse_args(["--dataset", "llava-pretrain", "--data-dir", "unused", "--llm", QWEN4B])
    for source, target in (("qwen3", QWEN4B), (QWEN4B, "qwen3")):
        raw = type("Decoder", (), {"config": config.TextAwareConfig(llm_model_name=LLM_NAMES[target])})()
        with pytest.raises(ValueError, match="revision"):
            train.load_trainable(raw, dict(llm_model_name=LLM_NAMES[source],
                                           llm_revision=config.REFCOCO_REVISIONS[LLM_NAMES[source]]))


def test_readme_smoke_schedule(tmp_path):
    readme = (Path(__file__).resolve().parents[1]/"README.md").read_text()
    block = readme.split("#### Bounded two-backbone smoke test — Qwen3-4B on CPU")[1].split("```bash")[1].split("```")[0]
    stubs = r"""
make() { printf 'make'; printf '\t%s' "$@"; printf '\n'; }
uv() { printf 'uv'; printf '\t%s' "$@"; printf '\n'; }
"""
    log = subprocess.check_output(["/bin/bash", "-c", stubs + block], text=True, cwd=tmp_path, env={"PATH": ""})
    commands = [line.split("\t") for line in log.splitlines()]
    assert commands.pop(0) == ["make", "prepare-refcoco", "REFCOCO_FLAGS=--download --engineering-only"]
    root = tmp_path/"personal"
    directory = str(root/"refcoco-engineering-qwen3-4b-2507")
    common = ["--data-dir", directory, "--lookwhere-checkpoint", "lookwhere/lookwhere_dinov2.pt",
              "--device", "cpu", "--arms", *"ABCDX"]
    prefix = ["uv", "run", "--no-sync", "python", "-m"]
    for alias in ("qwen3", QWEN4B):
        out = str(root/"textaware/qwen3-4b-2507-smoke"/alias)
        args = [*common, "--llm", alias, "--engineering", "--output-dir", out, "--seed", "42",
                "--distill-steps", "2", "--max-steps", "2", "--batch-size", "1", "--grad-acc-steps", "1",
                "--num-workers", "0", "--wandb-mode", "disabled", "--max-seq-len", "128"]
        assert train.parse_args(args).fixed_padding
        assert commands.pop(0) == [*prefix, "tools.verify_refcoco_tokens", "--data-dir", directory,
                                   "--engineering", "--llm", alias]
        assert commands.pop(0) == [*prefix, "textaware.train", *args, "--stop-after-updates", "1"]
        assert commands.pop(0) == [*prefix, "textaware.train", *args]
        assert commands.pop(0) == [*prefix, "textaware.evaluate_refcoco", *common, "--pilot", out,
                                   "--output", out+"-report", "--seeds", "42", "--update", "2",
                                   "--split", "engineering", "--limit", "1"]
    assert not commands


def test_bounded_engineering_backbones_do_not_share_checkpoint_contracts():
    q = config.TextAwareConfig(llm_model_name=NAME)
    nano = config.TextAwareConfig(llm_model_name=LLM_NAMES[config.NEMOTRON])
    assert config.decoder_identity(config.TextAwareConfig()) == {}
    assert "trainable_precision" not in config.decoder_identity(q)
    assert config.decoder_identity(nano)["trainable_precision"] == "fp32"
    assert config.decoder_identity(q)["tokenizer"]["image_token_id"] != config.decoder_identity(nano)["tokenizer"]["image_token_id"]
    for source, target in [(nano, q), (q, nano)]:
        model = type("Decoder", (), {"config": target})()
        with pytest.raises(ValueError, match="revision"):
            train.load_trainable(model, dict(llm_model_name=source.llm_model_name,
                llm_revision=source.llm_revision, trainable_precision="fp32"))


def test_4b_rejects_unbounded_or_incomplete_training(monkeypatch):
    cmd = ["--llm", QWEN4B, "--data-dir", "unused", "--lookwhere-checkpoint", "unused",
           "--batch-size", "1", "--grad-acc-steps", "1", "--distill-steps", "2",
           "--max-steps", "2", "--seed", "42", "--engineering", "--arms", *"ABCDX"]
    for missing in ("X", "--engineering"):
        with pytest.raises(SystemExit):
            train.parse_args([s for s in cmd if s != missing])
    for override in (["--max-steps", "3"], ["--seed", "43"], ["--distill-steps", "3"]):
        with pytest.raises(SystemExit):
            train.parse_args(cmd + override)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(SystemExit):
        train.parse_args(cmd)
