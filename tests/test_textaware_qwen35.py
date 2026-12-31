import hashlib
import json

import pytest
import torch

pytest.importorskip("transformers")
from transformers import Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig

from test_ablation_features import weights
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_refcoco import prepared, tokenizer
from textaware import config, data, train
from textaware.config import LLM_NAMES, QWEN35, QWEN35_REVISION, QWEN_STOPS
from textaware.evaluate import checkpoint_spec, restore
from textaware.model import TextAwareForConditionalGeneration


def tiny_text():
    return Qwen3_5TextConfig(
        hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=208,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        layer_types=["linear_attention", "full_attention"], tie_word_embeddings=True,
        eos_token_id=2, pad_token_id=0,
        rope_parameters=dict(rope_type="default", rope_theta=10000., partial_rotary_factor=1.,
                             mrope_section=[2, 3, 3], mrope_interleaved=True),
    )


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    config = Qwen3_5Config(text_config=tiny_text().to_dict(), tie_word_embeddings=True,
                           vision_config=dict(depth=1, hidden_size=32, num_heads=2,
                                              intermediate_size=64, out_hidden_size=32))
    reference = Qwen3_5ForConditionalGeneration(config).eval()
    folder = tmp_path/"tiny"
    reference.save_pretrained(folder)
    original = Qwen3_5ForCausalLM.from_pretrained

    def load(name, **kwargs):
        assert name == LLM_NAMES[QWEN35] and kwargs.pop("revision") == QWEN35_REVISION
        return original(folder, local_files_only=True, **kwargs)

    monkeypatch.setattr(Qwen3_5ForCausalLM, "from_pretrained", load)
    return reference


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_hybrid_decoder(local_model, weights, connector):
    cfg = build_config(llm_model_name=LLM_NAMES[QWEN35], text_config=None, connector_type=connector,
                       lookwhere_checkpoint=weights[0], selection_mode="question_aware",
                       cross_attn_every_n_layers=1, softwhere_topk_patches=72)
    model = TextAwareForConditionalGeneration(cfg).eval()
    trainable = model.configure_trainable_parameters()
    assert cfg.llm_hidden_size == 32 and cfg.text_config["model_type"] == "qwen3_5_text"
    assert not hasattr(model.language_model.model, "visual")
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 0]])
    mask = ids.ne(0).long()
    inputs = dict(input_ids=ids, attention_mask=mask, use_cache=False)
    reference = local_model.lm_head(local_model.model.language_model(**inputs).last_hidden_state)
    pixels = torch.randn(1, 3, 518, 518)
    image = dict(pixel_values=pixels, question_mask=ids.eq(7))
    labels = torch.tensor([[-100, -100, -100, 8, -100]])
    if connector == "gated":
        assert model.xattn_layer_indices == [0, 1]
        zero = model(**inputs, **image, labels=labels)
        torch.testing.assert_close(zero.logits, reference)
        zero.loss.backward()
        assert all(b.attn_gate.grad.abs().item() > 0 for b in model.xattn_blocks)
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for block in model.xattn_blocks:
                block.attn_gate.fill_(0.5)
    else:
        torch.testing.assert_close(model(input_ids=ids[:, :1], use_cache=False).logits, reference[:, :1])
    model.train()
    model.language_model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    output = model(**inputs, **image, labels=labels)
    assert output.logits.size(1) == (76 if connector == "mlp" else 5)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert all(p.grad is None and not p.requires_grad for p in model.language_model.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert model.resampler.question_projection.weight.grad.norm() > 0
    assert model.resampler.head.sr_refine[-1].weight.grad.norm() > 0
    media = output.image_hidden_states.detach()
    model.eval()
    replay = model(**inputs, visual_tokens=media)
    torch.testing.assert_close(replay.logits, output.logits)
    assert not torch.equal(model(**inputs, visual_tokens=-media).logits, replay.logits)
    generate = dict(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False,
                    visual_tokens=media, max_new_tokens=2, do_sample=False)
    assert torch.equal(model.generate(**generate), model.generate(**generate))
    if connector == "gated":
        with pytest.raises((ValueError, RuntimeError)):
            model(**inputs, visual_tokens=media, labels=labels[:, :-2])
        assert all(layer.media is None for layer in model.language_model.model.layers)
        assert model._media_state is None


def test_hybrid_resume(local_model, weights, prepared, tmp_path, monkeypatch):
    from argparse import Namespace
    from copy import deepcopy

    from textaware.pilot import digest
    from textaware.refcoco import Alignment

    tok = tokenizer()
    tok.eos_token = "assistant"
    monkeypatch.setitem(QWEN_STOPS, LLM_NAMES[QWEN35], (tok.eos_token_id, tok.pad_token_id))
    monkeypatch.setattr(config, "QWEN35_MARKER", tok.convert_tokens_to_ids("<image>"))
    monkeypatch.setattr(config, "QWEN35_TEMPLATE_SHA256", hashlib.sha256(tok.chat_template.encode()).hexdigest())
    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    args = ["--data-dir", str(prepared), "--lookwhere-checkpoint", str(weights[0]), "--engineering",
            "--device", "cpu", "--llm", QWEN35, "--arms", *"ABCDX", "--distill-steps", "2",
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
        assert all(row["train/frozen_parameters_checked"] > 0 and row["train/parameter_delta_l2"] > 0
                   and row["probe/answer_head_grad"] > 0 for row in metrics)
        spec = checkpoint_spec(request, 42, arm, digest(weights[0]), update=2)
        model, processor = restore(spec, torch.device("cpu"))
        assert model.config.llm_revision == QWEN35_REVISION
        assert processor.chat_options == {"enable_thinking": False}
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


def test_qwen35_restrictions():
    args = ["--data-dir", "unused", "--lookwhere-checkpoint", "lookwhere_dinov2.pt"]
    assert train.parse_args(args).llm == "qwen3"
    for extra in [["--llm", "global"], ["--llm", QWEN35, "--dataset", "llava-pretrain"]]:
        with pytest.raises(SystemExit):
            train.parse_args(args + extra)


def test_readme_smoke_schedule():
    import shlex
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1]/"README.md").read_text()
    block = readme.split("#### Bounded two-backbone smoke test")[1].split("```bash")[1].split("```")[0]
    assert 'make prepare-refcoco REFCOCO_FLAGS="--download --engineering-only"' in block
    assert "for llm in qwen3 qwen35-2b; do" in block
    common = shlex.split(block.split("common=(")[1].split(")")[0])
    flags = shlex.split(block.split("train=(")[1].split(")")[0])
    assert flags[0] == "${common[@]}"
    for llm in ("qwen3", QWEN35):
        argv = common + [llm if x == "$llm" else x for x in flags[1:]]
        opts = train.parse_args(argv)
        assert opts.engineering and opts.llm == llm and opts.arms == list("ABCDX")
        assert (opts.distill_steps, opts.max_steps, opts.batch_size, opts.grad_acc_steps) == (2, 2, 1, 1)
        assert opts.seed == 42 and opts.max_seq_len == 128 and opts.device == "cpu"
    commands = [shlex.split(line)[5:] for line in block.replace("\\\n", " ").splitlines()
                if line.strip().startswith("uv run --no-sync python -m ")]
    assert commands == [
        ["tools.verify_refcoco_tokens", "--data-dir", "$REFCOCO_DIR", "--engineering", "--llm", "$llm"],
        ["textaware.train", "${train[@]}", "--stop-after-updates", "1"],
        ["textaware.train", "${train[@]}"],
        ["textaware.evaluate_refcoco", "${common[@]}", "--pilot", "$out", "--output", "$out-report",
         "--seeds", "42", "--update", "2", "--split", "engineering", "--limit", "1"],
    ]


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


def test_token_verifier_rejects_unpinned_template(monkeypatch):
    from tools.verify_refcoco_tokens import main

    tok = tokenizer()
    monkeypatch.setattr(config, "QWEN35_MARKER", tok.convert_tokens_to_ids("<image>"))
    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    with pytest.raises(ValueError, match="chat template"):
        main(["--data-dir", "unused", "--engineering", "--llm", QWEN35])
