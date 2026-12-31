import hashlib
import json

import pytest
import torch

pytest.importorskip("transformers")
from transformers import NemotronHConfig, NemotronHForCausalLM

from test_ablation_features import weights
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_refcoco import prepared, tokenizer
from textaware import config, data, train
from textaware.config import LLM_NAMES, NEMOTRON, NEMOTRON_REVISION, REFCOCO_STOPS
from textaware.evaluate import checkpoint_spec, restore
from textaware.model import TextAwareForConditionalGeneration


def tiny_text():
    return NemotronHConfig(
        hidden_size=32, intermediate_size=48, layers_block_type=["linear_attention", "moe", "full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=208,
        mamba_num_heads=4, mamba_head_dim=8, n_groups=2, ssm_state_size=8, chunk_size=16,
        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=32, eos_token_id=2, pad_token_id=0,
    )


@pytest.fixture
def local_model(tmp_path, monkeypatch):
    cfg = tiny_text()
    monkeypatch.setattr(config, "NEMOTRON_DTYPE", torch.float32)
    monkeypatch.setattr(config, "NEMOTRON_WIDTH", cfg.hidden_size)
    monkeypatch.setattr(config, "NEMOTRON_LAYERS", cfg.layer_types)
    reference = NemotronHForCausalLM(cfg).eval()
    reference.generation_config.eos_token_id = [2, 3]
    monkeypatch.setitem(REFCOCO_STOPS, LLM_NAMES[NEMOTRON], (2, 3))
    folder = tmp_path/"tiny"
    reference.save_pretrained(folder)
    original = NemotronHForCausalLM.from_pretrained

    def load(name, **kwargs):
        assert name == LLM_NAMES[NEMOTRON] and kwargs.pop("revision") == NEMOTRON_REVISION
        return original(folder, local_files_only=True, **kwargs)

    monkeypatch.setattr(NemotronHForCausalLM, "from_pretrained", load)
    return reference


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_hybrid_decoder(local_model, weights, connector):
    cfg = build_config(llm_model_name=LLM_NAMES[NEMOTRON], text_config=None, connector_type=connector,
                       lookwhere_checkpoint=weights[0], selection_mode="question_aware",
                       cross_attn_every_n_layers=1, softwhere_topk_patches=72)
    model = TextAwareForConditionalGeneration(cfg).eval()
    trainable = model.configure_trainable_parameters()
    assert cfg.llm_hidden_size == 32 and cfg.text_config["model_type"] == "nemotron_h"
    assert not hasattr(model.language_model.model, "visual")
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    ids = torch.tensor([[5, IMAGE_TOKEN_ID, 7, 8, 0]])
    mask = ids.ne(0).long()
    inputs = dict(input_ids=ids, attention_mask=mask, use_cache=False)
    reference = local_model(**inputs).logits
    pixels = torch.randn(1, 3, 518, 518)
    image = dict(pixel_values=pixels, question_mask=ids.eq(7))
    labels = torch.tensor([[-100, -100, -100, 8, -100]])
    if connector == "gated":
        assert model.xattn_layer_indices == [0, 1, 2]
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
    unpadded = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], visual_tokens=media,
                     labels=labels[:, :-1], use_cache=False)
    left = model(input_ids=ids.roll(1, 1), attention_mask=mask.roll(1, 1), visual_tokens=media,
                 labels=labels.roll(1, 1), use_cache=False)
    torch.testing.assert_close(unpadded.logits, replay.logits[:, :-1])
    torch.testing.assert_close(unpadded.logits, left.logits[:, 1:])
    torch.testing.assert_close(unpadded.loss, left.loss)
    torch.testing.assert_close(unpadded.loss, output.loss)
    assert replay.cache is None and model._media_state is None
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

    tok = tokenizer(vocab_size=208)
    tok.eos_token = "assistant"
    monkeypatch.setattr(config, "NEMOTRON_MARKER", tok.convert_tokens_to_ids("<image>"))
    monkeypatch.setattr(config, "NEMOTRON_TEMPLATE_SHA256", hashlib.sha256(tok.chat_template.encode()).hexdigest())
    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    args = ["--data-dir", str(prepared), "--lookwhere-checkpoint", str(weights[0]), "--engineering",
            "--device", "cpu", "--llm", NEMOTRON, "--arms", *"ABCDX", "--distill-steps", "2",
            "--max-steps", "2", "--seed", "42", "--num-workers", "0", "--batch-size", "1",
            "--grad-acc-steps", "1", "--wandb-mode", "disabled", "--max-seq-len", "128",
            "--xattn-heads", "2", "--xattn-head-dim", "8", "--cross-attn-every-n-layers", "1"]
    output = tmp_path/"stopped"
    run = [*args, "--output-dir", str(output)]
    with pytest.raises(ValueError, match="stop-after-updates"):
        train.main(run)
    consumed = {arm: [] for arm in "ABCDX"}
    original_item = Alignment.__getitem__

    def track_sample(dataset, index):
        if dataset.arm:
            assert index == train.epoch_indices(len(dataset), 0, 0, 1, 42)[len(consumed[dataset.arm])]
            consumed[dataset.arm].append(index)
        return original_item(dataset, index)

    monkeypatch.setattr(Alignment, "__getitem__", track_sample)
    boundaries = {}
    uninterrupted = {}
    original = train._check_frozen
    schedules = {}
    build_scheduler = train.build_lr_scheduler

    def remember_scheduler(optimizer, *args):
        schedules[optimizer] = build_scheduler(optimizer, *args)
        return schedules[optimizer]

    monkeypatch.setattr(train, "build_lr_scheduler", remember_scheduler)

    def compare_restart(raw, optimizer):
        arm = raw.pilot["arm"]
        if optimizer.state and next(iter(optimizer.state.values()))["step"].item() == 1:
            boundary = (raw.state_dict(), optimizer.state_dict())
            if arm in boundaries:
                torch.testing.assert_close(boundary, boundaries.pop(arm), rtol=0, atol=0)
                optimizer.register_step_pre_hook(lambda opt, a, kw: compare_step(opt, uninterrupted[arm]))
            else:
                boundaries[arm] = deepcopy(boundary)
                uninterrupted[arm] = optimizer
                assert all(p.dtype == torch.float32 for p in optimizer.param_groups[0]["params"])
        elif optimizer.state:
            expected = uninterrupted.pop(arm)
            torch.testing.assert_close(optimizer.state_dict(), expected.state_dict(), rtol=0, atol=0)
            for a, b in zip(optimizer.param_groups[0]["params"], expected.param_groups[0]["params"], strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        return original(raw, optimizer)

    monkeypatch.setattr(train, "_check_frozen", compare_restart)
    train.main([*run, "--stop-after-updates", "1"])
    assert set(boundaries) == set("ABCDX")
    folder = output/"seed-42"
    distillation = (folder/"distill.pt").stat().st_mtime_ns
    # Apply the exact same second gradient to the original, uninterrupted
    # AdamW state as an oracle. No extra data, forward or training step.
    def compare_step(optimizer, reference):
        for p, q in zip(optimizer.param_groups[0]["params"], reference.param_groups[0]["params"], strict=True):
            q.grad = p.grad
        reference.step()
        schedules[reference].step()

    train.main(run)
    assert not boundaries and not uninterrupted
    assert all(len(indices) == 2 for indices in consumed.values())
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
        assert model.config.llm_revision == NEMOTRON_REVISION
        assert processor.chat_options == {"enable_thinking": False}
        assert model.get_input_embeddings().num_embeddings == 209
        assert not model.get_input_embeddings().weight.requires_grad
        torch.testing.assert_close(model.get_input_embeddings().weight[:-1], local_model.get_input_embeddings().weight)
        torch.testing.assert_close(model.get_output_embeddings().weight, local_model.get_output_embeddings().weight)
        assert model.generate(input_ids=torch.tensor([[5, 8]]), max_new_tokens=1).shape == (1, 3)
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
        if arm == "B":
            for key in ("code_revision", "gated_layout", "trainable_precision", "connector", "audit", "head"):
                altered = {**state["schedule"], key: "wrong"}
                torch.save(dict(state, schedule=altered), spec[1])
                with pytest.raises(ValueError, match="Mismatched RefCOCO"):
                    restore(spec, torch.device("cpu"))
            with pytest.raises(ValueError, match="precision"):
                train.load_trainable(model, {k: v for k, v in state.items() if k != "trainable_precision"})
        state["schedule"]["tokenizer"]["revision"] = "wrong"
        torch.save(state, spec[1])
        with pytest.raises(ValueError, match="Mismatched RefCOCO"):
            restore(spec, torch.device("cpu"))
    with pytest.raises(ValueError, match="protocol changed"):
        train.main([*run, "--llm", "qwen3"])


def test_backbone_restrictions():
    args = ["--data-dir", "unused", "--lookwhere-checkpoint", "lookwhere_dinov2.pt"]
    assert train.parse_args(args).llm == "qwen3"
    for extra in [["--llm", "global"], ["--llm", NEMOTRON, "--dataset", "llava-pretrain"]]:
        with pytest.raises(SystemExit):
            train.parse_args(args + extra)


def test_retired_backbone(capsys):
    with pytest.raises(SystemExit):
        train.parse_args(["--data-dir", "unused", "--llm", "qwen35-2b"])
    assert "Unsupported backbone" in capsys.readouterr().err
    with pytest.raises(ValueError, match="Unsupported backbone"):
        build_config(llm_model_name="Qwen/Qwen3.5-2B")
    with pytest.raises(ValueError, match="Unsupported backbone"):
        build_config(text_config={"model_type": "qwen3_5_text"})
    with pytest.raises(ValueError, match="Unsupported backbone"):
        train.load_trainable(object(), {"llm_model_name": "Qwen/Qwen3.5-2B"})


def test_reject_wrong_dtype_before_loading():
    with pytest.raises(ValueError, match="BF16"):
        TextAwareForConditionalGeneration(build_config(llm_model_name=LLM_NAMES[NEMOTRON], text_config=None))


def test_readme_smoke_schedule():
    import shlex
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1]/"README.md").read_text()
    block = readme.split("#### Bounded two-backbone smoke test — Nemotron BF16 on CUDA")[1].split("```bash")[1].split("```")[0]
    assert 'make prepare-refcoco REFCOCO_FLAGS="--download --engineering-only"' in block
    assert "for llm in qwen3 nemotron3-nano-30b-a3b-bf16; do" in block
    common = shlex.split(block.split("common=(")[1].split(")")[0])
    flags = shlex.split(block.split("train=(")[1].split(")")[0])
    assert flags[0] == "${common[@]}"
    for llm in ("qwen3", NEMOTRON):
        argv = common + [llm if x == "$llm" else x for x in flags[1:]]
        opts = train.parse_args(argv)
        assert opts.engineering and opts.llm == llm and opts.arms == list("ABCDX")
        assert (opts.distill_steps, opts.max_steps, opts.batch_size, opts.grad_acc_steps) == (2, 2, 1, 1)
        assert opts.seed == 42 and opts.max_seq_len == 128 and opts.device == "cuda"
    for missing in ("--engineering", "X"):
        with pytest.raises(SystemExit):
            train.parse_args([value for value in argv if value != missing])
    for key, value in (("--max-steps", "0"), ("--distill-steps", "3"), ("--seed", "43"), ("--batch-size", "2")):
        with pytest.raises(SystemExit):
            train.parse_args([*argv, key, value])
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
    monkeypatch.setattr(config, "NEMOTRON_MARKER", tok.convert_tokens_to_ids("<image>"))
    monkeypatch.setattr(data.AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    with pytest.raises(ValueError, match="chat template"):
        main(["--data-dir", "unused", "--engineering", "--llm", NEMOTRON])
