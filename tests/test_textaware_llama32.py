"""Offline, tiny Llama checkpoints and synthetic engineering photos only."""

import hashlib
import json
import math
from argparse import Namespace
from copy import deepcopy

import pytest
import torch

pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LlamaConfig,
                          LlamaForCausalLM, PreTrainedTokenizerFast)

from test_ablation_features import weights  # noqa: F401
from test_textaware_model import build_config
from test_textaware_refcoco import sources
from tools.prepare_refcoco import prepare
from textaware import config, train
from textaware.config import LLAMA32, LLAMA32_REVISION, LLM_NAMES, TextAwareConfig, decoder_identity
from textaware.data import FlamingoProcessor
from textaware.evaluate import checkpoint_spec, restore
from textaware.evaluate_refcoco import main as replay
from textaware.flamingo import FlamingoLayer
from textaware.model import TextAwareForConditionalGeneration
from textaware.refcoco import digest
from tools.verify_refcoco_tokens import main as verify

NAME = LLM_NAMES[LLAMA32]


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path/"engineering"
    prepare(*sources(tmp_path), tmp_path, root, engineering=1, smoke=True)
    return root


@pytest.fixture
def local_llama(tmp_path, monkeypatch):
    torch.manual_seed(42)
    vocab = ["<|finetune_right_pad_id|>", "[UNK]", "user", "assistant", "red", "bus", "blue", "car",
             "[000,249,375,748]", "[624,249,999,748]", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "<s>"]
    backend = Tokenizer(models.WordLevel({v: i for i, v in enumerate(vocab)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", eos_token="<|eot_id|>",
                                 bos_token="<s>", extra_special_tokens=[vocab[i] for i in (0, 11, 12)])
    tok.chat_template = ("{{ bos_token }} {{ date_string }} user {{ messages[0]['content'] }}<|eot_id|> assistant "
                         "{% if messages|length > 1 %}{{ messages[1]['content'] }}<|eot_id|>{% endif %}")
    monkeypatch.setattr(config, "LLAMA32_TEMPLATE_SHA256", hashlib.sha256(tok.chat_template.encode()).hexdigest())
    cfg = LlamaConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
                      num_key_value_heads=2, vocab_size=len(tok), tie_word_embeddings=True,
                      eos_token_id=[11, 12, 10], bos_token_id=13)
    reference = LlamaForCausalLM(cfg).eval()
    reference.generation_config.do_sample = True
    folder = tmp_path/"tiny"
    reference.save_pretrained(folder)
    tok.save_pretrained(folder)

    def redirect(loader):
        def load(name, **kwargs):
            if str(name) == str(folder):
                return loader(name, **kwargs)
            assert name == NAME and kwargs.pop("revision") == LLAMA32_REVISION
            return loader(folder, local_files_only=True, **kwargs)
        return load

    for cls in (AutoTokenizer, AutoModelForCausalLM, GenerationConfig):
        monkeypatch.setattr(cls, "from_pretrained", redirect(cls.from_pretrained))
    return reference


def test_tokens(local_llama, prepared, capsys):
    args = ["--data-dir", str(prepared), "--engineering", "--llm", LLAMA32]
    verify(args)
    record = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert record["stop_ids"] == [11, 12, 10] and record["pad"] == 0 and record["marker"] == 14
    assert record["max_length"] <= 128 and record["max_answer_length"] == 2
    with pytest.raises(ValueError, match="exceeds"):
        verify([*args, "--max-seq-len", "4"])
    cfg = TextAwareConfig(llm_model_name=NAME, lookwhere_checkpoint="lookwhere_dinov2.pt")
    tok = AutoTokenizer.from_pretrained(NAME, revision=LLAMA32_REVISION)
    tokens = decoder_identity(cfg, tok)["tokenizer"]
    assert tokens["template_sha256"] == hashlib.sha256(tok.chat_template.encode()).hexdigest()
    assert tokens["eot_token_id"] == tokens["eos_token_id"] == 10
    assert set((0, 10, 11, 12, 13, 14)) <= set(tok.all_special_ids)
    with pytest.raises(ValueError, match="end-of-turn"):
        decoder_identity(cfg, tok, GenerationConfig(eos_token_id=[11, 12]))
    tok.chat_template += " "
    with pytest.raises(ValueError, match="template"):
        decoder_identity(cfg, tok)
    with pytest.raises(SystemExit):
        train.parse_args(["--llm", LLAMA32, "--data-dir", "unused", "--dataset", "llava-pretrain"])


def test_pretrained_identity(local_llama, monkeypatch):
    with pytest.raises(ValueError, match="revision"):
        TextAwareConfig(llm_model_name=NAME, llm_revision="main")
    cfg = build_config(llm_model_name=NAME, text_config=None)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **kw: (local_llama, {"missing_keys": ["lm_head.weight"]}))
    with pytest.raises(ValueError, match="complete pretrained"):
        TextAwareForConditionalGeneration(cfg)
    monkeypatch.setattr(local_llama.config, "model_type", "other")
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: (local_llama, {}))
    with pytest.raises(ValueError, match="complete pretrained"):
        TextAwareForConditionalGeneration(cfg)


@pytest.mark.parametrize("connector", ["mlp", "gated"])
def test_connectors(local_llama, weights, connector):
    cfg = build_config(llm_model_name=NAME, text_config=None, connector_type=connector,
                       lookwhere_checkpoint=weights[0], selection_mode="question_aware",
                       cross_attn_every_n_layers=2, softwhere_topk_patches=72)
    model = TextAwareForConditionalGeneration(cfg).eval()
    processor = FlamingoProcessor(cfg)
    model.setup_tokenizer(processor.tokenizer)
    assert "enable_thinking" not in processor.chat_options
    assert model.image_token_id == 14 and cfg.llm_hidden_size == 32
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert all(not p.requires_grad for p in model.language_model.parameters())
    assert not model.generation_config.do_sample and model.generation_config.eos_token_id == [11, 12, 10]
    reference = local_llama
    reference.resize_token_embeddings(15, mean_resizing=False)
    with torch.no_grad():
        embed = reference.get_input_embeddings().weight
        embed[-1].copy_(embed[:-1].mean(0))
    params = model.configure_trainable_parameters()
    ids = torch.tensor([[0, 13, 14, 4, 5, 8, 0]])
    mask = ids.ne(0).long()
    inputs = dict(input_ids=ids, attention_mask=mask, use_cache=False)
    image = dict(pixel_values=torch.randn(1, 3, 518, 518), question_mask=ids.eq(4) | ids.eq(5))
    labels = ids.masked_fill(ids.ne(8), -100)
    native = model(**inputs, **image, labels=labels)
    media = native.image_hidden_states.detach()
    if connector == "gated":
        assert model.xattn_layer_indices == [0, 2]
        torch.testing.assert_close(native.logits, reference(**inputs).logits)
        native.loss.backward()
        for block in model.xattn_blocks:
            assert block.attn_gate.grad.abs().item() > 0
            with torch.no_grad():
                block.attn_gate.fill_(0.5)
        model.zero_grad(set_to_none=True)
    else:
        text = reference.get_input_embeddings()(ids)
        expanded = torch.cat([text[:, :2], media, text[:, 3:]], dim=1)
        attn = torch.ones(1, 78, dtype=torch.long)
        attn[:, [0, -1]] = 0
        expected = reference(inputs_embeds=expanded, attention_mask=attn, use_cache=False,
                             position_ids=(attn.cumsum(1)-1).clamp_min(0))
        torch.testing.assert_close(native.logits, expected.logits)
    result = model(**inputs, **image, labels=labels)
    result.loss.backward()
    assert torch.isfinite(result.loss)
    assert all(p.grad is None and not p.requires_grad for p in model.language_model.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert model.resampler.question_projection.weight.grad.norm() > 0
    torch.testing.assert_close(model(**inputs, visual_tokens=media).logits, result.logits)
    assert not torch.equal(result.logits, model(**inputs, visual_tokens=-media).logits)
    options = dict(input_ids=ids[:, 1:5], attention_mask=mask[:, 1:5], visual_tokens=media,
                   max_new_tokens=3, do_sample=False, use_cache=False)
    assert torch.equal(model.generate(**options), model.generate(**options))

    def fail(module, args):
        if connector == "gated":
            assert module.model.layers[0].media is not None
        raise RuntimeError("Injected decoder failure")

    with model.language_model.register_forward_pre_hook(fail), pytest.raises(RuntimeError, match="Injected"):
        model(**inputs, visual_tokens=media)
    assert model._media_state is None
    assert all(layer.media is None for layer in model.language_model.model.layers if isinstance(layer, FlamingoLayer))


def test_stop_resume_and_report(local_llama, prepared, weights, tmp_path, monkeypatch):
    common = ["--data-dir", str(prepared), "--lookwhere-checkpoint", str(weights[0]), "--device", "cpu",
              "--arms", *"ABCDX"]
    output = tmp_path/"pilot"
    run = [*common, "--output-dir", str(output), "--llm", LLAMA32, "--engineering", "--seed", "42",
           "--distill-steps", "2", "--max-steps", "2", "--batch-size", "1", "--grad-acc-steps", "1",
           "--num-workers", "0", "--wandb-mode", "disabled", "--max-seq-len", "128",
           "--xattn-heads", "2", "--xattn-head-dim", "8", "--cross-attn-every-n-layers", "2"]
    original = train._check_frozen
    boundaries = {}

    def check_boundary(raw, optimizer):
        if optimizer.state and next(iter(optimizer.state.values()))["step"].item() == 1:
            arm = raw.pilot["arm"]
            snapshot = raw.state_dict(), optimizer.state_dict()
            if arm in boundaries:
                torch.testing.assert_close(boundaries.pop(arm), snapshot, rtol=0, atol=0)
            else:
                boundaries[arm] = deepcopy(snapshot)
        return original(raw, optimizer)

    monkeypatch.setattr(train, "_check_frozen", check_boundary)
    train.main([*run, "--stop-after-updates", "1"])
    assert set(boundaries) == set("ABCDX")
    folder = output/"seed-42"
    mtime = (folder/"distill.pt").stat().st_mtime_ns
    train.main(run)
    assert not boundaries and (folder/"distill.pt").stat().st_mtime_ns == mtime
    for arm in "ABCDX":
        directory = folder/f"seed-42-{arm}"
        assert sorted(x.name for x in directory.glob("checkpoint*.pt")) == ["checkpoint_1.pt", "checkpoint_2.pt"]
        logs = [json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
        assert [row["train/step"] for row in logs] == [1, 2]
        for row in logs:
            assert math.isfinite(row["train/loss"]) and math.isfinite(row["train/grad_norm"])
            assert row["train/frozen_parameters_checked"] > 0 and row["train/parameter_delta_l2"] > 0
            assert row["probe/answer_head_grad"] > 0
    report_dir = tmp_path/"report"
    replay([*common, "--pilot", str(output), "--output", str(report_dir), "--seeds", "42",
            "--update", "2", "--split", "engineering", "--limit", "1"])
    report = json.loads((report_dir/"report.json").read_text())
    assert report["llm_model_name"] == NAME and report["llm_revision"] == LLAMA32_REVISION
    assert report["tokenizer"]["stop_ids"] == [11, 12, 10] and report["images"] == 1
    for arm in "ABCDX":
        assert report["connectors"][arm] == ("gated" if arm in "BD" else "mlp")
        means = report["means"][f"42-{arm}"]
        assert 0 < means["matched/generated_tokens"] <= 24
        assert all("matched/"+name in means for name in ("valid", "early_stop", "token_cutoff"))
    with pytest.raises(ValueError, match="protocol changed"):
        train.main([*run, "--llm", "qwen3"])
    request = Namespace(pilot=output, cache_dir=None, lookwhere_checkpoint=weights[0])
    spec = checkpoint_spec(request, 42, "A", digest(weights[0]), update=2)
    state = torch.load(spec[1], weights_only=True, map_location="cpu")
    for edit in (dict(llm_revision="wrong"), dict(llm_model_name=LLM_NAMES["qwen3"]), dict(pilot=None),
                 *(dict(schedule=dict(state["schedule"], **{key: "wrong"}))
                   for key in ("tokenizer", "teacher", "head", "arm", "audit", "dataset"))):
        torch.save(dict(state, **edit), spec[1])
        with pytest.raises(ValueError, match="revision|arm|Mismatched RefCOCO"):
            restore(spec, torch.device("cpu"))
    settings = folder/"seed-42-A"/"config.json"
    changed = json.loads(settings.read_text())
    changed["args"]["llm"] = "qwen3"
    settings.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="model or tokenizer"):
        checkpoint_spec(request, 42, "A", digest(weights[0]), update=2)
