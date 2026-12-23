"""Offline checks against the native Transformers Qwen3 decoder."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import AutoModelForCausalLM, Qwen3Config

from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_ablation_features import weights  # noqa: F401
from textaware.config import LLM_NAMES, QWEN3_REVISION, TextAwareConfig
from textaware.model import TextAwareForConditionalGeneration
from textaware.train import build_model_config, load_trainable, parse_args


def tiny_qwen():
    return Qwen3Config(
        hidden_size=48, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12,
        vocab_size=208, tie_word_embeddings=True, eos_token_id=2, pad_token_id=0,
    )


@pytest.mark.parametrize("name", ["qwen3", "base", "global"])
def test_backbone_selection(name):
    args = ["--dataset", "llava-pretrain", "--data-dir", "unused"]
    if name != "qwen3":
        args += ["--llm", name]
    cfg = build_model_config(parse_args(args))
    assert cfg.llm_model_name == LLM_NAMES[name]
    assert cfg.llm_revision == (QWEN3_REVISION if name == "qwen3" else None)
    assert TextAwareConfig().llm_model_name == "Qwen/Qwen3-1.7B"


def test_qwen3_stock_parity_and_export(monkeypatch, tmp_path):
    stock = AutoModelForCausalLM.from_config(tiny_qwen()).eval()
    stock.generation_config.do_sample = True
    native_attention = stock.model.layers[0].self_attn
    ids = torch.tensor([[5, 6, 7]])
    expected = stock(input_ids=ids).logits.detach()

    def load(name, **kwargs):
        assert name == "Qwen/Qwen3-1.7B" and kwargs["revision"] == QWEN3_REVISION
        return stock

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    cfg = build_config(llm_model_name=LLM_NAMES["qwen3"], text_config=None)
    model = TextAwareForConditionalGeneration(cfg).eval()
    assert cfg.llm_hidden_size == 48
    assert not model.generation_config.do_sample and stock.generation_config.do_sample
    torch.testing.assert_close(model(input_ids=ids).logits, expected)
    assert model.language_model.model.layers[0].self_attn is native_attention

    class Tokenizer:
        def add_special_tokens(self, tokens):
            return 1

        def convert_tokens_to_ids(self, token):
            return IMAGE_TOKEN_ID

        def __len__(self):
            return IMAGE_TOKEN_ID + 1

    model.setup_tokenizer(Tokenizer())
    assert model.get_input_embeddings().num_embeddings == 208
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    torch.testing.assert_close(model(input_ids=ids).logits, expected)
    with pytest.raises(ValueError, match="Legacy"):
        load_trainable(model, {})
    with pytest.raises(ValueError, match="revision"):
        load_trainable(model, {"llm_model_name": cfg.llm_model_name, "llm_revision": "other"})
    model.save_pretrained(tmp_path)
    restored = TextAwareForConditionalGeneration.from_pretrained(tmp_path).eval()
    assert restored.get_input_embeddings().weight is restored.get_output_embeddings().weight
    torch.testing.assert_close(restored(input_ids=ids).logits, model(input_ids=ids).logits)


@pytest.mark.parametrize("sparse", [False, True])
def test_qwen3_multimodal_cache_and_gradients(sparse, weights):
    cfg = build_config(llm_model_name=LLM_NAMES["qwen3"], text_config=tiny_qwen().to_dict(),
                       selection_mode="question_aware", lookwhere_checkpoint=weights[0] if sparse else None)
    model = TextAwareForConditionalGeneration(cfg).eval()
    model.configure_trainable_parameters()
    with torch.no_grad():
        model.xattn_blocks[0].attn_gate.fill_(1)
    inputs = dict(input_ids=torch.tensor([[IMAGE_TOKEN_ID, 7, 8]]),
                  question_mask=torch.tensor([[0, 1, 0]]),
                  pixel_values=torch.randn(1, 3, cfg.image_size, cfg.image_size))
    out = model(**inputs, labels=torch.tensor([[-100, -100, 8]]))
    out.loss.backward()
    assert model.resampler.question_projection.weight.grad.norm() > 0
    assert all(p.grad is None for p in model.language_model.parameters())
    cached = model.generate(**inputs, max_new_tokens=3, use_cache=True)
    assert torch.equal(cached, model.generate(**inputs, max_new_tokens=3, use_cache=False))


def test_qwen3_non_thinking_chat_masks(monkeypatch, tmp_path):
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from textaware.data import AlignmentDataset, FlamingoProcessor

    vocab = ["[UNK]", "<image>", "user", "assistant", "Which", "bus", "Red", "think"]
    backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    tokenizer.chat_template = (
        "user {{ messages[0]['content'] }} assistant "
        "{% if enable_thinking is false %}think {% endif %}"
        "{% if messages|length > 1 %}{{ messages[1]['content'] }}{% endif %}"
    )

    def load(name, **kwargs):
        assert name == "Qwen/Qwen3-1.7B" and kwargs["revision"] == QWEN3_REVISION
        return tokenizer

    monkeypatch.setattr("textaware.data.AutoTokenizer.from_pretrained", load)
    processor = FlamingoProcessor(TextAwareConfig(lookwhere_checkpoint="lookwhere_dinov2.pt",
                                                  selection_mode="question_aware"))
    Image.new("RGB", (64, 64)).save(tmp_path / "sample.png")
    ds = AlignmentDataset.__new__(AlignmentDataset)
    ds.processor, ds.data_dir, ds.max_seq_len = processor, tmp_path, 32
    ds.dataset = [{"image": "sample.png", "conversations": [{"value": "<image>\nWhich bus"}, {"value": "Red"}]}]
    item = ds[0]
    assert tokenizer.decode(item["input_ids"][item["question_mask"]]) == "Which bus"
    assert tokenizer.decode(item["input_ids"][item["labels"] == -100]).endswith("assistant think")
    assert tokenizer.decode(item["labels"][item["labels"] != -100]) == "Red"
    ds.max_seq_len = 3
    with pytest.raises(ValueError, match="Truncated"):
        ds[0]
