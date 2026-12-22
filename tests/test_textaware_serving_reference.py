"""Native CPU reference for future serving parity. No vLLM or network dependencies."""
import pytest
import torch

pytest.importorskip("transformers")

from test_ablation_features import weights  # noqa: F401
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_offline import Tokenizer
from test_textaware_qwen3 import tiny_qwen

from textaware.config import LLM_NAMES
from textaware.model import TextAwareForConditionalGeneration, insert_visual_tokens
from textaware.offline import score_answers
from textaware.paired_stats import BUDGETS


@pytest.mark.parametrize("k", BUDGETS)
@pytest.mark.parametrize("with_positions", (True, False))
def test_mixed_padding_and_visual_slots(k, with_positions):
    ids = torch.tensor([[0, 0, 7, IMAGE_TOKEN_ID, 9], [IMAGE_TOKEN_ID, 5, 6, 7, 0]])
    mask = ids.ne(0)
    text = ids.unsqueeze(-1).expand(-1, -1, 2).float()
    media = torch.arange(4 * k).view(2, k, 2).float()
    labels = ids.masked_fill(~mask, -100)
    pos = None
    if with_positions:
        pos = (mask.long().cumsum(1) - 1).clamp_min(0) + torch.tensor([[3], [7]])
    values, active, positions, targets = insert_visual_tokens(
        ids == IMAGE_TOKEN_ID, text, media, mask, pos, labels,
    )
    assert values.shape == (2, k + ids.shape[1] - 1, 2)
    # Use scalar splices. Check both sides of each marker independently.
    for i, slot in enumerate((3, 0)):
        def splice(row, added):
            return torch.cat((row[:slot], added, row[slot + 1:]))

        assert torch.equal(values[i], splice(text[i], media[i]))
        assert torch.equal(targets[i], splice(labels[i], torch.full((k,), -100)))
        assert torch.equal(active[i], splice(mask[i], torch.ones(k, dtype=torch.bool)))
        offset = (3, 7)[i] if with_positions else 0
        assert torch.equal(positions[i, active[i]], torch.arange(int(active[i].sum())) + offset)


@pytest.mark.parametrize("k", BUDGETS)
@pytest.mark.parametrize("connector", ("mlp", "gated"))
@torch.no_grad()
def test_same_text_different_visuals_and_reversed_batch(weights, k, connector):
    torch.manual_seed(42)
    cfg = build_config(llm_model_name=LLM_NAMES["qwen3"], text_config=tiny_qwen().to_dict(),
                       lookwhere_checkpoint=weights[0], connector_type=connector,
                       softwhere_topk_patches=k, selection_mode="question_aware")
    model = TextAwareForConditionalGeneration(cfg).eval()
    if connector == "gated":
        # A zero gate could conceal a wrong attachment.
        model.xattn_blocks[0].attn_gate.fill_(1)
    visual = torch.randn(3, k, cfg.llm_hidden_size)
    ids = torch.tensor([[0, IMAGE_TOKEN_ID, 7, 8], [0, IMAGE_TOKEN_ID, 7, 8],
                        [IMAGE_TOKEN_ID, 5, 6, 8]])
    mask = ids.ne(0).long()
    queries = [{"answer": name} for name in ("blue", "blue", "red")]
    tokenizer = Tokenizer()
    references = []
    for i, q in enumerate(queries):
        # Unpadded single requests, full logits, and every true token including
        # the first. Exclude EOS. The batched implementation trims the logits.
        tokens = tokenizer(q["answer"], add_special_tokens=False)["input_ids"]
        row = torch.cat((ids[i, mask[i].bool()], torch.tensor(tokens)))[None]
        out = model(input_ids=row, attention_mask=torch.ones_like(row),
                    visual_tokens=visual[i:i + 1], use_cache=False)
        expected_len = row.size(1) + (k - 1 if connector == "mlp" else 0)
        assert out.logits.size(1) == expected_len
        dist = out.logits[0, -len(tokens)-1:-1].float().log_softmax(-1)
        references.append((dist[torch.arange(len(tokens)), tokens].sum().item(), len(tokens)))
    assert abs(references[0][0] - references[1][0]) > 1e-4

    def replay(order):
        prompts = {"input_ids": ids[order], "attention_mask": mask[order]}
        media = visual[order]
        scores = score_answers(model, tokenizer, prompts, [queries[i] for i in order], media)
        for (score, size), i in zip(scores, order, strict=True):
            assert size == references[i][1]
            assert score == pytest.approx(references[i][0], abs=1e-4)
        generated = model.generate(**prompts, visual_tokens=media, do_sample=False,
                                   use_cache=False, max_new_tokens=3)
        suffix = generated[:, ids.size(1):]
        assert suffix.numel() and not suffix.eq(IMAGE_TOKEN_ID).any()
        return suffix

    assert torch.equal(replay([0, 1, 2]), replay([2, 1, 0]).flip(0))
    for invalid in ([5, 7], [IMAGE_TOKEN_ID, IMAGE_TOKEN_ID]):
        with pytest.raises(ValueError, match="one visual sequence"):
            model(input_ids=torch.tensor([invalid]), visual_tokens=visual[:1], use_cache=False)
