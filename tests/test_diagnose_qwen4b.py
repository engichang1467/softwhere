"""Strict decoder diagnostics. All model fixtures are synthetic and frozen."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
from test_ablation_features import weights
from test_textaware_model import build_config
from test_textaware_qwen4b import instruct
from textaware.flamingo import pathway_switch
from textaware.model import TextAwareForConditionalGeneration
from textaware.refcoco import Frame
from tools import diagnose_qwen4b as d


def mock_decode(ids, **kwargs):
    return "".join({1: "[000,249,375,748]", 2: " explanation", 3: "[800,249,375,748]",
                    4: "[000,000,125,023]", 5: " "}[i] for i in ids)


@pytest.mark.parametrize("stop", d.STOPS)
def test_eos_strictness(stop):
    tok, frame = SimpleNamespace(decode=mock_decode), Frame(80, 40)
    assert d.classify(tok, frame, [1, stop])["category"] == "valid"
    assert d.classify(tok, frame, [3, stop])["category"] == "nonpositive_extent"
    assert d.classify(tok, frame, [4, stop])["category"] == "outside_image"
    lost = d.classify(tok, frame, [1, 2, stop])
    assert lost["category"] == "syntax" and lost["valid_prefix_lost"]
    assert d.classify(tok, frame, [stop])["category"] == "syntax"
    for end in (5, stop):
        result = d.classify(tok, frame, [1] + [5]*22 + [end])
        assert result["category"] == "valid" and not result["early"]
        assert result["cutoff"] == (end == 5)
    for sequence in ([], [1], [1, stop, 5], [d.MARKER, stop], [1]*24+[stop]):
        with pytest.raises(ValueError):
            d.classify(tok, frame, sequence)


def test_trace_reports_changed_losing_logit(monkeypatch):
    monkeypatch.setattr(d, "MARKER", 8)
    monkeypatch.setattr(d, "STOPS", (6, 7))

    class Fake:
        def generate(self, **kw):
            assert not kw["use_cache"] and not kw["do_sample"]
            logits = [torch.zeros(1, 9) for _ in range(2)]
            for row, token in zip(logits, (1, 6)):
                row[0, token] = 4.
            scores = [x.clone() for x in logits]
            for score in scores:
                score[0, 8] = -torch.inf
            self.logits = logits
            return SimpleNamespace(sequences=torch.tensor([[8, 1, 6]]), logits=logits, scores=scores)

        def __call__(self, input_ids, **kw):
            i = input_ids.size(1)-1
            result = self.logits[i].clone()
            if i:
                result[0, 0] = 1.
            return SimpleNamespace(logits=result[:, None])

    stats, trace, first, winner = d.compare(Fake(), torch.tensor([[8]]),
                                    SimpleNamespace(decode=mock_decode), Frame(80, 40))
    assert stats["category"] == "valid" and first == 2 and winner is None
    assert trace["changed_vectors"] == 1 and trace["different_winners"] == 0


def test_manifest_drift_precedes_inference(tmp_path):
    (tmp_path/"audit.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="engineering"):
        d.run(tmp_path, tmp_path)


@torch.inference_mode()
def test_gated_single_request_native_vs_replay(instruct, weights):
    """An initialized tiny 36-layer fixture. No optimization or ground truth."""
    reference, tok = instruct
    torch.manual_seed(122)
    cfg = build_config(llm_model_name=d.BASE, text_config=None, connector_type="gated",
                       selection_mode="image_only", lookwhere_checkpoint=weights[0],
                       cross_attn_every_n_layers=4, softwhere_topk_patches=72)
    model = TextAwareForConditionalGeneration(cfg).eval()
    model.setup_tokenizer(tok)
    model.requires_grad_(False)
    assert len(model.xattn_blocks) == 9
    ids = torch.tensor([[5, model.image_token_id, 7, 8]])
    args = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    pixel = torch.randn(1, 3, 518, 518)
    native = model(**args, pixel_values=pixel)
    again = model(**args, pixel_values=pixel)
    assert torch.equal(native.patch_indices, again.patch_indices)
    assert torch.equal(native.image_hidden_states, again.image_hidden_states)
    assert native.patch_indices.unique().numel() == 72
    assert torch.equal(native.logits, reference(**args).logits)
    media = native.image_hidden_states
    for block in model.xattn_blocks:
        block.attn_gate.fill_(.5)
        block.ff_gate.fill_(.5)
    model.media_marker_delta.copy_(torch.linspace(-.1, .1, 32))
    with pathway_switch(model, attention=False, feedforward=False):
        marked = model(**args, visual_tokens=media).logits
        assert not torch.equal(marked, reference(**args).logits)
    for attention in (False, True):
        for ff in (False, True):
            with pathway_switch(model, attention=attention, feedforward=ff):
                output = model(**args, visual_tokens=media).logits
                other = model(**args, visual_tokens=-media).logits
                assert torch.equal(output, other) == (not attention)
                if not attention:
                    assert torch.equal(output, marked) == (not ff)
    with pytest.raises(RuntimeError):
        with pathway_switch(model, attention=False):
            raise RuntimeError("abort")
    assert all(b._pathways == (True, True) for b in model.xattn_blocks)

    # Force a 24-step stress trace only on invented inputs. Production honors both EOS IDs.
    cfg = dict(do_sample=False, min_new_tokens=24, max_new_tokens=24,
               return_dict_in_generate=True, output_logits=True)
    a = model.generate(**args, pixel_values=pixel, **cfg)
    b = model.generate(**args, visual_tokens=media, **cfg)
    assert len(a.logits) == len(b.logits) == 24
    assert torch.equal(a.sequences, b.sequences)
    for raw, replay in zip(a.logits, b.logits, strict=True):
        assert torch.equal(raw, replay)
    assert model._media_state is None

    def fail(*args):
        raise RuntimeError("injected decoder error")
    hook = model.language_model.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="injected decoder"):
            model.generate(**args, visual_tokens=media, **cfg)
    finally:
        hook.remove()
    assert model._media_state is None
    assert all(getattr(layer, "media", None) is None for layer in model.language_model.model.layers)


def test_snapshot_rejects_ambiguous_files(tmp_path):
    (tmp_path/"model.safetensors").touch()
    with pytest.raises(ValueError, match="unexpected snapshot"):
        d.verify_snapshot(tmp_path)


def test_identical_raw_scores_can_hide_processor_drift(monkeypatch):
    monkeypatch.setattr(d, "MARKER", 8)
    monkeypatch.setattr(d, "STOPS", (6, 7))
    logits = torch.zeros(1, 9)
    logits[0, 0] = 1.
    processed = logits.clone()
    processed[0, 6], processed[0, 8] = 2., -torch.inf

    class Fake:
        def generate(self, **kwargs):
            return SimpleNamespace(sequences=torch.tensor([[8, 6]]), logits=[logits], scores=[processed])

        def __call__(self, **kwargs):
            return SimpleNamespace(logits=logits[:, None])

    _, trace, first, winner = d.compare(Fake(), torch.tensor([[8]]),
                                         SimpleNamespace(decode=mock_decode), Frame(80, 40))
    assert trace["changed_vectors"] == 0 and first is None
    assert trace["different_winners"] == winner == 1
