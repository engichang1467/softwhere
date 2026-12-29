"""Synthetic-only tests of the frozen gated RefCOCO intervention."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
from test_ablation_features import weights  # noqa: F401
from test_textaware_model import IMAGE_TOKEN_ID, build_config
from test_textaware_qwen3 import tiny_qwen

from textaware import evaluate_pathways as paths
from textaware.flamingo import FlamingoLayer, GatedCrossAttentionBlock, pathway_switch
from textaware.model import TextAwareForConditionalGeneration


def _gated():
    model = nn.Module()
    model.xattn_blocks = nn.ModuleList([GatedCrossAttentionBlock(4, 4, 2, 2) for _ in range(2)])
    with torch.no_grad():
        for block in model.xattn_blocks:
            block.attn_gate.fill_(0.7)
            block.ff_gate.fill_(-0.3)
    return model.eval()


def test_residual_equations_nested_cleanup_and_identity():
    model, other = _gated(), _gated()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(1, 3, 4)
    args = (torch.randn(1, 1, 2, 4), torch.ones(1, 3), torch.ones(1, 1, dtype=torch.bool))
    block = model.xattn_blocks[0]
    a = x + block.attn(x, *args) * block.attn_gate.tanh()
    f = x + block.ff(x) * block.ff_gate.tanh()
    full = a + block.ff(a) * block.ff_gate.tanh()
    assert torch.equal(block(x, *args), full)
    with pathway_switch(model, attention=False):
        assert torch.equal(block(x, *args), f)
        assert all(b._pathways == (False, True) for b in model.xattn_blocks)
        assert other.xattn_blocks[0]._pathways == (True, True)
        with pathway_switch(model, feedforward=False):
            assert torch.equal(block(x, *args), a)
        assert torch.equal(block(x, *args), f)
    with pytest.raises(RuntimeError, match="interrupt"):
        with pathway_switch(model, attention=False, feedforward=False):
            assert block(x, *args) is x
            layer = FlamingoLayer(block, nn.Identity())
            layer.condition(*args)
            # Identity must not round the decoder input through the parameter dtype.
            hidden = x.double() + 1e-12
            assert layer(hidden) is hidden
            raise RuntimeError("interrupt")
    assert torch.equal(block(x, *args), full)
    assert model.state_dict().keys() == state.keys()
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("bad", ["train", "block", "mlp", "flag"])
def test_switch_rejects_unsupported_states(bad):
    model = _gated()
    if bad == "train":
        model.train()
    if bad == "block":
        model.xattn_blocks[-1].train()
    if bad == "mlp":
        model.xattn_blocks = nn.ModuleList()
    with pytest.raises((ValueError, TypeError)):
        with pathway_switch(model, attention=1 if bad == "flag" else True):
            pytest.fail("Should not enter")


def _row(i=0):
    return dict(image_id=i, sha256=f"{i:064x}", size=[100, 100], split="development", pairs=[[0, 1]],
                expressions=[dict(text="first", box=[5, 5, 30, 30]), dict(text="second", box=[40, 40, 85, 85])])


def _prompt(processor, text, visual=True):
    ids = torch.tensor(([IMAGE_TOKEN_ID] if visual else []) + [10 if text == "first" else 11, 12])
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), question_mask=(ids == 10) | (ids == 11))


class _Tokens:
    pad_token_id = 0

    def __call__(self, text, **kw):
        return {"input_ids": torch.tensor([[15, 16 if text.startswith("[0") else 17]])}

    def decode(self, ids, **kw):
        return "[050,050,300,300]"


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
@torch.no_grad()
def test_full_replay_on_tiny_qwen(weights, monkeypatch, mode):
    torch.manual_seed(42)
    config = build_config(text_config=tiny_qwen().to_dict(), lookwhere_checkpoint=weights[0],
                          selection_mode=mode, connector_type="gated", softwhere_topk_patches=72,
                          softwhere_nms_min_dist=2)
    model = TextAwareForConditionalGeneration(config).eval()
    for block in model.xattn_blocks:
        block.attn_gate.fill_(0.7)
        block.ff_gate.fill_(0.5)
    processor = SimpleNamespace(tokenizer=_Tokens())
    row = _row()
    x, wrong = torch.randn(2, 1, 3, 518, 518)
    monkeypatch.setattr(paths, "prompt", _prompt)
    seen = []
    extract = model.resampler.extract_sites

    def traced(source, encoder, prefix, ids, *args, **kwargs):
        seen.append((source, prefix, ids))
        return extract(source, encoder, prefix, ids, *args, **kwargs)

    monkeypatch.setattr(model.resampler, "extract_sites", traced)
    calls = []
    decode = paths.decode

    def inspect(model, tok, inputs, visual, frame, target):
        calls.append((inputs, visual, model.xattn_blocks[0]._pathways))
        return decode(model, tok, inputs, visual, frame, target)

    monkeypatch.setattr(paths, "decode", inspect)
    results = paths.evaluate_pair(model, processor, x, row, row["expressions"], wrong_image=wrong, parity=True)
    assert len(results) == len(calls) == 30
    by_name = {name: metrics for _, name, metrics in results[:15]}
    assert list(by_name) == list(paths.CONDITIONS)
    assert by_name["matched"] == by_name["sham"]
    assert by_name["feedforward_only"] == by_name["no_media"]
    assert by_name["matched"]["margin_nats"] != by_name["wrong_image"]["margin_nats"]
    if mode == "image_only":
        assert by_name["matched"] == by_name["swapped"]
    assert seen[0][0] is x and seen[2][0] is wrong
    assert not torch.equal(seen[0][1], seen[2][1]) and torch.equal(seen[0][2], seen[2][2])
    assert torch.equal(seen[1][2], seen[5][2]) and seen[1][0] is x
    for i in (0, 15):
        for (s, a, f), (item, media, switches) in zip(paths.CONDITIONS.values(), calls[i:i+15], strict=True):
            assert switches == (a, f)
            assert (media is None) == (s == "none")
            if item is not calls[i+7][0]:
                assert item is calls[i][0] and item["input_ids"][0, 0].item() == IMAGE_TOKEN_ID
            else:
                assert IMAGE_TOKEN_ID not in item["input_ids"]
            if s in ("own", "other", "wrong"):
                assert media is calls[i+{"own": 0, "other": 5, "wrong": 4}[s]][1]
    assert all(block._pathways == (True, True) for block in model.xattn_blocks)
    with pytest.raises(ValueError, match="distinct"):
        paths.evaluate_pair(model, processor, x, row, row["expressions"], wrong_image=x.clone())


@pytest.mark.parametrize("n", [2, 3, 4, 5, 10, 11])
def test_donor_derangement_is_prediction_independent(n):
    rows = [_row(i) for i in range(n)]
    donors, groups = paths.donor_plan(rows)
    assert sorted(donors) == list(range(n))
    assert np.all(donors != np.arange(n))
    assert np.array_equal(groups, groups[donors])
    assert tuple(np.bincount(groups)) == (2,) * (n//2 - 1) + (2 + n%2,)
    for r in rows:
        r.pop("expressions")
    assert np.array_equal(paths.donor_plan(rows)[0], donors)
    rows[0]["sha256"] = rows[1]["sha256"]
    with pytest.raises(ValueError, match="distinct"):
        paths.donor_plan(rows)


def test_unequal_groups_bootstrap_matches_literal_resampling():
    values = np.array([[1., -2.], [3., -1.], [4., 0.], [5., 0.], [6., 1.], [7., 3.], [9., 3.]])
    groups = np.array([0, 1, 2, 0, 2, 1, 2])
    indices = np.random.default_rng(42).integers(3, size=(20000, 3))
    sums = np.stack([values[groups == i].sum(0) for i in range(3)])
    means = sums[indices].sum(1) / np.array([2, 2, 3])[indices].sum(1)[:, None]
    np.testing.assert_allclose(paths._intervals(values, groups), np.quantile(means, [.025, .975], axis=0).T)


def test_summary_sign_interactions_and_no_single_group_interval():
    b = np.zeros((2, len(paths.CONDITIONS), len(paths.METRICS)))
    d = b.copy()
    b[:, 0, 0] = 0.125
    d[:, :4, 0] = [0.875, 0.25, 0.5, 0.125]
    result = paths.summarize({"42-B": b, "42-D": d}, np.zeros(2, dtype=int))
    comparisons = result["contrasts"]
    assert comparisons["42-D/residual_interaction"]["delta_pp"] == 25
    assert comparisons["42/D-B/matched-feedforward_only"]["delta_pp"] == 25
    assert comparisons["42/D-B/matched"]["delta_pp"] == 75
    assert all(v["ci95_pp"] is None for v in comparisons.values())
    d[1, 1, 1] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        paths.summarize({"42-D": d}, np.zeros(2, dtype=int))


def _args(tmp_path):
    return ["--data-dir", "synthetic_manifest", "--lookwhere-checkpoint", "synthetic_teacher",
            "--pilot", "synthetic_pilot", "--output", str(tmp_path / "aggregate"), "--update", "128",
            "--device", "cpu"]


@pytest.mark.parametrize("extra", [["--split", "val"], ["--split", "testA"], ["--split", "fit"],
                                   ["--arms", "A"], ["--limit", "10"], ["--seeds", "42", "42"],
                                   ["--split", "engineering", "--limit", "1"], ["--update", "0"]])
def test_cli_rejects_before_io(extra, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "digest", lambda *_: pytest.fail("Opened inputs"))
    with pytest.raises(SystemExit):
        paths.main(_args(tmp_path) + extra)


@pytest.mark.parametrize("failure", ["manifest", "split", "schedule", "row", "none"])
def test_cli_compatible_protocol_and_public_aggregate(tmp_path, monkeypatch, failure, capsys):
    rows = [_row(i) for i in range(4)]
    rows[0]["pairs"].append([2, 3])
    rows[0]["expressions"].extend(_row()["expressions"])
    if failure == "row":
        rows[0]["split"] = "testB"
    monkeypatch.setattr(paths, "load_manifest", lambda *_: rows)
    monkeypatch.setattr(paths, "digest", lambda *_: "d"*64)

    def checkpoint(args, seed, arm, teacher, *, update):
        assert seed in {42, 43} and arm in {"B", "D"} and update == 128
        protocol = dict(dataset="refcoco", manifest="e"*64 if failure == "manifest" else teacher,
                        engineering=failure == "split", seed=seed, study_id=str(seed),
                        length=seed if failure == "schedule" else 2000)
        return None, None, None, None, protocol

    monkeypatch.setattr(paths, "checkpoint_spec", checkpoint)
    restored = []

    def restore(*_):
        restored.append(1)
        return None, None

    monkeypatch.setattr(paths, "restore", restore)
    monkeypatch.setattr(paths, "pixels", lambda _, row: torch.tensor(row["image_id"]))
    parity_calls = []

    def pair(model, processor, image, row, refs, *, wrong_image, budget, parity):
        assert image.item() != wrong_image.item()
        parity_calls.append(parity)
        outcome = dict.fromkeys(paths.METRICS, 0)
        outcome.update(correct=image.item() == 0, valid=True, iou=float(image.item() == 0))
        return [(ref, name, outcome) for ref in refs for name in paths.CONDITIONS]

    monkeypatch.setattr(paths, "evaluate_pair", pair)
    out = tmp_path / "aggregate"
    if failure != "none":
        with pytest.raises(ValueError, match="split|protocol"):
            paths.main(_args(tmp_path))
        assert not restored and not out.exists()
        return
    paths.main(_args(tmp_path))
    assert len(restored) == 4 and len(parity_calls) == 20 and sum(parity_calls) == 4
    assert [x.name for x in out.iterdir()] == ["report.json"]
    payload = capsys.readouterr().out
    result = json.loads(payload)
    assert result == json.loads((out / "report.json").read_text())
    assert result["pairs"] == 5 and result["images"] == 4
    assert result["means"]["42-B"]["matched"]["correct"] == 0.25  # Not 2/5 by expression.
    assert result["contrasts"]["43/D-B/matched"]["ci95_pp"] == [0., 0.]
    assert all(private not in payload for private in ("synthetic_", '"image_id"', "expressions", "first", "second"))
    with pytest.raises(SystemExit):
        paths.main(_args(tmp_path))


@pytest.mark.parametrize("corrupt", ["pair", "wrong_length", "order", "nan"])
def test_bad_pairs_cannot_drop_or_reassign_outcomes(monkeypatch, corrupt):
    row = _row()
    if corrupt == "pair":
        row["pairs"] *= 2

    def broken(model, processor, image, row, refs, **kwargs):
        metrics = dict.fromkeys(paths.METRICS, 0.)
        if corrupt == "nan":
            metrics["margin_nats"] = float("nan")
        records = [(ref, label, metrics) for ref in refs for label in paths.CONDITIONS]
        if corrupt == "order":
            records.reverse()
        return records[:-1] if corrupt == "wrong_length" else records

    monkeypatch.setattr(paths, "evaluate_pair", broken)
    with pytest.raises(ValueError):
        paths._image_means(None, None, None, row, None, False)


@torch.no_grad()
def test_identity_keeps_learned_marker_while_removing_both_residuals():
    config = build_config(text_config=tiny_qwen().to_dict(), connector_type="gated",
                          train_media_token_embedding=True)
    model = TextAwareForConditionalGeneration(config).eval()
    model.media_marker_delta.copy_(torch.arange(config.llm_hidden_size).float() / 100)
    for block in model.xattn_blocks:
        block.attn_gate.fill_(0.8)
        block.ff_gate.fill_(0.4)
    ids = torch.tensor([[IMAGE_TOKEN_ID, 15, 16]])
    mask = torch.ones_like(ids)
    media = torch.randn(1, 72, config.llm_hidden_size)
    embeddings = model.get_input_embeddings()(ids)
    embeddings[:, 0] += model.media_marker_delta
    expected = model.language_model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).logits
    with pathway_switch(model, attention=False, feedforward=False):
        for visual in (media, -media, None):
            actual = model(input_ids=ids, attention_mask=mask, visual_tokens=visual, use_cache=False).logits
            assert torch.equal(actual, expected)
    assert not torch.equal(model(input_ids=ids, attention_mask=mask, visual_tokens=media, use_cache=False).logits,
                           expected)


def test_full_crossing_and_invariance_grid():
    grid = [(media, attn, ff) for media, attn, ff in paths.CONDITIONS.values()
            if media in ("own", "wrong", "other")]
    assert len(paths.CONDITIONS) == 15 and len(grid) == 12
    assert set(grid) == {(s, a, f) for s in ("own", "other", "wrong") for a in (False, True) for f in (False, True)}
    checks = set(paths.invariants(paths.CONDITIONS, False))
    assert {("identity", "wrong_image_identity"), ("identity", "swapped_identity"),
            ("feedforward_only", "wrong_image_feedforward_only"),
            ("feedforward_only", "swapped_feedforward_only")} < checks


@pytest.mark.parametrize("bad", [15, 0, 64, 16., True])
def test_physical_budget_restores_on_failure(bad):
    model = SimpleNamespace(training=False, resampler=SimpleNamespace(num_media_tokens=72))
    with pytest.raises(ValueError):
        with paths.physical_budget(model, bad):
            pytest.fail("unsupported budget allowed")
    with pytest.raises(RuntimeError):
        with paths.physical_budget(model, 16):
            assert model.resampler.num_media_tokens == 16
            raise RuntimeError("stop")
    assert model.resampler.num_media_tokens == 72


@pytest.mark.parametrize("study,connector,k", [
    ("pathways", "gated", 72), ("refcoco", "mlp", 16), ("refcoco", "mlp", 32),
    ("refcoco", "mlp", 72), ("refcoco", "gated", 16),
])
@torch.inference_mode()
def test_batched_against_scalar_at_physical_budget(weights, monkeypatch, study, connector, k):
    pytest.importorskip("textaware.batched_refcoco")
    from textaware import distributed_refcoco as driver

    torch.manual_seed(42)
    cfg = build_config(text_config=tiny_qwen().to_dict(), lookwhere_checkpoint=weights[0],
                       selection_mode="question_aware", connector_type=connector, softwhere_topk_patches=72,
                       softwhere_nms_min_dist=2)
    model = TextAwareForConditionalGeneration(cfg).eval()
    for block in model.xattn_blocks:
        block.attn_gate.fill_(0.7)
        block.ff_gate.fill_(0.5)
    processor = SimpleNamespace(tokenizer=_Tokens())
    monkeypatch.setattr(paths, "prompt", _prompt)
    row = _row()
    image, wrong = torch.randn(2, 1, 3, 518, 518)
    case = dict(image=image, wrong_image=wrong, row=row, refs=row["expressions"], budget=k, parity=True)
    args = SimpleNamespace(decoder="batched", study=study, batch_size=2, prompt_width=16)
    selections, widths = [], []
    select, extract = model.resampler.select, model.resampler.extract_sites

    def traced(maps, budget):
        selections.append(budget)
        return select(maps, budget)

    def extracted(image, encoder, prefix, ids, *extra, **kwargs):
        result = extract(image, encoder, prefix, ids, *extra, **kwargs)
        widths.append((ids.size(1), result.size(1)))
        return result

    monkeypatch.setattr(model.resampler, "select", traced)
    monkeypatch.setattr(model.resampler, "extract_sites", extracted)
    accelerated = driver._run_batch(model, processor, [case], driver._adapter(args), image.device)
    if study == "pathways":
        decoder = driver._adapter(args)
        with pytest.raises(ValueError, match="earlier checked"):
            decoder(model, processor, [case], reuse=True)
        replayed = decoder(model, processor, [dict(case, parity=False)], reuse=True)
        assert accelerated == replayed
    scalar = driver.decode_batch if study == "pathways" else driver.native_batch
    baseline = driver._run_batch(model, processor, [case], scalar, image.device)
    assert model.num_media_tokens == 72 and model.config.softwhere_topk_patches == 72
    assert set(selections) == {k} and set(widths) == {(k, k)}
    assert len(accelerated) == 1 and len(accelerated[0]) == (30 if study == "pathways" else 10)
    for actual, expected in zip(accelerated[0], baseline[0], strict=True):
        assert actual[:2] == expected[:2]
        assert actual[2] == pytest.approx(expected[2], abs=2e-5)
