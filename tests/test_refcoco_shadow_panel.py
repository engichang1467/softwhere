"""Offline tests on synthetic panels and CPU doubles for both decoder paths."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
from types import SimpleNamespace as NS

import pytest
import torch

from textaware.refcoco import Frame
from tools import refcoco_shadow_panel as sh


def _data():
    rows = []
    for i in range(12):
        n = {0: 5, 4: 2, 3: 3}.get(i, 1)
        refs = [dict(text=f"private-{i}-{j}", sent_id=1000+10*i+j, ann_id=20*i+j,
                     box=[50*(j % 2), 0, 50+50*(j % 2), 50]) for j in range(2*n)]
        rows.append(dict(image_id=9001+i, split="development", sha256=f"{i+17:064x}",
                         expressions=refs, size=[100, 100], pairs=[[2*j, 2*j+1] for j in range(n)]))
    return rows, list(range(12)), [i ^ 1 for i in range(12)], [i//2 for i in range(12)]


OPTS = dict(rank=0, split="development", photos_per_rank=3, batch_size=2)


def test_first_pair_of_distinct_photos_preserves_full_context():
    d = _data()
    p = sh.plan(d, **OPTS)
    assert [w.batch for w in p] == [0, 2, 3]
    assert p[1].tasks == ((0, 4), (4, 0))
    assert p[1].offsets == (1,)
    assert [w.tasks[j] for w in p for j in w.offsets] == [(0, 0), (4, 0), (8, 0)]
    for width in (1, 2, 7, 32):
        audited = []
        for rank in range(4):
            windows = sh.plan(d, **dict(OPTS, rank=rank, batch_size=width))
            audited.extend(w.tasks[j] for w in windows for j in w.offsets)
        assert sorted(audited) == [(i, 0) for i in range(12)]


@pytest.mark.parametrize("bad", ["quota", "rank", "batch", "donor", "order", "duplicate",
                                 "mixed", "source", "pair", "repeat"])
def test_invalid_panels(bad):
    d = _data()
    opts = OPTS.copy()
    if bad == "quota":
        opts["photos_per_rank"] = 4
    elif bad == "rank":
        opts["rank"] = True
    elif bad == "batch":
        opts["batch_size"] = 0
    elif bad == "donor":
        d[2][0] = 0
    elif bad == "order":
        d[1].reverse()
    elif bad == "duplicate":
        d[1][-1] = 10
    elif bad == "mixed":
        d[0][11]["split"] = "val"
    elif bad == "source":
        d[0][9]["sha256"] = d[0][0]["sha256"]
    elif bad == "pair":
        d[0][0]["pairs"][0][1] = 0
    else:
        d[0][0]["pairs"][1][1] = 0
    with pytest.raises(ValueError):
        sh.plan(d, **opts)


@pytest.mark.parametrize("split", ["testA", "testB", "test", "validation", "val", "fit", "", None])
def test_sealed_splits_rejected_before_any_calls(split):
    with pytest.raises(ValueError):
        sh.audit_rank(None, None, None, pytest.fail, **dict(OPTS, split=split))


class _Tok:
    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return {1: "[000,000,500,500]", 2: "[500,000,999,500]", 3: "invalid"}[tokens[0]]


def _prompt(i, marker):
    ids = torch.tensor([100, i] if marker else [i])
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids),
            "question_mask": ids.ne(100)}


def _conditions():
    native = {"matched": ("own", True, True), "swapped": ("other", True, True),
              "matched_raster": ("own_raster", True, True), "swapped_raster": ("other_raster", True, True),
              "text_only": ("none", True, True)}
    paths = {"matched": native["matched"], "attention_only": ("own", True, False),
             "feedforward_only": ("own", False, True), "identity": ("own", False, False),
             "wrong_image": ("wrong", True, True), "swapped": native["swapped"],
             "no_media": ("none", True, True), "text_only": native["text_only"], "sham": ("sham", True, True)}
    for prefix, source in (("swapped", "other"), ("wrong_image", "wrong")):
        for name in ("attention_only", "feedforward_only", "identity"):
            paths[prefix+"_"+name] = (source, *paths[name][1:])
    return native, paths


class Fixture:
    def __init__(self, study, fault=None):
        self.calls = []
        self.study = study
        self.fault = fault
        self.switch = (True, True)
        self.model = NS(training=False, config=NS(softwhere_topk_patches=72,
                        connector_type="mlp" if study == "refcoco" else "gated"),
                        num_media_tokens=72, pilot=dict(seed=573, arm="C" if study == "refcoco" else "D"),
                        image_token_id=100, generation_config=NS(eos_token_id=[9, 10]),
                        get_input_embeddings=lambda: NS(weight=torch.empty(1)), generate=self.generate)
        self.processor = NS(tokenizer=_Tok())
        native, paths = _conditions()
        self.driver = NS(_cases=self.cases, amp_autocast=lambda device: nullcontext(),
                         pathways=NS(NATIVE=native, CONDITIONS=paths, physical_budget=self.width,
                                     pathway_switch=self.residuals, prepare_pair=self.prepare,
                                     invariants=self.invariants))
        self.widths = []

    @contextmanager
    def width(self, model, k):
        assert model is self.model and model.num_media_tokens == 72
        model.num_media_tokens = k
        try:
            yield
        finally:
            model.num_media_tokens = 72

    @contextmanager
    def residuals(self, model, *, attention, feedforward):
        assert self.switch == (True, True)
        self.switch = (attention, feedforward)
        try:
            yield
        finally:
            self.switch = (True, True)

    @staticmethod
    def invariants(conditions, same):
        if "sham" in conditions:
            yield "matched", "sham"
            for role in ("identity", "feedforward_only"):
                for prefix in ("wrong_image", "swapped"):
                    yield role, prefix+"_"+role

    @staticmethod
    def cases(data, tasks, read, device, parity, budget):
        rows, _, donors, _ = data
        return [dict(refs=[rows[i]["expressions"][j] for j in rows[i]["pairs"][p]], image=read(i),
                     wrong_image=read(donors[i]), parity=parity and not idx, budget=budget)
                for idx, (i, p) in enumerate(tasks)]

    def prepare(self, model, processor, *, conditions, refs, image, wrong_image, budget, parity, audit):
        assert not torch.is_grad_enabled() and torch.is_inference_mode_enabled()
        assert model.num_media_tokens == budget and (image ^ 1) == wrong_image
        entries = []
        frame = Frame(100, 100)
        for i, ref in enumerate(refs):
            codes = {"own": 1, "other": 2, "wrong": 3, "sham": 1, "own_raster": 4, "other_raster": 5}
            media = {name: torch.full((1, budget, 1), code, dtype=torch.float32) for name, code in codes.items()}
            media["none"] = None
            cpu = _prompt(ref["sent_id"], True)
            text = _prompt(ref["sent_id"], self.fault == "text_marker")
            entries.append(dict(ref=ref, frame=frame, target=frame.encode(ref["box"]), same=False,
                                foil=frame.encode(refs[1-i]["box"]), cpu=cpu, text=text, media=media))
        if self.fault == "order":
            entries.reverse()
        if self.fault == "budget":
            entries[0]["media"]["own"] = torch.zeros(1, 9, 1)
        return entries

    def tokens(self, ids, visual, batched):
        source = 0 if visual is None else int(visual.flatten()[0])
        if visual is not None:
            assert visual.shape == (1, self.model.num_media_tokens, 1)
        marker = int(ids[0]) == 100
        code = int(ids[-1])
        self.calls.append((batched, code, source, marker, self.switch))
        if source == 0:
            return [3, 9 if marker else 10]
        if not self.switch[0]:
            return [3, 9]
        hit = source in (1, 4)
        if self.fault == "cancel" and source == 1:
            hit = bool(code % 2) == batched
        if self.fault == "flip" and batched and source in (1, 2):
            hit = not hit
        if self.fault == "invalid" and batched and source == 2:
            return [3]*24
        return [1 + ((code % 2) if hit else 1-code % 2), 9]

    def generate(self, input_ids, attention_mask, question_mask, visual_tokens,
                 max_new_tokens, do_sample, use_cache):
        assert not do_sample and not use_cache and max_new_tokens == 24
        out = self.tokens(input_ids[0], visual_tokens, False)
        return torch.cat((input_ids, torch.tensor([out])), dim=1)

    def decode(self, model, tok, prompts, visual, targets, foils, *, prompt_width, marker_only=False):
        assert model is self.model and prompt_width == 128
        assert len(prompts) == len(targets) == len(foils)
        self.widths.append(len(prompts))
        values = []
        for j, p in enumerate(prompts):
            assert targets[j] != foils[j]
            if visual is None:
                assert marker_only == (int(p["input_ids"][0]) == 100)
            else:
                assert not marker_only
            tokens = self.tokens(p["input_ids"], None if visual is None else visual[j:j+1], True)
            if self.fault == "early":
                tokens = [1, 9, 2]
            if self.fault == "suppress":
                tokens = [100, 9]
            if self.fault == "short":
                tokens = [1, 2]
            values.append(dict(tokens=tokens, text=tok.decode(tokens, True) if tokens[0] != 100 else "",
                               at_limit=len(tokens) == 24))
        return values[:-1] if self.fault == "drop" else values

    def run(self, monkeypatch, rank, **changes):
        monkeypatch.setattr(sh, "_runtime", lambda: (self.driver, self.decode))
        return sh.audit_rank(self.model, self.processor, _data(), lambda i: i,
                             **dict(OPTS, rank=rank, study=self.study, **changes))


@pytest.mark.parametrize("study", ("refcoco", "pathways"))
@pytest.mark.parametrize("k", (16, 32, 72))
def test_ordered_scalar_on_exact_cached_batch(monkeypatch, study, k):
    f = Fixture(study)
    receipts = [f.run(monkeypatch, rank, budget=k, record_geometry=study == "refcoco") for rank in range(4)]
    out = sh.summarize(json.loads(json.dumps(receipts))[::-1])
    assert out["photos"] == 12 and out["recipients"] == 24
    assert tuple(out["conditions"]) == sh._NAMES[study]
    assert all(w == 4 for w in f.widths)  # even the last partial batch
    assert f.model.num_media_tokens == 72 and f.switch == (True, True)
    assert out["conditions"]["matched"]["scalar_correct"] == 24
    assert out["conditions"]["swapped"]["batched_correct"] == 0
    assert out["effects"]["matched_minus_swapped"]["scalar_pp"] == 100
    for row in out["conditions"].values():
        assert row["batched_predictions"] == row["scalar_predictions"] == 24
        assert row["tokens_mismatches"] == row["iou_mismatches"] == row["invalid_mismatches"] == 0
    scalar = [row[1:] for row in f.calls if not row[0]]
    batch = [row[1:] for row in f.calls if row[0]]
    assert len(scalar) == 24*len(sh._NAMES[study]) < len(batch)
    assert set(scalar) <= set(batch)
    assert {r[0] for r in scalar} == {1000+10*i+j for i in range(12) for j in range(2)}
    assert all(marker for _, source, marker, _ in scalar if source)
    assert len([r for r in scalar if r[1:3] == (0, False)]) == 24
    if study == "pathways":
        assert len([r for r in scalar if r[1:3] == (0, True)]) == 24
        assert {r[-1] for r in scalar} == {(True, True), (True, False), (False, True), (False, False)}
        assert out["conditions"]["no_media"]["scalar_invalid"] == 24
        assert out["conditions"]["wrong_image_identity"]["scalar_predictions"] == 24
    else:
        assert not any(r[1:3] == (0, True) for r in scalar)
    encoded = json.dumps(out)
    assert "private-" not in encoded
    for private in ("image_id", "sent_id", "binding", "sites", "input_ids", "target_box"):
        assert json.dumps(private) not in encoded


def test_sign_and_full_two_cell_bound(monkeypatch):
    f = Fixture("refcoco", "flip")
    out = sh.summarize([f.run(monkeypatch, r) for r in range(4)])
    gap = out["effects"]["matched_minus_swapped"]
    assert gap["scalar_pp"] == 100 and gap["batched_pp"] == -100
    assert gap["difference_in_differences_pp"] == -200
    assert gap["disagreement_bound_pp"] == gap["mean_abs_photo_drift_pp"] == 200
    assert gap["sign_reversal_photos"] == gap["changed_photos"] == 12
    assert out["effects"]["native_minus_raster_swap"]["difference_in_differences_pp"] == -200


def test_opposite_recipient_errors_do_not_disappear(monkeypatch):
    f = Fixture("refcoco", "cancel")
    out = sh.summarize([f.run(monkeypatch, r) for r in range(4)])
    counts = out["conditions"]["matched"]
    assert counts["scalar_only_correct"] == counts["batched_only_correct"] == 12
    assert counts["correct_mismatch_photos"] == 12
    assert counts["net_correct_changed_photos"] == 0
    gap = out["effects"]["matched_minus_swapped"]
    assert gap["difference_in_differences_pp"] == 0
    assert gap["disagreement_bound_pp"] == 100


def test_box_eos_and_invalid_changes_distinct_from_hits(monkeypatch):
    f = Fixture("pathways", "invalid")
    out = sh.summarize([f.run(monkeypatch, r) for r in range(4)])
    counts = out["conditions"]["swapped"]
    assert counts["eos_mismatch_photos"] == counts["invalid_mismatch_photos"] == 12
    assert counts["invalid_mismatches"] == counts["box_mismatches"] == 24
    assert counts["batched_at_limit"] == counts["eos_mismatches"] == 24
    assert counts["correct_mismatches"] == 0


@pytest.mark.parametrize("fault", ["order", "text_marker", "budget", "early", "short", "suppress", "drop"])
def test_malformed_callback_cannot_produce_receipt(monkeypatch, fault):
    f = Fixture("pathways", fault)
    with pytest.raises(ValueError):
        f.run(monkeypatch, 0, budget=16)
    assert f.model.num_media_tokens == 72 and f.switch == (True, True)


@pytest.mark.parametrize("fault", ["duplicate", "missing", "binding", "scope", "condition", "nan", "extra", "drift"])
def test_reject_invalid_merges(monkeypatch, fault):
    f = Fixture("refcoco")
    rr = [f.run(monkeypatch, r) for r in range(4)]
    if fault == "duplicate":
        rr[1] = deepcopy(rr[0])
    elif fault == "missing":
        rr.pop()
    elif fault == "binding":
        f.model.pilot["seed"] = 123
        rr[1] = f.run(monkeypatch, 1)
    elif fault == "scope":
        rr[1]["budget"] = 16
    elif fault == "condition":
        del rr[1]["conditions"]["matched"]
    elif fault == "nan":
        rr[1]["conditions"]["matched"]["absolute_iou_sum"] = float("nan")
    elif fault == "extra":
        rr[1]["conditions"]["matched"]["private key"] = 3
    elif fault == "drift":
        rr[1]["effects"]["matched_minus_swapped"]["scalar_net"] += 1
    with pytest.raises(ValueError):
        sh.summarize(rr)


@pytest.mark.parametrize("study", ["refcoco", "pathways"])
def test_optional_reuse_preserves_batch_and_switches(monkeypatch, study):
    import sys

    f = Fixture(study)
    calls = []
    def resident_reader(read, device):
        assert device.type == "cpu"
        return read

    def prepare_batch(model, processor, cases, *, gated, audit, reference):
        assert model is f.model and processor is f.processor
        assert gated == (study == "pathways") and audit != gated
        calls.append(len(cases))
        return [entry for case in cases for entry in reference(case)]

    monkeypatch.setitem(sys.modules, "textaware.refcoco_reuse",
                        NS(resident_reader=resident_reader, prepare_batch=prepare_batch))
    reused = f.run(monkeypatch, 1, budget=32, record_geometry=study == "refcoco", reuse_vision=True)
    assert calls == [2, 1]
    ordinary = f.run(monkeypatch, 1, budget=32, record_geometry=study == "refcoco")
    assert ordinary["conditions"] == reused["conditions"]
    assert ordinary["effects"] == reused["effects"]


def test_rank_cancellation_cannot_hide_tampered_totals(monkeypatch):
    f = Fixture("refcoco")
    rr = [f.run(monkeypatch, r) for r in range(4)]
    for i, sign in enumerate((1, -1)):
        rr[i]["effects"]["matched_minus_swapped"]["batched_iou_net"] += sign
    with pytest.raises(ValueError):
        sh.summarize(rr)
