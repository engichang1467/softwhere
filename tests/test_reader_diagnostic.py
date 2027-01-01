"""Tiny CPU fixtures only. No weights, source imagery, hardware or live runner."""
import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from textaware.flamingo import GatedCrossAttentionBlock
from tools import reader_diagnostic as d


def row(width=518, height=518):
    return dict(size=[width, height], image_id=1, pairs=[[0, 1]],
                expressions=[dict(ann_id=1, box=[0, 0, 120, 120]), dict(ann_id=2, box=[200, 0, 350, 120])])


def test_donors_odd_groups_and_rank_plan():
    rows = [row(), row(518, 259), row(200, 200), row(), row(400, 200)]
    donors = d.donor_map(rows)
    assert donors == [2, 4, 0, None, 1]
    assert d.arms(0) == "ABCDEFGH" and d.arms(None) == "AEFGH"
    foils = [d.partners(r) for r in rows]
    assert d.representative([3], donors, foils) == (3, 0)
    assert d.plan(rows, donors, foils, 0, "smoke") == ((0, 0), [(0, [0])])
    assert d.plan(rows, donors, foils, 0, "profile") == ((0, 0), [])
    rows = rows * 6 + rows[:2]
    donors = d.donor_map(rows)
    foils = [d.partners(r) for r in rows]
    groups = [d.plan(rows, donors, foils, rank, "measure")[1] for rank in range(4)]
    assert [len(group) for group in groups] == [8] * 4
    assert sorted(i for group in groups for i, _ in group) == list(range(32))
    for group in groups:
        for i, exprs in group:
            assert exprs == [0, 1]
            if donors[i] is not None:
                assert donors[i] != i and donors[donors[i]] == i


def test_foils_only_recorded_disjoint_in_order():
    item = row()
    item["expressions"].extend([dict(ann_id=3, box=[350, 200, 400, 300]),
                                dict(ann_id=4, box=[1, 1, 75, 75])])
    item["pairs"] = [(0, 3), (0, 2), (0, 1)]
    assert d.partners(item) == {0: [2, 1], 1: [0], 2: [0]}
    item["pairs"].append((0, 4))
    with pytest.raises(ValueError, match="bad pair"):
        d.partners(item)


def test_pr136_sites_and_fractional_target(monkeypatch):
    scores = torch.arange(1369, dtype=torch.float32).neg()
    monkeypatch.setattr(d.menu, "preview_and_teacher", lambda *_: (None, None, scores))
    item = row()
    item["expressions"][0]["box"] = [0.5, 140.1, 27.2, 167.9]
    control, targets = d.teacher_sites(None, None, item)
    expected = d.menu._draw(set(range(68, 1369)), "refcoco-engineering:1", 42, "engineering-coverage")
    assert control == sorted(list(range(68)) + expected)
    assert targets[1] == list(range(68)) + [370, 371, 407, 408]
    assert all(len(set(v)) == 72 for v in targets.values())


class FakeReader(torch.nn.Module):
    """Encode the selected source, prefix and first raster ID in three scalars."""

    def __init__(self):
        super().__init__()
        self.config = NS(llm_hidden_size=3)
        self.generation_config = NS(eos_token_id=[9])
        self.xattn_blocks = torch.nn.ModuleList([GatedCrossAttentionBlock(2, 2, dim_head=1, heads=1)])
        self.vision_encoder = None
        self.resampler = NS(extract_sites=self.extract)
        self.calls = []
        self.corrupt = False
        self.requires_grad_(False).eval()

    def extract(self, image, encoder, prefix, ids):
        return torch.tensor([image.flatten()[0], prefix.item(), ids[0, 0]]).repeat(1, 72, 1)

    def get_image_features(self, image):
        ids = torch.arange(72).flip(0)[None]
        prefix = image.flatten()[0] * 10
        return dict(media_tokens=self.extract(image, None, prefix, ids), patch_indices=ids)

    def generate(self, **kw):
        assert kw["do_sample"] is kw["use_cache"] is False and kw["max_new_tokens"] == 24
        assert ("visual_tokens" in kw) != ("pixel_values" in kw)
        assert not torch.is_grad_enabled()
        active = self.xattn_blocks[0]._pathways
        self.calls.append(active)
        ids = torch.cat([kw["input_ids"], torch.tensor([[4 if active[0] else 5, 9]])], 1)
        if not kw.get("output_logits"):
            return ids
        bad = float(self.corrupt and "pixel_values" in kw)
        return NS(sequences=ids, logits=[torch.tensor([bad]), torch.ones(1)])

    def gate_values(self):
        return {str(i): 0.0 for i in range(18)}


def fake_teacher(model, image):
    a = image.flatten()[0]
    return torch.full((1, 3, 154, 154), 3.), a * 10, torch.arange(1369, dtype=torch.float32)


def fake_tokens(*_):
    return dict(input_ids=torch.tensor([[31, 32]]), attention_mask=torch.ones(1, 2, dtype=torch.long))


@pytest.fixture
def fixtures(monkeypatch):
    def generate_image(root, item):
        return torch.full((3, 518, 518), float(item["image_id"]))

    monkeypatch.setattr(d, "pixels", generate_image)
    monkeypatch.setattr(d, "tokens", fake_tokens)
    monkeypatch.setattr(d.menu, "preview_and_teacher", fake_teacher)
    tok = NS(all_special_ids=[9], decode=lambda x, **kw: "[000,000,999,999]" if x[0] == 4 else "bad")
    return FakeReader(), NS(tokenizer=tok), generate_image(None, row())[None]


@torch.no_grad()
def test_crossed_media_order_and_preflight(fixtures):
    model, proc, image = fixtures
    media, _ = d.media_for_photo(model, image, image * 2, list(range(72)))
    assert {k: tuple(v[0, 0].tolist()) for k, v in media.items()} == {
        "A": (1, 10, 71), "B": (2, 10, 71), "C": (1, 20, 71), "D": (2, 20, 71),
        "E": (1, 10, 0), "G": (3, 10, 71), "H": (1, 10, 71),
    }
    assert media["A"] is media["H"]
    d.preflight(model, proc, image, fake_tokens())
    assert len(model.calls) == 3
    model.corrupt = True
    with pytest.raises(ValueError, match="logit drift"):
        d.preflight(model, proc, image, fake_tokens())


@torch.no_grad()
def test_measurement_schema_invalid_bypass_and_margins(fixtures, monkeypatch):
    from textaware import evaluate_refcoco

    model, proc, _ = fixtures
    observed = []

    def fake_score(model, tok, q, media, answer, *, prefill):
        assert prefill == 2
        observed.append(model.xattn_blocks[0]._pathways)
        return -1.0 if answer.startswith("[000,") else -4.0

    monkeypatch.setattr(evaluate_refcoco, "score", fake_score)
    rows = [row(), dict(row(), image_id=2)]
    foils = [d.partners(r) for r in rows]
    args = NS(seed=43, engineering=None)
    results = d.measure_photo(model, proc, None, args, torch.device("cpu"), rows, [1, 0], foils, 0, [0, 1])
    d.validate_photo(results, 43, 0, [0, 1], 1, foils[0])
    assert len(results) == 16
    assert [v["margin"] for v in results] == [3.] * 8 + [-3.] * 8
    assert observed == [x for x in model.calls for _ in range(2)]
    assert model.calls == ([(True, True)] * 7 + [(False, False)]) * 2
    assert model.xattn_blocks[0]._pathways == (True, True)
    for r in results:
        assert r["donor"] == (1 if r["arm"] in "BCD" else None)
        assert r["prediction"] == d.fb.sha([5 if r["arm"] == "H" else 4, 9])
        if r["arm"] == "H":
            assert not r["valid"] and not r["correct"] and r["iou"] == 0.
    results = d.measure_photo(model, proc, None, args, torch.device("cpu"), rows, [None, None], [{}, {}], 0, [0])
    d.validate_photo(results, 43, 0, [0], None, {})
    assert [r["arm"] for r in results] == list("AEFGH") and all(r["margin"] is None for r in results)
    with pytest.raises(ValueError):
        d.validate_photo(results[:-1], 43, 0, [0], None, {})
    with pytest.raises(ValueError):
        d.validate_photo([dict(results[0], text="forbidden"), *results[1:]], 43, 0, [0], None, {})


def tiny_batch(i):
    return [dict(seed=42, photo=i, expr=0, donor=None, arm=arm, valid=True,
                 iou=0.5, correct=True, latency_ms=1.0, prediction="a" * 64, margin=None)
            for arm in "AEFGH"]


def test_resume_committed_photos_once_and_refuse_tampering(tmp_path):
    tasks = [(0, [0]), (1, [0])]
    book = d.Receipts(tmp_path, 1, {"seed": 42}, False)
    book.append(0, tiny_batch(0), 0.2)
    assert book.rows.stat().st_mode & 0o077 == 0
    assert book.sidecar.stat().st_mode & 0o077 == 0
    with pytest.raises(ValueError):
        d.Receipts(tmp_path, 1, {"seed": 42}, False)
    with pytest.raises(ValueError):
        d.Receipts(tmp_path, 1, {"seed": 43}, True)
    book = d.Receipts(tmp_path, 1, {"seed": 42}, True)
    assert d.resume_cursor(book, tasks, 42, [None, None], [{}, {}]) == 1
    with pytest.raises(ValueError, match="duplicate"):
        book.append(0, tiny_batch(0), 0.2)
    book.append(1, tiny_batch(1), 0.3)
    book.write_sidecar(True)
    assert len(book.rows.read_text().splitlines()) == 10
    assert json.loads(book.sidecar.read_bytes())["complete"]
    book.rows.write_text(book.rows.read_text().replace('"iou":0.5', '"iou":0.6'))
    with pytest.raises(ValueError, match="changed receipt"):
        d.Receipts(tmp_path, 1, {"seed": 42}, True)


def test_interrupted_jsonl_replace_retains_committed_prefix(tmp_path, monkeypatch):
    book = d.Receipts(tmp_path, 0, {}, False)
    book.append(0, tiny_batch(0), 0.1)
    before = book.rows.read_bytes()
    old = d.atomic

    def interrupt(path, body):
        if path.suffix == ".jsonl":
            raise OSError("interrupted")
        old(path, body)

    monkeypatch.setattr(d, "atomic", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        book.append(1, tiny_batch(1), 0.2)
    resumed = d.Receipts(tmp_path, 0, {}, True)
    assert resumed.rows.read_bytes() == before
    assert [p["photo"] for p in resumed.photos] == [0]


@pytest.mark.parametrize("seed", [42, 43])
def test_terminal_pins_and_eval_only(seed, tmp_path, monkeypatch):
    raw = torch.nn.Linear(2, 2)
    head = torch.nn.Linear(2, 2).requires_grad_(False).eval()
    raw.resampler = NS(head=head)
    named = dict(raw.named_parameters())
    test_hash = d.fb.fingerprint(head)
    monkeypatch.setitem(d.SELECTORS, seed, test_hash)
    monkeypatch.setattr(d.fb.d3, "consensus", lambda *_: None)
    monkeypatch.setattr(d.fb, "check_install", lambda *_: None)
    monkeypatch.setattr(torch.optim, "AdamW", lambda *a, **kw: pytest.fail("optimizer"))

    def setup(ns, ctx):
        assert ns.seed == seed and ns.mode == "cold" and ns.until == 128
        return raw, "proc", named, test_hash, "unused"

    def checkpoint(folder, params, number, frozen, pins):
        assert number == seed and folder == tmp_path / f"seed-{seed}"
        assert params is named and not raw.training and not any(p.requires_grad for p in params.values())
        assert pins == d.TERMINAL[seed] and pins["start"] == 128
        assert pins["pointer"] != pins["checkpoint"] and all(
            len(pins[k]) == 64 for k in ("pointer", "checkpoint"))
        return {"step": 8192}, {"update": 128}

    monkeypatch.setattr(d.fb, "setup", setup)
    monkeypatch.setattr(d.fb, "read_checkpoint", checkpoint)
    args = NS(mode="smoke", readers=tmp_path)
    assert d.restore(args, None, seed) == (raw, "proc")
    monkeypatch.setitem(d.SELECTORS, seed, "0" * 64)
    with pytest.raises(ValueError, match="selector"):
        d.restore(args, None, seed)


def test_profile_one_native_call_without_scores(fixtures, monkeypatch, tmp_path):
    model, proc, _ = fixtures
    rows = [row() for _ in range(8)]
    data = rows, d.donor_map(rows), [d.partners(r) for r in rows]
    monkeypatch.setattr(d, "restore", lambda *a: (model, proc))
    monkeypatch.setattr(d, "check_frozen", lambda *_: None)
    monkeypatch.setattr(d, "decode", lambda *a: pytest.fail("scoring in profile"))
    monkeypatch.setattr(d.fb, "source_digest", lambda: "a" * 64)
    monkeypatch.setattr(d.fb.train, "all_reduce_sum", lambda t: t * 4)
    ctx = NS(rank=0, world_size=4, is_main=True, device=torch.device("cpu"))
    args = NS(seed=42, engineering=None, mode="profile", profile_dir=tmp_path / "profile-capture",
              output=tmp_path, resume=False)
    events = []

    def steps(context, path, fn):
        assert context is ctx and path == args.profile_dir and len(model.calls) == 3
        assert fn() is None
        events.append(len(model.calls))

    monkeypatch.setitem(sys.modules, "tools.reader_telemetry", NS(profile_steps=steps))
    d.run_seed(args, ctx, data, None)
    assert events == [4] and not list(tmp_path.rglob("*.jsonl"))
    sidecar = json.loads((tmp_path / "profile/seed-42/rank-0.json").read_bytes())
    assert sidecar["complete"] and len(sidecar["identity"]["gates"]) == 18
    assert sidecar["identity"]["representative"] == [0, 0]


def test_cli_stops_on_shared_directories_or_unsupported_modes(tmp_path):
    paths = ("readers", "heads", "teacher", "cache", "data", "engineering")
    args = [s for name in paths for s in ("--" + name, str(tmp_path / name))]
    good = args + ["--output", str(tmp_path / "diagnostic")]
    assert d.parse(good + ["--mode", "measure"]).seed is None
    with pytest.raises(ValueError):
        d.parse(args + ["--mode", "measure", "--output", str(tmp_path / "readers/out")])
    with pytest.raises(ValueError):
        d.parse(good + ["--mode", "profile", "--resume"])
    with pytest.raises(SystemExit):
        d.parse(good + ["--mode", "fit"])


def test_measure_complete_rank_and_reuse(tmp_path, fixtures, monkeypatch):
    from textaware import evaluate_refcoco

    model, proc, _ = fixtures
    rows = [dict(row(), image_id=i + 1) for i in range(8)]
    data = rows, d.donor_map(rows), [d.partners(r) for r in rows]
    monkeypatch.setattr(d, "restore", lambda *a: (model, proc))
    monkeypatch.setattr(d, "check_frozen", lambda *_: None)
    monkeypatch.setattr(evaluate_refcoco, "score", lambda *a, **kw: -1.)
    monkeypatch.setattr(d.fb, "source_digest", lambda: "a" * 64)
    monkeypatch.setattr(d.fb.train, "all_reduce_sum", lambda t: t * 4)
    ctx = NS(rank=1, world_size=4, is_main=False, device=torch.device("cpu"))
    args = NS(seed=43, engineering=None, mode="measure", output=tmp_path, resume=False)
    d.run_seed(args, ctx, data, None)
    path = tmp_path / "measure/seed-43/rank-1.jsonl"
    original = path.read_bytes()
    records = [json.loads(line) for line in original.splitlines()]
    assert len(records) == 32 and {r["photo"] for r in records} == {1, 5}
    assert all(r["seed"] == 43 and r["margin"] == 0. for r in records)
    assert all(r["donor"] == (r["photo"] - 1 if r["arm"] in "BCD" else None) for r in records)
    assert json.loads(path.with_suffix(".json").read_bytes())["complete"]
    args.resume = True
    monkeypatch.setattr(d, "measure_photo", lambda *a: pytest.fail("duplicate photo"))
    d.run_seed(args, ctx, data, None)
    assert path.read_bytes() == original
    path.write_bytes(b"".join(original.splitlines(keepends=True)[:16]))
    with pytest.raises(ValueError, match="partial"):
        d.Receipts(path.parent, 1, json.loads(path.with_suffix(".json").read_bytes())["identity"], True)
