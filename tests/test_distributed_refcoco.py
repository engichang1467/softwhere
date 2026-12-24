"""CPU-only, synthetic RefCOCO driver checks. No process group, real checkpoints or traces."""

from contextlib import contextmanager
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
from textaware import distributed_refcoco as driver


def _rows(n=9):
    result = []
    for i in range(n):
        pairs = 4 if i == 0 else 1
        refs = [dict(text=f"private-{i}-{j}", box=[j, j, j+1, j+1]) for j in range(2*pairs)]
        result.append(dict(split="development", sha256=f"{i:064x}", size=[90+i, 100], image_id=i,
                           expressions=refs, pairs=[[2*j, 2*j+1] for j in range(pairs)]))
    return result


def _args(tmp_path, *args):
    return driver.parse(["--output", str(tmp_path/"out"), "--pilot", "mockpilot", "--data-dir", "mockdata",
                         "--lookwhere-checkpoint", "mockteacher", "--update", "128", "--batch-size", "3",
                         "--seeds", "42", "--arms", "D", *args])


def _ctx(rank):
    return SimpleNamespace(rank=rank, is_main=rank == 0, device=torch.device("cpu"))


def _read(i):
    return torch.full((3, 4, 4), float(i))


def _record(good):
    return dict(correct=good, valid=True, iou=float(good), at_limit=False, bad_syntax=False,
                bad_extent=False, outside_image=False, margin_nats=-0.25 if not good else 1.0)


def _records(cases, reg):
    return [[(ref, label, _record(case["image"].flatten()[0].item() == 0))
             for ref in case["refs"] for label in driver._conditions(reg)] for case in cases]


@pytest.fixture
def runner(tmp_path, monkeypatch):
    args = _args(tmp_path)
    data = driver.panel(_rows(), args.split)
    reg = dict(study=args.study, tags=["42-D"], batch_size=3, budget=72, split=args.split, limit=None,
               pairs=12, update=args.update, audit="abc", checkpoints={"42-D": "123"})
    stats = dict(restore=0, batches=[], parity=[])

    def restore(*args):
        stats["restore"] += 1
        return object(), object()

    def decoder(model, processor, cases):
        assert not torch.is_grad_enabled()
        stats["batches"].append(len(cases))
        stats["parity"].append([case["parity"] for case in cases])
        return _records(cases, reg)

    monkeypatch.setattr(driver, "restore", restore)
    monkeypatch.setattr(driver, "seed_all", lambda *_: None)
    return args, data, reg, decoder, stats


@pytest.mark.parametrize("args", [
    ["--split", "val"], ["--split", "testB"], ["--split", "fit"], ["--limit", "3"],
    ["--arms", "A"], ["--seeds", "42", "42"], ["--batch-size", "0"], ["--update", "0"],
    ["--mode", "profile", "--arms", "B", "D"], ["--decoder", "os:system"],
    ["--mode", "profile", "--resume"], ["--profile-phase", "batch"],
])
def test_parse_fails_before_inputs(tmp_path, args):
    with pytest.raises(SystemExit):
        _args(tmp_path, *args)


def test_hash_subset_keeps_original_donor_and_never_reads_predictions():
    rows = _rows(15)
    full = driver.panel(rows, "development")
    part = driver.panel(rows, "development", 7)
    assert full[2] == part[2] and len(part[1]) == 7
    assert sorted(part[2]) == list(range(15))
    for i in part[1]:
        assert full[2][i] != i
    assert np.array_equal(part[3], np.unique(full[3][part[1]], return_inverse=True)[1])
    reordered = driver.panel(rows[::-1], "development", 7)
    for data in (part, reordered):
        assert {data[0][j]["image_id"] for j in data[1]} == set(part[1])
    rows[4]["split"] = "val"
    with pytest.raises(ValueError, match="split"):
        driver.panel(rows, "development", 4)


@pytest.mark.parametrize("bad", [[0, 0], [0, 1], [-1, 3], [True, 3], [2, 22]])
def test_corrupt_pairs(bad):
    rows = _rows()
    rows[0]["pairs"][1] = bad
    with pytest.raises(ValueError, match="pairs"):
        driver.panel(rows, "development")


def test_work_partition_and_input_dedup(runner):
    _, data, _, _, _ = runner
    all_tasks = []
    for rank in range(4):
        for batch in driver.batches(data, rank, 3):
            assert 1 <= len(batch) <= 3
            assert all(i % 4 == rank for i, _ in batch)
            all_tasks.extend(batch)
    assert sorted(all_tasks) == [(i, j) for i in range(9) for j in range(len(data[0][i]["pairs"]))]
    loads = []

    def read(i):
        loads.append(i)
        return _read(i)

    cases = driver._cases(data, all_tasks[:3], read, "cpu", True)
    assert loads == [0, data[2][0]]
    assert cases[0]["image"] is cases[2]["image"]
    assert cases[0]["wrong_image"] is cases[1]["wrong_image"]
    assert cases[0]["row"] == {"size": [90, 100]}
    assert [c["parity"] for c in cases] == [True, False, False]


@pytest.mark.parametrize("study", ["pathways", "refcoco"])
def test_uneven_shards_complete_and_idempotent(runner, study):
    args, data, reg, decoder, stats = runner
    reg["study"] = study
    args.study = study
    for rank in range(4):
        driver._score(args, _ctx(rank), "42-D", None, data, reg, decoder, _read)
    assert stats["restore"] == 4 and sum(stats["batches"]) == 12 and max(stats["batches"]) == 3
    assert sum(map(sum, stats["parity"])) == 4
    report = driver._merge(args.output, data, reg)
    assert report["means"]["42-D"]["matched"]["correct"] == pytest.approx(1/9)
    assert report["decodes"] == 24*len(driver._conditions(reg))
    assert "private-" not in json.dumps(report)
    assert all("private-" not in f.read_text() for f in args.output.rglob("*.json"))
    args.resume = True
    for rank in range(4):
        driver._score(args, _ctx(rank), "42-D", None, data, reg, None, _read)
    assert stats["restore"] == 4


def test_interruption_resumes_only_missing_batches(runner):
    args, data, reg, decoder, stats = runner

    def stop(model, processor, cases):
        if stats["batches"]:
            raise RuntimeError("interrupted")
        return decoder(model, processor, cases)

    with pytest.raises(RuntimeError, match="interrupted"):
        driver._score(args, _ctx(0), "42-D", None, data, reg, stop, _read)
    assert stats["batches"] == [3]
    with pytest.raises(ValueError, match="rank coverage"):
        driver._merge(args.output, data, reg)
    args.resume = True
    driver._score(args, _ctx(0), "42-D", None, data, reg, decoder, _read)
    assert stats["batches"] == [3, 3] and sum(map(sum, stats["parity"])) == 2
    paths = sorted(args.output.rglob("batch-*.json"))
    paths[1].write_bytes(paths[0].read_bytes())
    with pytest.raises(ValueError, match="damaged"):
        driver._score(args, _ctx(0), "42-D", None, data, reg, decoder, _read)


@pytest.mark.parametrize("corrupt", ["order", "status", "swap", "nan", "sham", "truncated", "extra"])
def test_bad_batch_never_committed(runner, corrupt):
    args, data, reg, decoder, _ = runner

    def broken(*values):
        rows = decoder(*values)
        first = rows[0]
        if corrupt == "order":
            first.reverse()
        if corrupt == "status":
            first[0][2]["correct"] = False
        if corrupt == "swap":
            first[5][2]["margin_nats"] = 0
        if corrupt == "nan":
            first[1][2]["margin_nats"] = float("nan")
        if corrupt == "sham":
            first[8][2]["margin_nats"] = 0
        if corrupt == "truncated":
            rows.pop()
        if corrupt == "extra":
            first.append(first[0])
        return rows

    with pytest.raises(ValueError):
        driver._score(args, _ctx(0), "42-B", None, data, reg, broken, _read)
    assert not list(args.output.rglob("*.json"))


def test_fresh_turns_and_registration_isolation(runner):
    args, data, reg, decoder, _ = runner
    with driver._workspace(args, _ctx(0), reg) as first:
        assert first.is_dir()
        for rank in range(4):
            with driver.owner_turn(first, rank, rank, "fixture") as active:
                assert active
                driver._score(args, _ctx(rank), "42-D", None, data, reg, decoder, _read)
            with driver.owner_turn(first, rank, (rank+1) % 4, "fixture") as active:
                assert not active
    args.resume = True
    with driver._workspace(args, _ctx(0), reg) as again:
        assert again.is_dir() and again != first and not list(again.iterdir())
    with pytest.raises(ValueError, match="registrations"):
        with driver._workspace(args, _ctx(0), dict(reg, update=129)):
            pytest.fail("Stale scores must not be accepted")


@pytest.mark.parametrize("mode", ["missing", "extra", "wrong", "damage"])
def test_readback_rejects_bad_shards(runner, mode):
    args, data, reg, decoder, _ = runner
    for rank in range(4):
        driver._score(args, _ctx(rank), "42-D", None, data, reg, decoder, _read)
    first, second = sorted(args.output.rglob("batch-000000.json"))[:2]
    if mode == "missing":
        first.unlink()
    elif mode == "extra":
        first.with_name("batch-000099.json").write_bytes(first.read_bytes())
    elif mode == "wrong":
        second.write_bytes(first.read_bytes())
    else:
        receipt = json.loads(first.read_text())
        receipt["values"][0][0][0] += 0.5
        first.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        driver._merge(args.output, data, reg)


def test_protocol_rejects_cross_split_before_restore(runner, monkeypatch):
    args, data, _, decoder, _ = runner
    monkeypatch.setattr(driver, "digest", lambda _: "a"*64)
    config = dict(dataset="refcoco", manifest="a"*64, engineering=True)
    monkeypatch.setattr(driver, "checkpoint_spec", lambda *a, **k: (None, None, {}, 21, config))
    with pytest.raises(ValueError, match="split"):
        driver._register(args, data, decoder)
    config["engineering"] = False
    reg, _ = driver._register(args, data, decoder)
    assert reg["tags"] == ["42-D"] and reg["pairs"] == 12
    assert reg["panel"] != driver._register(args, driver.panel(_rows(10), "development"), decoder)[0]["panel"]
    assert "private-" not in json.dumps(reg)


def test_operational_fallback_and_callback_contract(tmp_path):
    args = _args(tmp_path)
    assert driver._adapter(args) is driver.decode_batch
    args.study = "refcoco"
    assert driver._adapter(args) is driver.native_batch
    args.decoder = "textaware.distributed_refcoco:decode_batch"
    assert driver._adapter(args) is driver.decode_batch
    args.decoder = "textaware.distributed_refcoco:_read"
    with pytest.raises(TypeError):
        driver._adapter(args)


@pytest.mark.parametrize("phase", ["prefill", "batch"])
@pytest.mark.parametrize("drift", [True, False])
def test_standalone_profile_windows_and_drift(runner, monkeypatch, phase, drift):
    args, data, reg, decoder, _ = runner
    args.mode, args.profile_phase = "profile", phase
    reg["batch_size"] = 1
    events = []

    class Trace:
        def __init__(self, device, name, steps, **kwargs):
            assert (device.type, name, steps) == ("cpu", "textaware_D_r2", 8)
            assert kwargs["enabled"] and kwargs["start_step"] == 3 and kwargs["active_steps"] == 5
            assert kwargs["profile_dir"] == args.output/"rank-2"

        def __enter__(self):
            assert events == ["run"]*3
            return self

        def __exit__(self, *args):
            pass

        @contextmanager
        def step_context(self, i, label):
            assert label == "textaware_D_r2"
            events.append(i)
            yield

    def native(**kwargs):
        assert kwargs["use_cache"] is False and kwargs["logits_to_keep"] == 1
        events.append("run")
        return SimpleNamespace(patch_indices=torch.zeros(1, 72),
                               logits=torch.ones(1, 1, 4) * int(drift and events.count("run") > 7))

    def fake(model, processor, cases):
        events.append("run")
        assert len(cases) == 1 and not cases[0]["parity"]
        values = decoder(model, processor, cases)
        if drift and events.count("run") > 7:
            # Preserve the pair mean, but change both individual outcomes.
            values[0][4][2]["margin_nats"] += 3
            values[0][len(driver._conditions(reg))+4][2]["margin_nats"] -= 3
        return values

    monkeypatch.setattr(driver, "restore", lambda *_: (native, None))
    monkeypatch.setattr(driver, "XProfCapture", Trace)
    monkeypatch.setattr(driver, "prompt", lambda *a, **k: dict(input_ids=torch.tensor([1, 2])))
    inputs = (args, _ctx(2), "42-D", None, data, reg, fake, _read)
    if drift:
        with pytest.raises(ValueError, match="Unstable"):
            driver._profile(*inputs)
    else:
        driver._profile(*inputs)
    assert events == ["run"]*3 + [v for i in range(3, 8) for v in (i, "run")]
    assert not args.output.exists()


def test_reuse_requires_real_first_batch_on_every_restore_and_is_counted(runner):
    args, data, reg, decoder, _ = runner
    reg["decoder"] = "batched"
    flags = []

    def checked(model, processor, cases, *, reuse=False):
        flags.append((len(cases), reuse))
        assert reuse != any(c["parity"] for c in cases)
        return decoder(model, processor, cases)

    for rank in range(4):
        driver._score(args, _ctx(rank), "42-D", None, data, reg, checked, _read)
    assert flags == [(3, False), (3, True), (2, False), (2, False), (2, False)]
    report = driver._merge(args.output, data, reg)
    assert report["outcomes"] == 360 and report["invariant_copies"] == 24 and report["decodes"] == 336
    args.resume = True
    (args.output/"42-D"/"rank-0"/"batch-000001.json").unlink()
    driver._score(args, _ctx(0), "42-D", None, data, reg, checked, _read)
    assert flags[-1] == (3, False)
    assert driver._merge(args.output, data, reg)["invariant_copies"] == 0


def test_source_invariance_fails_on_each_mismatched_replica(runner):
    args, data, reg, decoder, _ = runner
    cases = driver._cases(data, [(0, 0)], _read, "cpu", True)
    names = driver._conditions(reg)
    for label in driver.REPEAT:
        output = _records(cases, reg)
        output[0][names.index(label)][2]["margin_nats"] += 0.01
        with pytest.raises(ValueError, match="control mismatch"):
            driver._outcomes(output, cases, names, "D")


@pytest.mark.parametrize("extra", [
    ["--parallel-score", "--mode", "profile", "--profile-phase", "batch"],
    ["--scalar-shadow"],
    ["--reuse-vision"],
    ["--scalar-shadow", "--decoder", "batched", "--mode", "profile", "--batch-size", "1"],
])
def test_separate_score_protocol_options(tmp_path, extra):
    with pytest.raises(SystemExit):
        _args(tmp_path, *extra)


def test_shadow_is_explicit_and_keeps_strict_default(tmp_path):
    a = _args(tmp_path, "--decoder", "batched")
    b = _args(tmp_path, "--decoder", "batched", "--parallel-score", "--scalar-shadow", "--reuse-vision")
    assert not (a.scalar_shadow or a.reuse_vision or a.parallel_score)
    assert b.scalar_shadow and b.reuse_vision and b.parallel_score


def test_numeric_shadow_never_retains_tokens():
    target = [0, 0, 12, 9]
    frame = SimpleNamespace(parse=lambda s: (target if s == "hit" else None, None))
    entry = dict(frame=frame, ref=dict(box=target))
    tok = SimpleNamespace(decode=lambda ids, **kwargs: "hit")
    out = driver._disagreement(entry, tok, [22], dict(tokens=[49], text="miss"))
    assert out == dict(tokens=True, box=True, correct=True, abs_iou=1.)
    with pytest.raises(ValueError):
        driver._disagreement(entry, tok, [], dict(tokens=[], text="miss"))


def test_shadow_only_samples_first_pair_per_rank_and_survives_resume(runner):
    args, data, reg, decoder, stats = runner
    reg.update(scalar_shadow=True, study="refcoco")

    def observe(model, processor, cases):
        for c in cases:
            if c["parity"]:
                c["shadow"] = {name: [dict(tokens=True, box=True, correct=bool(i), abs_iou=.1)
                                       for i in range(2)] for name in ("matched", "swapped")}
        return decoder(model, processor, cases)

    for rank in range(4):
        driver._score(args, _ctx(rank), "42-D", None, data, reg, observe, _read)
    out = driver._merge(args.output, data, reg)
    assert out["recipients"] == 24
    assert out["scalar_shadow"]["42-D"]["swapped"] == dict(
        recipients=8, tokens=8, box=8, correct=4, abs_iou=pytest.approx(.8))
    args.resume = True
    driver._score(args, _ctx(0), "42-D", None, data, reg, None, _read)
    receipt = args.output/"42-D"/"rank-0"/"batch-000000.shadow"
    before = json.loads(receipt.read_text())
    before["pairs"]["swapped"][0]["box"] = False
    receipt.write_text(json.dumps(before))
    with pytest.raises(ValueError, match="shadow"):
        driver._score(args, _ctx(0), "42-D", None, data, reg, None, _read)
    with pytest.raises(ValueError, match="shadow"):
        driver._merge(args.output, data, reg)


@pytest.mark.parametrize("fault", ["empty", "condition", "boolean", "range"])
def test_reject_invalid_shadow_evidence(tmp_path, fault):
    record = {name: [dict(tokens=False, box=False, correct=False, abs_iou=0.)
                     for i in range(2)] for name in ("matched", "swapped")}
    if fault == "empty":
        record["matched"].pop()
    if fault == "condition":
        del record["swapped"]
    if fault == "boolean":
        record["swapped"][1]["tokens"] = 0
    if fault == "range":
        record["matched"][0]["abs_iou"] = 1.1
    with pytest.raises(ValueError, match="shadow"):
        driver._shadow(tmp_path/"part.json", "bind", record)
