"""Exercise the benchmark driver with synthetic rank-local results, no services or model."""

from contextlib import nullcontext
from hashlib import sha256
import json
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from textaware import step_trials
from tools import measure_textaware_step as driver


_PRIVATE = "synthetic-private-caption"
_START = "a" * 64


def _digest(rows, **kwargs):
    return sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


@pytest.fixture
def run(tmp_path, monkeypatch):
    out = tmp_path / "result"
    out.mkdir()
    args = ["--pilot", str(tmp_path / "pilot"), "--output", str(out),
            "--lookwhere-checkpoint", str(tmp_path / "models" / "teacher.pt"),
            "--sock-dir", str(tmp_path / "socket"), "--cache-dir", str(tmp_path / "cache"),
            "--data-dir", str(tmp_path / "data")]
    ctx = NS(rank=1, is_main=False, device=NS(type="tpu"), enabled=True, world_size=4)
    design = [[tuple(range(i, i + 64)) for i in range(r * 448, (r + 1) * 448, 64)] for r in range(4)]
    step = NS(raw=NS(image_token_id=7), tokenizer=NS(pad_token_id=0), dataset=range(558115),
              device=ctx.device, optimizer=object(), restore=Mock(), info={})

    def build(options, context):
        step.info = dict(seed=options.seed, arm="C", epoch=0, updates=128, sample_count=len(step.dataset),
                         checkpoint_sha256="1" * 64, selector_sha256="2" * 64, teacher_sha256="3" * 64)
        return step

    def measure(step, ctx, sock, indices, path, window, *, audit):
        assert indices == design[ctx.rank][window]
        return NS(record=dict(path=path, window=window, input_sha256=_digest(indices), elapsed_s=1.,
                              start_sha256=_START, end_sha256="b" * 64),
                  predicted=_PRIVATE if audit else None, after=_PRIVATE, sites=_PRIVATE)

    def compare(ref, result):
        assert ref.predicted and result.predicted and ref.record["path"] == "native"
        assert ref.record["window"] == result.record["window"]
        return dict(exact=True, reference=ref.record.get("sequence"))

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setattr(driver, "dist", NS(barrier=Mock()))
    monkeypatch.setattr(driver, "gc", NS(collect=Mock()))
    for name, fn in dict(init_distributed=Mock(return_value=ctx), cleanup_distributed=Mock(),
                         _consensus=Mock(), synchronize=Mock(), build_step=Mock(side_effect=build),
                         rank_windows=Mock(return_value=design), measure=Mock(side_effect=measure),
                         compare=Mock(side_effect=compare), input_sha256=_digest,
                         source=Mock(side_effect=lambda s, c, sock, rows, path: iter(rows)),
                         validate_single_image=Mock(), state_hash=Mock(return_value=_START),
                         capture_step=Mock(), component_probe=Mock(return_value={"active": 5})).items():
        monkeypatch.setattr(driver, name, fn)

    def main(mode, candidate=None, seed=42, extra=()):
        option = ["--candidate", candidate] if candidate else []
        driver.main([*args, "--seed", str(seed), "--mode", mode, *option, *extra])

    return NS(main=main, out=out, ctx=ctx, step=step, design=design)


@pytest.mark.parametrize("mode,candidate,seed,extra", [
    ("smoke", None, 41, ()), ("smoke", None, 42, ("--arm", "D")),
    ("recovery", "ray", 43, ()), ("profile", None, 43, ()), ("profile", "b16", 42, ()),
    ("screen", "deferred", 42, ()), ("pairs", "native", 43, ()), ("pairs", None, 42, ()),
])
def test_wrong_trial_rejected_before_init(run, mode, candidate, seed, extra):
    with pytest.raises((SystemExit, ValueError)):
        run.main(mode, candidate, seed, extra)
    driver.init_distributed.assert_not_called()


@pytest.mark.parametrize("mode", ["smoke", "recovery", "components"])
def test_separate_preflights(run, mode):
    run.main(mode)
    report = json.loads((run.out / "rank-1.json").read_text())
    assert report["source"]["order_sha256"] == _digest(run.design)
    assert report["input_sha256"] == _digest(run.design[1][0])
    assert driver.measure.call_count == driver.compare.call_count == int(mode == "smoke")
    paths = [call.args[-1] for call in driver.source.call_args_list]
    if mode == "components":
        assert paths == ["native"] and run.step.restore.call_count == 1
        driver.component_probe.assert_called_once_with(run.step, run.design[1][0][0], run.ctx)
    else:
        assert paths == ["native", "ray", "ray"] and run.step.restore.call_count == 2
        assert report["verified_rows"] == 64 and driver.validate_single_image.call_count == 3 * 64
    driver.cleanup_distributed.assert_called_once()


@pytest.mark.parametrize("fault", ["ray_reorder", "restore", "smoke_input", "smoke_state"])
def test_recovery_mismatch_stops_before_receipts(run, fault):
    rows = run.design[1][0]
    if fault == "ray_reorder":
        driver.source.side_effect = [rows, rows, rows[::-1]]
    elif fault == "restore":
        driver.state_hash.side_effect = [_START, "f" * 64]
    else:
        driver.measure.side_effect = None
        driver.measure.return_value = NS(record=dict(input_sha256=_digest(rows), start_sha256=_START))
        field = "input_sha256" if fault == "smoke_input" else "start_sha256"
        driver.measure.return_value.record[field] = "f" * 64
    with pytest.raises(ValueError, match="inputs differ|starting state|restore drift"):
        run.main("smoke")
    assert not list(run.out.iterdir())
    driver.cleanup_distributed.assert_called_once()


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("mode,candidate", [("screen", None), ("screen", "b4"), ("pairs", "deferred")])
def test_fresh_timing_and_reference_isolation(run, capsys, monkeypatch, seed, mode, candidate):
    run.ctx.rank, run.ctx.is_main = 0, True
    monkeypatch.setattr(driver, "seal", Mock())  # Other ranks are exercised separately.
    run.main(mode, candidate, seed)
    driver.source.assert_not_called()
    driver.build_step.assert_called_once()
    records = json.loads((run.out / "rank-0.json").read_text())["records"]
    journal = (run.out / "journal-0.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in journal] == records
    if mode == "pairs":
        first = ("native", candidate) if seed == 42 else (candidate, "native")
        expected = [("warm" if w == 0 else "pair", w, p)
                    for w in range(7) for p in (first if w == 0 or w % 2 else first[::-1])]
    else:
        order = ["host", "resident", "ray", "deferred", "fixed"]
        paths = ["native", candidate] if candidate else ["native", *(order if seed == 42 else order[::-1])]
        expected = [(phase, 0, path) for path in paths for phase in ("warm", "screen")]
        if not candidate:
            expected.append(("repeat", 0, "native"))
    assert [(r["phase"], r["window"], r["path"]) for r in records] == expected
    for i, (call, row) in enumerate(zip(driver.measure.call_args_list, records, strict=True)):
        assert row["sequence"] == i and call.kwargs["audit"] == (row["phase"] != "warm")
        if row["phase"] == "warm":
            assert "comparison" not in row
        else:
            ref = expected.index(("pair", row["window"], "native")) if mode == "pairs" else 1
            assert row["comparison"]["reference"] == ref
    output = capsys.readouterr()
    assert _PRIVATE not in output.out + output.err + "".join(p.read_text() for p in run.out.iterdir())


def test_cold_restore_failure_precedes_loading_or_journal(run, monkeypatch):
    # Enter the real trial up to the first restore. A fresh timing process must
    # never run recovery, prime the stream or advance to the second treatment.
    run.step.restore.side_effect = RuntimeError("restore failed")
    monkeypatch.setattr(driver, "measure", step_trials.measure)
    with pytest.raises(RuntimeError, match="restore failed"):
        run.main("pairs", "ray", seed=43)
    run.step.restore.assert_called_once_with()
    driver.source.assert_not_called()
    driver.cleanup_distributed.assert_called_once()
    assert not list(run.out.iterdir())


@pytest.mark.parametrize("fault", ["offline", "world_size", "rank_digest", "profile"])
def test_failed_attempt_has_no_receipt(run, monkeypatch, fault):
    if fault == "offline":
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    elif fault == "world_size":
        run.ctx.world_size = 2
    elif fault == "rank_digest":
        driver._consensus.side_effect = [None, ValueError("rank mismatch")]
    else:
        monkeypatch.setattr(driver, "profile", Mock(side_effect=ValueError("capture failed")))
    with pytest.raises(ValueError, match="frozen inputs|four TPU ranks|rank mismatch|capture failed"):
        run.main("profile", "native") if fault == "profile" else run.main("screen")
    assert driver.cleanup_distributed.call_count == int(fault != "offline")
    assert not list(run.out.iterdir())


def test_partial_rank_cannot_be_overwritten(run):
    path = run.out / "rank-1.json"
    path.write_text("incomplete")
    with pytest.raises((FileExistsError, ValueError)):
        run.main("recovery")
    assert path.read_text() == "incomplete" and not (run.out / "complete.json").exists()


def test_changed_pair_order_never_completes_or_journals_half_pair(run, monkeypatch):
    original = driver.measure.side_effect

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        if result.record["window"] == 2 and result.record["path"] == "native":
            result.record["input_sha256"] = _digest(args[3][::-1])
        return result

    monkeypatch.setattr(driver, "measure", changed)
    with pytest.raises(ValueError, match="input changed"):
        run.main("pairs", "ray")
    journal = (run.out / "journal-1.jsonl").read_text().splitlines()
    assert [json.loads(row)["window"] for row in journal] == [0, 0, 1, 1]
    assert not list(run.out.glob("*.json"))


@pytest.mark.parametrize("bad", ["arm", "seed", "candidate", "order_sha256", "rank", None])
def test_seal_all_four_and_refuse_resume(run, bad):
    for r in (3, 2, 1):
        run.ctx.rank = r
        run.main("recovery")
    path = run.out / "rank-2.json"
    if bad:
        row = json.loads(path.read_text())
        (row if bad == "rank" else row["source"])[bad] = dict(rank=1, seed=43, arm="A").get(bad, "ray")
        path.write_text(json.dumps(row))
    run.ctx.rank, run.ctx.is_main = 0, True
    if bad:
        with pytest.raises(ValueError, match="source"):
            run.main("recovery")
        assert not (run.out / "complete.json").exists()
        return
    run.main("recovery")
    proof = json.loads((run.out / "complete.json").read_text())
    assert proof["rank_sha256"] == [
        sha256((run.out / f"rank-{r}.json").read_bytes()).hexdigest() for r in range(4)]
    with pytest.raises(ValueError, match="fresh"):
        run.main("recovery")
    assert driver.init_distributed.call_count == 4


@pytest.mark.parametrize("candidate,failure", [("deferred", None), ("b8", None), ("fixed", None),
                                                ("native", "seal"), ("native", "peer")])
def test_profile_tail_and_seal_failure(run, monkeypatch, candidate, failure):
    rank = 2 if failure == "peer" else 0
    ctx = NS(device=torch.device("cpu"), rank=rank, is_main=rank == 0)
    size = driver.width(candidate)
    count = 64 // size
    step = run.step
    step.info = dict(seed=42, arm="C")
    step.trainable = [NS(grad=torch.ones(1))]
    step.ddp, step.scaler = Mock(), object()
    trace = NS(step_context=Mock(side_effect=lambda *a, **kw: nullcontext()))
    capture = Mock(return_value=nullcontext(trace))
    monkeypatch.setitem(sys.modules, "wandb_xprof", NS(XProfCapture=capture))
    driver.source.side_effect = None
    driver.source.return_value = list(range(count))
    monkeypatch.setattr(driver, "to_device", lambda batch, device: batch)
    monkeypatch.setattr(driver, "valid_count", Mock())
    backward = Mock(return_value=(torch.tensor(1.), torch.tensor(.1), None, None))
    monkeypatch.setattr(driver, "backward_microbatch", backward)
    seal_error = ValueError("bad trace") if failure == "seal" else None
    monkeypatch.setattr(driver, "_seal", Mock(side_effect=seal_error))
    reduce_flag = Mock(side_effect=lambda flag: flag + int(failure == "peer"))
    monkeypatch.setattr(driver, "all_reduce_sum", reduce_flag)
    args = NS(candidate=candidate, output=run.out, sock_dir=run.out / "socket")
    error = {"seal": ValueError, "peer": RuntimeError}
    with pytest.raises(error[failure], match="bad trace|verification failed") if failure else nullcontext():
        receipt = driver.profile(args, step, ctx, run.design[rank][0])
        assert receipt["optimizer_updates"] == 0 and receipt["active"] == 5
    assert reduce_flag.call_args.args[0].item() == int(failure == "seal")
    assert capture.call_args.args == (ctx.device, f"textaware_C_r{rank}", 8)
    assert capture.call_args.kwargs["start_step"] == 3 and capture.call_args.kwargs["active_steps"] == 5
    assert capture.call_args.kwargs["profile_dir"] == run.out / "profile" / f"rank-{rank}"
    step.restore.assert_called_once_with()
    assert driver._seal.call_count == int(ctx.is_main)
    step.ddp.zero_grad.assert_called_once_with(set_to_none=True)
    assert driver.validate_single_image.call_count == (8 if candidate == "fixed" else 0)
    assert [(c.args[0], c.kwargs["label"]) for c in trace.step_context.call_args_list] == [
        (i, f"textaware_C_r{rank}") for i in range(3, 8)]
    assert [c.args[1] for c in backward.call_args_list] == list(range(count - 8, count))
    for i, call in enumerate(backward.call_args_list, count - 8):
        assert call.kwargs == dict(batch_per_rank=size, micro=i, grad_acc_steps=count,
                                   no_sync=candidate == "deferred", fixed_media=candidate == "fixed",
                                   scaler=step.scaler)

def test_reject_existing_partial_journal(run):
    log = run.out / "journal-1.jsonl"
    log.write_text("old-partial")
    with pytest.raises(FileExistsError):
        run.main("screen")
    assert log.read_text() == "old-partial" and driver.measure.call_count == 0


@pytest.mark.parametrize("seed", [42, 43])
def test_native_bridge_compares_adjacent_fresh_restores(run, seed):
    run.main("bridge", seed=seed)
    out = (run.out / "rank-1.json").read_text()
    assert _PRIVATE not in out
    rows = json.loads(out)["records"]
    assert [r["phase"] for r in rows] == ["cold", "warm", "repeat"]
    assert [r["comparison"]["reference"] for r in rows] == [0, 0, 1]
    assert all(r["window"] == 0 and r["path"] == "native" for r in rows)
    assert driver.measure.call_count == 3
    assert all(x.kwargs["audit"] is True for x in driver.measure.call_args_list)


def test_native_bridge_disallows_candidates(run):
    with pytest.raises(SystemExit):
        run.main("bridge", candidate="fixed")
