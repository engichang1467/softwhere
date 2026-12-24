"""Synthetic producer-style aggregate receipts. No saved predictions or model state."""
import hashlib
import json
from copy import deepcopy

import pytest

from tools import report_refcoco_parity as report


def _hash(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def _restart(retry=False):
    checkpoints = []
    for u in range(1, 5):
        side = {k + "_sha256": _hash((k, u)) for k in ("checkpoint", "tensors", "optimizer", "scheduler")}
        side.update(optimizer_step_counts={str(u): 2}, next_lr=.03)
        ok = retry or u == 1
        point = dict(updates=u, microbatches=u*2, elements=32, leaves=2, exact=ok,
                     weights_exact=ok, optimizer_exact=ok, scheduler_exact=True,
                     uninterrupted=side, resumed=deepcopy(side))
        if not ok:
            for k in ("checkpoint", "tensors", "optimizer"):
                point["resumed"][k + "_sha256"] = _hash(("resumed", k, u))
            point["drift"] = dict(updates=u, checkpoint_sha256=side["checkpoint_sha256"], retyped_elements=0,
                                  **{k: dict(elements=32, changed=1, max_abs=.01, l2=.01) for k in report.DELTA})
        checkpoints.append(point)
    segments = [dict(first=x, last=y, log_sha256=_hash((x,y))) for x, y in ((1, 4), (1, 1), (2, 4))]
    return dict(seed=42, arm="C", engineering=True, world_size=4, master_version=1,
                updates=4, horizon=2000, pause=1, pause_microbatches=2, microbatches=8,
                effective_batch=16, global_batch=8, effective_samples=64, per_rank_samples=16,
                samples_before_pause=16, samples_after_pause=48, checkpoints=checkpoints,
                launches=dict(segments=segments, exits_verified=True), pause_verified=True,
                history_differences=0, history_sha256=[_hash(0)]*2, first_history_difference=None,
                state_exact=retry, passed=retry, inference=None)


def _capture(pairs=1, changes=4):
    n = 8*pairs
    p = {k+"_mismatches": changes if k in ("token", "text", "box", "iou") else 0 for k in report.FIELDS}
    p.update(recipients=n, scalar_tokens=n*7, batched_tokens=n*7, scalar_valid=n, scalar_eos=n,
             scalar_at_limit=0, scalar_correct=n//2, batched_correct=n//2, max_abs_iou=.02 if changes else 0,
             max_abs_logp_nats=.2, max_abs_margin_nats=.3)
    timing = {k: dict(slowest_rank_s=[t, t*2, t*5], recipients_per_s=n/(2*t))
              for k,t in (("scalar", 1.), ("batched", .5))}
    row = dict(checkpoint_sha256=_hash(1), engineering_checkpoint=True, exact_generation=not changes,
               margin_within_atol=None, passed=not changes, parity=p, throughput=timing)
    return dict(status="diagnostic", seed=42, arms=["C"], budgets=[72], split="engineering",
                backend="tpu", precision="auto", amp="torch.bfloat16", prompt_width=128, training_k=72,
                update=128, warmups_per_path=1, pairs_per_rank=pairs, ranks=4, unique_pairs=1+4*(pairs-1),
                repeats=3, margin_atol=None, results={"C/72":row}, passed=not changes,
                scope="matched decode, rendering and two box scores on projected media",
                rate="replicated recipient work per median slowest-rank second")


def test_shared_recipients_are_counted_once_and_timing_counts_work():
    d = report.batched(_capture())
    assert (d["unique_pairs"], d["unique_recipients"], d["replicated_recipients"]) == (1, 2, 8)
    row, = d["results"]
    assert row["unique_mismatches"]["token"] == [1, 1]
    assert row["unique_mismatches"]["correct"] == [0, 0]
    assert row["timing"]["scalar"] == dict(median_slowest_rank_s=2, replicated_recipients_per_s=4)
    assert row["max_abs"]["iou"] == .02 and not d["passed"]


def test_shared_ranges_exhaustively():
    for pairs in range(1, 6):
        for total in range(8*pairs+1):
            counts = [s+u for s in range(3) for u in range(8*(pairs-1)+1) if s*4+u == total]
            if counts:
                assert report._unique_range(total, pairs, 4) == [min(counts), max(counts)]
            else:
                with pytest.raises(ValueError):
                    report._unique_range(total, pairs, 4)
    assert report.batched(_capture(2))["results"][0]["unique_mismatches"]["box"] == [1, 4]


def test_sign_is_separate_from_generation_and_threshold():
    r = _capture(changes=0)
    row = r["results"]["C/72"]
    row["parity"]["preference_mismatches"] = 4
    assert report.batched(r)["passed"]
    r.update(margin_atol=.2, passed=False)
    row.update(margin_within_atol=False, passed=False)
    assert not report.batched(r)["passed"]
    r.update(margin_atol=.3, passed=True)
    row.update(margin_within_atol=True, passed=True)
    assert report.batched(r)["passed"]


@pytest.mark.parametrize("issue", ["count", "rank", "decision", "nonfinite", "speed", "split", "missing", "verdict"])
def test_bad_decoder(issue):
    r = _capture()
    row = r["results"]["C/72"]
    if issue == "count":
        r["unique_pairs"] = 4
    elif issue == "rank":
        row["parity"]["token_mismatches"] = 5
    elif issue == "decision":
        row["parity"]["correct_mismatches"] = 4
    elif issue == "nonfinite":
        row["parity"]["max_abs_logp_nats"] = float("nan")
    elif issue == "speed":
        row["throughput"]["scalar"]["recipients_per_s"] = 1.
    elif issue == "split":
        r["split"] = "development"
    elif issue == "missing":
        r["budgets"].append(16)
    else:
        row["exact_generation"] = True
    with pytest.raises(ValueError):
        report.batched(r)


def test_restart_tracks_history_proof_and_cold_probe_separately():
    first = report.restart(_restart())
    assert not first["state_exact"] and first["history_differences"] == 0
    assert first["checkpoints"][-1]["drift"]["weights"]["changed"] == 1
    retry = _restart(True)
    assert report.restart(retry)["passed"]
    retry.update(launches=None, pause_verified=False, passed=False)
    assert report.restart(retry)["state_exact"] and not report.restart(retry)["passed"]
    retry = _restart(True)
    retry.update(passed=False, inference=dict(exact=False, first_logits_exact=False, first_logits_max_abs=1e-8,
                 generated_tokens_exact=True, ordered_sites_exact=True, eos_exact=True,
                 installed_masters_exact=True, device="tpu", engineering_prompts=1))
    assert not report.restart(retry)["passed"]


@pytest.mark.parametrize("issue", ["weights", "pause", "launch", "magnitude", "history", "exposure", "verdict"])
def test_bad_restart(issue):
    r = _restart()
    if issue == "weights":
        r["checkpoints"][0]["resumed"]["tensors_sha256"] = _hash(2)
    elif issue == "pause":
        r["checkpoints"].pop(0)
    elif issue == "launch":
        r["launches"]["segments"][2]["first"] = 1
    elif issue == "magnitude":
        r["checkpoints"][1]["drift"]["weights"]["l2"] = .001
    elif issue == "history":
        r["history_sha256"][0] = _hash(2)
    elif issue == "exposure":
        r["effective_samples"] = 8
    else:
        r["passed"] = True
    with pytest.raises(ValueError):
        report.restart(r)


def test_separate_panels_and_safe_cli(tmp_path, capsys):
    output = tmp_path/"out"
    args = ["--output-dir", str(output)]
    second = _capture(2)
    second["budgets"].append(16)
    second["results"]["C/16"] = deepcopy(second["results"]["C/72"])
    for i, r in enumerate((_restart(), _restart(True), _capture(), second)):
        file = tmp_path/f"PRIVATE_TEST_{i}.json"
        file.write_text(json.dumps(dict(r, trace="PRIVATE_TEST_SENTINEL")))
        args.extend(["--restart" if i < 2 else "--batched", str(file)])
    report.main(args)
    summary = json.loads((output/"summary.json").read_text())
    assert [r["passed"] for r in summary["restarts"]] == [False, True]
    assert len(summary["pages"]) == 5 and (output/"parity.pdf").read_bytes().startswith(b"%PDF")
    assert "PRIVATE_TEST" not in capsys.readouterr().out
    assert all(b"PRIVATE_TEST" not in p.read_bytes() for p in output.iterdir())
    for name, digest in summary["sha256"].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        report.render([], [tmp_path/"PRIVATE_TEST_2.json"], output)


def test_duplicate_key_and_capture_rejected(tmp_path):
    file = tmp_path/"duplicate"
    file.write_text('{"passed":true,"passed":false}')
    with pytest.raises(ValueError, match="Duplicate"):
        report.render([], [file], tmp_path/"bad")
    file.write_text(json.dumps(_capture()))
    with pytest.raises(ValueError, match="duplicate"):
        report.render([], [file, file], tmp_path/"bad")
    assert not (tmp_path/"bad").exists()


def test_equal_accuracy_can_hide_two_opposite_flips():
    r = _capture(changes=8)
    r["results"]["C/72"]["parity"]["correct_mismatches"] = 8
    row, = report.batched(r)["results"]
    assert row["unique_correct"] == dict(scalar=[1, 1], batched=[1, 1])
    assert row["unique_mismatches"]["correct"] == [2, 2]
