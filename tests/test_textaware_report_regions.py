"""Full synthetic readback, with actual rank verification but no checkpoints or images."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from tools import audit_textaware_regions as audit
from tools import report_textaware_regions as report


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _write(path, obj):
    path.write_text(json.dumps(obj) + "\n", encoding="utf-8")


def _bindings(job, reg):
    # Construct the serialized commitments independently of the replay writer.
    return [_hash(json.dumps(dict(registration=reg, rank=r, receipt=report._read(job / f"rank-{r}.json")),
                             sort_keys=True, separators=(",", ":"))) for r in range(4)]


def _results(trial, budgets):
    grid = [37*y+x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    out = []
    for i, answer in enumerate(("violet", "amber")):
        plans = [(0, "question_only", []), (1369, "dense", list(range(1369)))]
        for k in budgets:
            x, y = [0, *grid[2:k+1]], [2, *grid[2:k+1]]
            if trial in ("A", "LA"):
                plans.append((k, "image_only", x))
            else:
                pair = {"C": (x, x), "LC": (x, y), "LX": (y, x)}[trial]
                plans.extend(((k, "matched", pair[i]), (k, "swapped", pair[1-i])))
        for k, condition, sites in plans:
            hit = 2*i in sites
            out.append(dict(question=i, budget=k, condition=condition, sites=sites, hit=hit,
                            prediction=answer if hit else "unknown", correct=hit, reference_tokens=i+1,
                            reference_logp=-1. if hit else -3.))
    return out


def _caption(root, seed, arm):
    return dict(teacher_sha256=_hash("teacher"), selector_sha256=_hash(str(seed)),
                checkpoint_sha256=_hash(arm + str(seed)), seed=seed, stage=arm,
                update=128, microbatches=8192, horizon=2000)


@pytest.fixture
def bundle(monkeypatch, request):
    task = getattr(request, "param", "color")
    monkeypatch.setattr(report, "_receipt", _caption)
    monkeypatch.setattr(report, "_order", lambda seed: _hash(f"order-{seed}"))
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder)
        paths = {k: root / k for k in ("captions", "regions", "pilot", "receipts")}
        for path in paths.values():
            path.mkdir()
        manifest = root / "panel.jsonl"
        questions = [dict(question=f"Private prompt {i}?", answer=a, target=[2*i])
                     for i, a in enumerate(("violet", "amber"))]
        panel = []
        for i in range(4):
            name = f"ADE_train_{i:08d}"
            panel.append(dict(id=name, image=f"images/training/{name}.jpg", sha256=_hash(name),
                              fresh=False, reviewed=False, visual_checks=2, questions=questions))
        manifest.write_text("".join(json.dumps(r) + "\n" for r in panel), encoding="utf-8")
        pin = report.digest(manifest)
        monkeypatch.setitem(report.PANELS, task, pin)
        for seed in (42, 43):
            for trial in ("A", "C", "LA", "LC", "LX"):
                tag = trial + str(seed)
                local = trial in report.TRIALS
                arm = report.TRIALS.get(trial, trial)
                job = paths["regions" if local else "captions"] / tag
                job.mkdir()
                budgets = [72] if local or task == "relation" else [72, 16, 128, 136]
                reg = dict(arm=arm, seed=seed, checkpoint_sha256=_hash(tag), teacher_sha256=_hash("teacher"),
                           pilot_updates=128, horizon=2000, development_only=True, image_count=4,
                           manifest_sha256=pin, budgets=budgets, mode="score", dense=True, world_size=4)
                if local:
                    reg["trial"] = trial
                    ident = dict(trial=trial, arm=arm, seed=seed, order_sha256=report._order(seed),
                                 init_sha256=_hash("init-" + arm + str(seed)), recipe="region-1in4-v1",
                                 selector_sha256=_hash(str(seed)), fit_sha256=report.fingerprint(report._FIT))
                    _write(paths["receipts"] / f"{tag}-128.json",
                           dict(pilot=ident, updates=128, microbatches=8192, horizon=2000,
                                tokens_sha256=_hash(f"tokens-{seed}"),
                                control_sha256=report._sha(_caption(paths["pilot"], seed, arm)),
                                checkpoint_sha256=_hash(tag), extra="never expose"))
                _write(job / "registration.json", reg)
                results = _results(trial, budgets)
                for rank, item in enumerate(panel):
                    shard = job / f"rank-{rank}.jsonl"
                    _write(shard, dict(seed=seed, arm=arm, index=rank, sha256=item["sha256"], questions=questions,
                                       seconds=.5, results=results, parity=None))
                    _write(job / f"rank-{rank}.json", dict(images=1, questions=2, decodes=len(results),
                                                         parity=0, wall_s=(7+rank)/10, sha256=report.digest(shard)))
                complete = dict(reg, elapsed_s=2., max_shard_s=1., decodes=4*len(results))
                if local:
                    complete["rank_bindings_sha256"] = _bindings(job, reg)
                _write(job / "complete.json", complete)
        yield dict(paths, manifest=manifest, manifest_sha256=pin)


def _cli(bundle, output):
    return [arg for k, v in dict(bundle, output=output).items() for arg in ("--"+k.replace("_", "-"), str(v))]


@pytest.mark.parametrize("bundle", ["color", "relation"], indirect=True)
def test_both_panels_use_ten_verified_checkpoints(bundle, capsys):
    out = bundle["manifest"].parent / "public.json"
    args = _cli(bundle, out)
    report.main(args)
    raw = out.read_text()
    d = json.loads(raw)
    for token in ("ADE_train", "Private prompt", "violet", "amber", "unknown", "never expose",
                  _hash("ADE_train_00000001"), str(out.parent), _hash("42"), _hash("init-C42"),
                  _hash("teacher"), _hash("order-42"), report.fingerprint(report._FIT),
                  _hash("tokens-42"), "rank_bindings_sha256"):
        assert token not in raw
    assert "Private prompt" not in capsys.readouterr().out
    assert d["status"] == "exploratory" and d["image_count"] == 4
    assert d["manifest_sha256"] == bundle["manifest_sha256"]
    assert d["decodes"] == 288 and d["adjusted_positive"] == 8
    color = bundle["manifest_sha256"] == report.PANELS["color"]
    assert d["panel"] == ("color" if color else "relation")
    assert d["source_decodes"] == (432 if color else 288)
    assert d["caption_budgets"] == ([72, 16, 128, 136] if color else [72])
    assert len(d["timings"]) == 10 and all(t["checkpoint_sha256"] == _hash(tag)
                                           for tag, t in d["timings"].items())
    assert set(d["budgets"]) == {72}
    assert d["conditions"]["43/LX/72/matched"]["answer_accuracy"] == 0
    assert d["conditions"]["43/LC/72/matched"]["answer_accuracy"] == 1
    assert d["contrasts"]["42/72/LC-LA_minus_C-A/answer_accuracy"] == dict(
        primary=False, difference=.5, nominal_95=[.5, .5])
    with pytest.raises(ValueError, match="new JSON"):
        report.main(args)
    assert out.read_text() == raw


@pytest.mark.parametrize("case", [
    "pin", "smoke", "review", "missing_job", "arm", "trial", "teacher", "wrong_checkpoint", "budgets",
    "caption_truncated", "dense", "wrong_step", "updates", "control_pin", "horizon", "init", "order", "selector", "fit", "recipe",
    "identity", "receipt_hash", "completion", "bad_elapsed", "bad_wall", "wrong_questions", "bad_parity",
    "digest", "row_trial", "row_arm", "rank", "caption_donor", "caption_hit", "caption_tokens",
    "caption_prediction", "caption_image_only", "localized_swap",
])
def test_reject_broken_evidence_before_writing(bundle, case, monkeypatch):
    folder = bundle["regions"] / "LX43"
    if case == "pin":
        bundle["manifest_sha256"] = _hash("other")
    elif case == "smoke":
        monkeypatch.setitem(report.PANELS, "color", _hash("unregistered"))
    elif case == "review":
        path = bundle["manifest"]
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        rows[0]["visual_checks"] = 1
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        bundle["manifest_sha256"] = report.digest(path)
        monkeypatch.setitem(report.PANELS, "color", bundle["manifest_sha256"])
    elif case == "missing_job":
        bundle["regions"] = folder / "absent"
    elif case in ("arm", "trial", "teacher", "wrong_checkpoint", "budgets", "dense", "caption_truncated"):
        if case == "caption_truncated":
            folder = bundle["captions"] / "C42"
        path = folder / "registration.json"
        obj = report._read(path)
        obj.update({"arm": dict(arm="A"), "trial": dict(trial="LC"), "teacher": dict(teacher_sha256=_hash("x")),
                    "wrong_checkpoint": dict(checkpoint_sha256=_hash("z")), "budgets": dict(budgets=[16, 72]),
                    "dense": dict(dense=False), "caption_truncated": dict(budgets=[72])}[case])
        _write(path, obj)
    elif case in ("wrong_step", "updates", "control_pin", "horizon", "init", "order", "selector", "fit", "recipe", "identity", "receipt_hash"):
        path = bundle["receipts"] / "LX43-128.json"
        obj = report._read(path)
        if case == "wrong_step":
            obj["microbatches"] = 8191
        elif case == "updates":
            obj["updates"] = 127
        elif case == "control_pin":
            obj["control_sha256"] = _hash("wrong")
        elif case == "horizon":
            obj["horizon"] = 128
        elif case == "receipt_hash":
            obj["checkpoint_sha256"] = _hash("different")
        elif case == "identity":
            obj["pilot"]["trial"] = "LC"
        elif case == "recipe":
            obj["pilot"]["recipe"] = "other"
        else:
            obj["pilot"][case + "_sha256"] = _hash("different")
        _write(path, obj)
    elif case in ("completion", "bad_elapsed"):
        path = folder / "complete.json"
        obj = report._read(path)
        obj.update(dict(decodes=1) if case == "completion" else dict(elapsed_s=.2))
        _write(path, obj)
    elif case in ("bad_wall", "wrong_questions", "bad_parity", "digest"):
        path = folder / "rank-2.json"
        obj = report._read(path)
        obj.update({"bad_wall": dict(wall_s=float("nan")), "wrong_questions": dict(questions=1),
                    "bad_parity": dict(parity=1), "digest": dict(sha256=_hash("bad"))}[case])
        _write(path, obj)
    else:
        if case.startswith("caption_"):
            folder = bundle["captions"] / ("A42" if case == "caption_image_only" else "C42")
        path = folder / "rank-1.jsonl"
        obj = report._read(path)
        if case == "row_trial":
            obj["trial"] = "LX"
        elif case == "row_arm":
            obj["arm"] = "LX"
        elif case == "rank":
            obj["index"] = 2
        elif case == "localized_swap":
            next(r for r in obj["results"] if r["condition"] == "swapped")["sites"].reverse()
        else:
            r = next(r for r in obj["results"] if r["budget"] == 16)
            if case in ("caption_donor", "caption_image_only"):
                r["sites"].reverse()
            elif case == "caption_hit":
                r["hit"] = not r["hit"]
            elif case == "caption_tokens":
                r["reference_tokens"] = 2
            elif case == "caption_prediction":
                r["prediction"] = "Violet!"
            else:
                raise AssertionError("Unknown mutation")
        _write(path, obj)
        receipt = folder / "rank-1.json"
        _write(receipt, dict(report._read(receipt), sha256=report.digest(path)))
        if not case.startswith("caption_"):
            # Preserve coverage of semantic checks behind the new integrity check.
            final = folder / "complete.json"
            reg = report._read(folder / "registration.json")
            _write(final, dict(report._read(final), rank_bindings_sha256=_bindings(folder, reg)))
    out = folder.parent / "rejected.json"
    with pytest.raises((ValueError, FileNotFoundError)):
        report.main(_cli(bundle, out))
    assert not out.exists()


@pytest.mark.parametrize("case", ["swap", "swap_and_copy_binding", "receipt", "reorder", "missing"])
def test_reject_non_slowest_rank_substitution(bundle, case):
    job, donor = (bundle["regions"] / tag for tag in ("LX43", "LC43"))
    final = report._read(job / "complete.json")
    bindings = final["rank_bindings_sha256"]
    if case in ("swap", "swap_and_copy_binding"):
        # Same arm C, seed, question pairs, record counts and wall maximum.
        assert report.digest(job / "rank-1.jsonl") != report.digest(donor / "rank-1.jsonl")
        for name in ("rank-1.jsonl", "rank-1.json"):
            (job / name).write_bytes((donor / name).read_bytes())
        assert report._read(job / "rank-1.json")["wall_s"] < final["max_shard_s"]
        if case == "swap_and_copy_binding":
            bindings[1] = report._read(donor / "complete.json")["rank_bindings_sha256"][1]
    elif case == "receipt":
        receipt = job / "rank-1.json"
        _write(receipt, dict(report._read(receipt), wall_s=.75))
    elif case == "reorder":
        bindings.reverse()
    else:
        del final["rank_bindings_sha256"]
    _write(job / "complete.json", final)
    out = job.parent / "rejected.json"
    with pytest.raises(ValueError, match="Completion mismatch"):
        report.main(_cli(bundle, out))
    assert not out.exists()


@pytest.mark.parametrize("trial", ["LA", "LC", "LX"])
@pytest.mark.parametrize("value", [None, "bad", _hash("tokens-43")])
def test_require_same_valid_token_digest_per_seed(bundle, trial, value):
    path = bundle["receipts"] / f"{trial}42-128.json"
    obj = report._read(path)
    if value is None:
        del obj["tokens_sha256"]
    else:
        obj["tokens_sha256"] = value
    _write(path, obj)
    with pytest.raises(ValueError, match="Invalid SHA-256|token counts differ"):
        report._identities(bundle["pilot"], bundle["receipts"], 42)


def test_order_reconstruction_on_synthetic_indices(monkeypatch):
    monkeypatch.setattr(audit, "MICROSTEPS", 8)
    monkeypatch.setattr(audit, "VALID", 48)
    monkeypatch.setattr(audit, "_FIT", ((3, _hash("fixture")),))
    monkeypatch.setattr(audit.train, "epoch_indices", lambda n, epoch, rank, world, seed: list(range(rank, n, world)))
    a, b = [(0, 1), (0, 0), (1, 0), (1, 1)], [(2, 0), (1, 1), (2, 1), (1, 0)]
    monkeypatch.setattr(audit, "_batches", lambda n, seed: iter([a, b]))
    shards = [[r, r+4, r+8, a[r], r+16, r+20, r+24, b[r]] for r in range(4)]
    expected = hashlib.sha256(b"".join(bytes.fromhex(report.fingerprint(row)) for row in shards)).hexdigest()
    assert report._order(42) == expected


def test_reject_empty_paths():
    with pytest.raises(SystemExit):
        report.main(["--manifest", " "])
