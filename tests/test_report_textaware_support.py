"""Synthetic PR61 and support receipts. No model, dataset or checkpoint reads."""
import hashlib
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from tools import report_textaware_regions as legacy
from tools import report_textaware_support as report


ARMS = {"LA": "A", "LC": "C", "LX": "C"}
TAGS = ("LA42", "LC42", "LX42", "LX43", "LC43", "LA43")
GRID = [37 * y + x for y in range(0, 37, 2) for x in range(0, 37, 2)]


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False) + "\n", encoding="utf-8")


def _lines(path, rows):
    path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bindings(reg, receipts):
    return [_sha(dict(registration=reg, rank=i, receipt=r)) for i, r in enumerate(receipts)]


def _reg(tag):
    trial, seed = tag[:2], int(tag[2:])
    return dict(trial=trial, arm=ARMS[trial], seed=seed, checkpoint_sha256=_sha(tag),
                teacher_sha256=_sha("teacher"), manifest_sha256=report.PANELS["color"],
                pilot_updates=128, horizon=2000, development_only=True, image_count=64,
                budgets=[72], world_size=4, score="color-foil-logp-v1")


def _panel():
    return [dict(id=f"ADE_train_{i:08d}", sha256=_sha(i), fresh=False, reviewed=False, visual_checks=2,
                 questions=[dict(question=f"Synthetic item {i} part {q}?", answer=a, target=[q*2])
                            for q, a in enumerate(("amber", "violet"))]) for i in range(64)]


def _example(item, i, tag):
    """LA identical, LC one new site, LX same set in a different order."""
    trial = tag[:2]
    native = GRID[1:72] + GRID[:1]
    layouts = [native, {"LA": native, "LC": GRID[2:73]+GRID[1:2], "LX": native[::-1]}[trial]]
    pair, results = [], []
    for q in (0, 1):
        own = -1. - (i*2+q)/256
        text = own - 2
        swapped = own if trial == "LA" else own - .25
        raster = [own - .5, -3.]
        scores = dict(MN=[own, -3.], SN=[swapped, -3.], MR=raster,
                      SR=[own - 1, -3.] if trial == "LC" else raster.copy(), T=[text, -4.])
        pair.append(dict(sites=layouts[q].copy(), tokens=[q+1, 2-q], scores=scores))
        # Deliberately shuffle the order of the archived condition slots.
        slots = [("question_only", [], text), ("dense", list(range(1369)), -.5)]
        if trial == "LA":
            slots.append(("image_only", layouts[q], own))
        else:
            slots.extend([("swapped", layouts[1-q], swapped), ("matched", layouts[q], own)])
        for condition, sites, score in slots:
            results.append(dict(question=q, budget=len(sites), condition=condition, sites=sites.copy(),
                                reference_tokens=q+1, reference_logp=score, prediction="synthetic",
                                correct=False, hit=q*2 in sites))
    previous = dict(arm=trial, seed=int(tag[2:]), index=i, sha256=item["sha256"],
                    questions=item["questions"], results=results, parity=None, seconds=.25)
    current = dict(pair=pair, index=i, image_digest=item["sha256"], pair_digest=_sha(item["questions"]))
    return previous, current


def _shards(folder, reg, records, *, old=False, seal=True):
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder/"registration.json", reg)
    receipts = []
    for rank in range(4):
        rows = records[rank::4]
        digest = _lines(folder/f"rank-{rank}.jsonl", rows)
        if old:
            rec = dict(images=16, questions=32, decodes=16*len(rows[0]["results"]),
                       parity=0, wall_s=rank+1., sha256=digest)
        else:
            rec = dict(rank=rank, rows=16, elapsed_s=rank+1., sha256=digest, study_sha256=_sha(reg))
        receipts.append(rec)
        _write(folder/f"rank-{rank}.json", rec)
    end = dict(reg, elapsed_s=5., rank_bindings_sha256=_bindings(reg, receipts))
    if old:
        end.update(max_shard_s=4., decodes=sum(r["decodes"] for r in receipts))
    else:
        end.update(max_rank_s=4., questions=128, sequence_scores=1280)
    if seal:
        _write(folder/"complete.json", end)
    return end


def _archive(folder, reg, previous):
    archived = dict(reg, mode="score", dense=True)
    del archived["score"]
    _shards(folder, archived, [dict(r, arm=reg["arm"]) for r in previous], old=True)


def _control(root, seed, arm):
    return dict(seed=seed, stage=arm, update=128, microbatches=8192, horizon=2000,
                teacher_sha256=_sha("teacher"), selector_sha256=_sha(seed),
                checkpoint_sha256=_sha(arm+str(seed)))


def _receipts(args, monkeypatch):
    # Replace only the historical pilot lookup and the large training permutation.
    monkeypatch.setattr(legacy, "_receipt", _control)
    monkeypatch.setattr(legacy, "_order", lambda seed: _sha(["order", seed]))
    for tag in TAGS:
        r = _reg(tag)
        seed, arm = r["seed"], r["arm"]
        pilot = dict(trial=r["trial"], arm=arm, seed=seed, recipe="region-1in4-v1",
                     fit_sha256=_sha(legacy._FIT), selector_sha256=_sha(seed),
                     order_sha256=_sha(["order", seed]), init_sha256=_sha([seed, arm]))
        _write(args.receipts/f"{tag}-128.json",
               dict(pilot=pilot, updates=128, microbatches=8192, horizon=2000,
                    tokens_sha256=_sha(["tokens", seed]), checkpoint_sha256=r["checkpoint_sha256"],
                    control_sha256=_sha(_control(args.pilot, seed, arm))))


@pytest.mark.parametrize("tag", TAGS)
def test_registration_and_anchor_tags(tag):
    reg = _reg(tag)
    assert report.registration(tag[:2], int(tag[2:]), _sha(tag), _sha("teacher")) == reg
    ref, row = _example(_panel()[0], 0, tag)
    report.check_scores(row["pair"], ref)


@pytest.mark.parametrize(("trial", "seed"), [("C", 42), ("LC42", 42), ("LC", 44), ("LX", "43")])
def test_unregistered_identity(trial, seed):
    with pytest.raises(ValueError):
        report.registration(trial, seed, _sha("checkpoint"), _sha("teacher"))


@pytest.mark.parametrize("fault", [None, "missing_raster", "missing_foil", "reused_checkpoint"])
def test_full_readback_with_real_statistics(tmp_path, monkeypatch, fault):
    args = SimpleNamespace(jobs=tmp_path/"current", earlier=tmp_path/"prior", receipts=tmp_path/"receipts",
                           pilot=tmp_path/"pilot", manifest=tmp_path/"synthetic.jsonl")
    args.receipts.mkdir()
    panel = _panel()
    monkeypatch.setitem(report.PANELS, "color", _lines(args.manifest, panel))
    _receipts(args, monkeypatch)
    for tag in TAGS:
        reg = _reg(tag)
        previous, records = zip(*[_example(row, i, tag) for i, row in enumerate(panel)])
        if tag == "LX43":
            if fault == "reused_checkpoint":
                # LA vs LC would also change architecture. LC and LX share the same base arm.
                path = args.receipts/"LX43-128.json"
                fit = json.loads(path.read_text())
                fit["checkpoint_sha256"] = reg["checkpoint_sha256"] = _sha("LC43")
                _write(path, fit)
            elif fault == "missing_raster":
                del records[63]["pair"][1]["scores"]["MR"]
            elif fault == "missing_foil":
                records[63]["pair"][1]["scores"]["MN"].pop()
        _archive(args.earlier/tag, reg, previous)
        _shards(args.jobs/tag, reg, records)
        assert report.earlier(args.earlier, reg, panel) == list(previous)
    if fault:
        with pytest.raises(ValueError):
            report.aggregate(args)
        return
    result = report.aggregate(args)
    assert result["images"] == 64 and set(result["arms"]) == set(TAGS)
    for seed in (42, 43):
        assert result["arms"][f"LA{seed}"]["order_changed"] == 0
        assert result["arms"][f"LX{seed}"]["order_changed"] == 64
        assert result["arms"][f"LX{seed}"]["set_changed"] == 0
        assert result["arms"][f"LC{seed}"]["set_changed"] == 64
        assert result["effects"][f"LC-LX{seed}/S"]["mean"] == pytest.approx(.5)
    assert "synthetic" not in json.dumps(result, allow_nan=False)
    args.manifest.write_bytes(args.manifest.read_bytes() + b" ")
    with pytest.raises(ValueError):
        report.aggregate(args)


@pytest.mark.parametrize(("field", "value"), [("trial", "LX"), ("seed", 43), ("arm", "A")])
def test_wrong_fit_identity(tmp_path, monkeypatch, field, value):
    args = SimpleNamespace(receipts=tmp_path, pilot=tmp_path/"pilot")
    _receipts(args, monkeypatch)
    assert report._identities(args.pilot, args.receipts, 42)[1]["LC"] == _sha("LC42")
    path = tmp_path/"LC42-128.json"
    rec = json.loads(path.read_text())
    rec["pilot"][field] = value
    _write(path, rec)
    with pytest.raises(ValueError):
        report._identities(args.pilot, args.receipts, 42)


@pytest.mark.parametrize("fault", ["MN", "SN", "T", "true_length", "foil_length", "swap_length",
                                   "membership", "permutation", "donor", "text_sites", "recipient",
                                   "missing_slot", "missing_question", "LA_swap"])
def test_wrong_scoring_anchor(fault):
    ref, row = _example(_panel()[0], 0, "LA42" if fault == "LA_swap" else "LC42")
    pair = row["pair"]
    if fault in ("MN", "SN", "T"):
        pair[1]["scores"][fault][0] -= .125
    elif fault in ("true_length", "foil_length"):
        pair[0]["tokens"][int(fault == "foil_length")] += 1
    elif fault == "membership":
        pair[1]["sites"][-1] = GRID[74]
    elif fault == "permutation":
        pair[1]["sites"].reverse()
    elif fault == "recipient":
        pair.reverse()
    elif fault == "missing_question":
        pair.pop()
    elif fault == "missing_slot":
        ref["results"].pop()
    elif fault == "LA_swap":
        pair[0]["scores"]["SN"][0] -= .125
    else:
        condition = "question_only" if fault == "text_sites" else "swapped"
        slot = next(r for r in ref["results"] if r["condition"] == condition and r["question"] == 0)
        if fault == "donor":
            slot["sites"].reverse()
        elif fault == "text_sites":
            slot["sites"] = [0]
        else:
            slot["reference_tokens"] += 1
    with pytest.raises(ValueError):
        report.check_scores(pair, ref)


@pytest.fixture
def job(tmp_path):
    rows = [_example(item, i, "LC42") for i, item in enumerate(_panel())]
    previous, records = map(list, zip(*rows))
    return tmp_path/"LC42", _reg("LC42"), previous, records


@pytest.mark.parametrize("fault", ["wrong_budget", "duplicate_slot"])
def test_rehashed_legacy_slots(job, fault):
    """Even re-signed, the wrong budget or a shadowed duplicate cannot be an anchor."""
    folder, reg, previous, records = job
    slots = previous[0]["results"]
    matched = next(s for s in slots if s["condition"] == "matched")
    if fault == "wrong_budget":
        matched["budget"] = 16
    else:
        dense = next(s for s in slots if s["condition"] == "dense")
        dense.update(matched, reference_logp=-9.)  # A later matched slot hides this one.
    prior = folder.parent/"prior"
    _archive(prior/folder.name, reg, previous)
    _shards(folder, reg, records)
    with pytest.raises(ValueError):
        ref = report.earlier(prior, reg, _panel())
        report.complete(folder, reg, ref)


def test_missing_rank_receipt(job):
    folder, reg, previous, records = job
    _shards(folder, reg, records)
    (folder/"rank-3.json").rename(folder/"incomplete-rank-3.json")
    with pytest.raises((FileNotFoundError, ValueError)):
        report.complete(folder, reg, previous)


def test_write_and_reopen_completion(job, monkeypatch):
    folder, reg, previous, records = job
    expected = _shards(folder, reg, records, seal=False)
    monkeypatch.setattr(report, "time", SimpleNamespace(perf_counter=lambda: 17.))
    pairs = report.complete(folder, reg, previous, start=12.)
    assert pairs == [row["pair"] for row in records] == report.complete(folder, reg, previous)
    assert json.loads((folder/"complete.json").read_bytes()) == expected
    with pytest.raises(FileExistsError):
        report.complete(folder, reg, previous, start=12.)


@pytest.mark.parametrize("fault", ["order", "rank", "duplicate", "short", "excess", "index_type",
                                   "recipient", "image", "trial", "seed", "prior_length", "prior_order"])
def test_rehashed_wrong_recipient(job, fault):
    folder, reg, previous, records = job
    if fault in ("order", "rank"):
        j = 4 if fault == "order" else 1
        records[0], records[j] = records[j], records[0]
    elif fault == "duplicate":
        records[5] = records[1]
    elif fault == "short":
        records.pop()
    elif fault == "excess":
        records.append(records[-1])
    elif fault == "index_type":
        records[0]["index"] = False
    elif fault == "recipient":
        records[4]["pair_digest"] = _sha(previous[4]["questions"][::-1])
    elif fault == "image":
        records[2]["image_digest"] = records[1]["image_digest"]
    elif fault == "trial":
        previous[3]["arm"] = "LX"
    elif fault == "seed":
        previous[3]["seed"] = 43
    elif fault == "prior_length":
        previous.pop()
    else:
        previous.reverse()
    _shards(folder, reg, records)
    with pytest.raises(ValueError):
        report.complete(folder, reg, previous)


@pytest.mark.parametrize(("name", "field", "value"), [
    ("registration", "trial", "LX"), ("registration", "seed", 43),
    ("rank-2", "rows", 15), ("rank-2", "rank", 1), ("rank-2", "sha256", _sha("other")),
    ("rank-2", "study_sha256", _sha("LX42")), ("rank-0", "elapsed_s", 0),
    ("rank-3", "elapsed_s", True), ("rank-3", "elapsed_s", -1),
    ("complete", "elapsed_s", 3.99), ("complete", "elapsed_s", False),
    ("complete", "max_rank_s", 3.), ("complete", "sequence_scores", 1279),
    ("complete", "questions", 127), ("complete", "rank_bindings_sha256", [_sha(1)]*4),
])
def test_receipt_integrity_and_bounds(job, name, field, value):
    folder, reg, previous, records = job
    _shards(folder, reg, records)
    path = folder/f"{name}.json"
    rec = json.loads(path.read_text())
    rec[field] = value
    _write(path, rec)
    with pytest.raises(ValueError):
        report.complete(folder, reg, previous)
