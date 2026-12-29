"""Synthetic #71/#72 trees only. The fixtures never load a model or dataset."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from tools import verify_refcoco_decoder as verify


def _fp(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, sort_keys=True).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def _load(path):
    return json.loads(path.read_bytes())


def _photo(i, count):
    expressions = [dict(box=[5*j, 0, 5*j+4, 4], sent_id=100*i+j, ann_id=j, text=f"synthetic {j}")
                   for j in range(2*count)]
    return dict(expressions=expressions, size=[100, 100], image_id=i, split="development",
                sha256=f"{i:064x}", pairs=[[2*j, 2*j+1] for j in range(count)])


def _pred(box, success):
    return dict(tokens=[box[0]+1 if success else 0, 999], eos=[2, 999], at_limit=False,
                box=box if success else None, iou=float(success), invalid=not success, correct=success)


def _example(i, j, side, box):
    new = dict(photo=i, pair=j, side=side)
    old = dict(area_px=16, sites=list(range(72)), geometry={}, metrics={})
    for k in verify.NATIVE:
        fixed = k == "matched" and (i, side) != (1, 1)
        old["metrics"][k] = dict(valid=fixed, correct=fixed, bad_syntax=not fixed, bad_extent=False,
                                 outside_image=False, margin_nats=1., iou=float(fixed), at_limit=False)
        if k in verify.CONDITIONS:
            scalar = i != 0 if k == "matched" else (i, j, side) == (4, 0, 0)
            new[k] = dict(fixed=_pred(box, fixed), scalar=_pred(box, scalar))
    return new, old


def _seal(root):
    seals = {}
    for tag in verify.TAGS:
        paths = sorted((root/tag).glob("rank-*/batch-*.json"))
        seals[tag] = dict(recipients=16, sha256=_fp([sha256(p.read_bytes()).hexdigest() for p in paths]))
    _save(root/"complete.json", dict(registration=_fp(_load(root/"registration.json")),
                                     cells=seals, smoke=False, paired_judgments=128))


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root, old, data = (tmp_path/name for name in ("new", "old", "data"))
    for name, value in dict(PHOTOS=5, PAIRS=8, WIDTH=2).items():
        monkeypatch.setattr(verify, name, value)
    rows = [_photo(i, n) for i, n in enumerate((3, 1, 1, 1, 2))]
    data.mkdir()
    raw = b"".join(json.dumps(r).encode()+b"\n" for r in [_photo(99, 0), *rows])
    (data/"development.jsonl").write_bytes(raw)
    audit = _save(data/"audit.json", dict(splits=dict(development=dict(
        sha256=sha256(raw).hexdigest(), images=6, pairs=8))))
    panel = _fp([[i, r["sha256"], d, r["pairs"]] for i, (r, d) in enumerate(zip(rows, (1, 0, 3, 4, 2)))])
    reg = dict(study="refcoco", split="development", mode="score", limit=None, update=128, budget=72,
               decoder="batched", prompt_width=128, world_size=4, batch_size=2, record_geometry=True,
               tags=list(verify.TAGS), images=5, pairs=8, panel=panel, audit=audit,
               checkpoints={t: _fp(t) for t in verify.TAGS})
    source = _save(old/"registration.json", reg)
    monkeypatch.setattr(verify, "SOURCE", source)
    monkeypatch.setattr(verify, "REGISTRATION", _fp(reg))
    means = {t: {"matched": {"correct": .9}, "swapped": {"correct": 0.}} for t in verify.TAGS}
    report = _save(old/"report.json", dict(reg, registration_sha256=_fp(reg), recipients=16, outcomes=320,
                                           decodes=320, invariant_copies=0, means=means, status="diagnostic"))
    monkeypatch.setattr(verify, "REPORT", report)
    work = [[[(0, 0), (0, 1)], [(0, 2), (4, 0)], [(4, 1)]], [[(1, 0)]], [[(2, 0)]], [[(3, 0)]]]
    job = dict(schema="k72-decoders-v1", source_registration=source, source_report=report, smoke=False,
               conditions=["matched", "swapped"], checkpoints=reg["checkpoints"], tasks=_fp(work),
               batch_counts=[3, 1, 1, 1], pairs=8, budget=72, prompt_width=128, pairs_per_batch=2,
               source="a"*64, code=sha256(Path(verify.__file__).with_name("run_refcoco_decoder.py").read_bytes()).hexdigest(),
               versions=dict.fromkeys(("transformers", "torch", "torch-tpu", "libtpu"), "1"))
    _save(root/"registration.json", job)
    digests = []
    for tag in verify.TAGS:
        for rank, batches in enumerate(work):
            scores, details = [], []
            for number, tasks in enumerate(batches):
                path = Path(tag)/f"rank-{rank}"/f"batch-{number:06d}.json"
                new, payload, values = [], [], []
                for i, j in tasks:
                    pair = []
                    for s in (0, 1):
                        a, b = _example(i, j, s, rows[i]["expressions"][2*j+s]["box"])
                        new.append(a)
                        pair.append(b)
                    payload.append(pair)
                    values.append([[sum(r["metrics"][c][m] for r in pair)/2 for m in verify.METRICS]
                                   for c in verify.NATIVE])
                k = _fp([reg, tag, rank, number, tasks])
                scores.append(_save(old/path, dict(values=values, reuse=False, sha256=_fp([k, values, False]))))
                details.append(_save((old/path).with_suffix(".details"),
                                     dict(payload=payload, binding=k, sha256=_fp([k, payload]))))
                k = _fp([job, tag, rank, number, tasks])
                _save(root/path, dict(rows=new, binding=k, sha256=_fp([k, new])))
            digests += scores + details
    monkeypatch.setattr(verify, "ARCHIVE", sha256(("\n".join(digests)+"\n").encode()).hexdigest())
    _seal(root)
    return root, old, data


def _cli(tree):
    return ["--root", str(tree[0]), "--original", str(tree[1]), "--data-dir", str(tree[2]),
            "--output", str(tree[0].parent/"out.json")]


def test_complete_and_equal_photo_weight(tree):
    verify.main(_cli(tree))
    result = _load(Path(_cli(tree)[-1]))
    assert result["fixed_metrics_reproduced"] and result["batches_per_fit"] == 6
    assert result["paired_judgments"] == 128 and result["predictions"] == 256
    assert set(result["cells"]) == set(verify.TAGS)
    for cell in result["cells"].values():
        assert list(cell["accuracy_pct"][k] for k in verify.COLUMNS) == [80, 5, 90, 0]
        assert cell["effects_pp"] == dict(scalar_ms=75, fixed_ms=90, interaction=15, matched_drift=10,
                                          swapped_drift=-5, matched_abs_photo_drift=30, swapped_abs_photo_drift=5)
        c = cell["recipient_counts"]["matched"]
        assert (c["recipients"], c["gained"], c["lost"], c["correct_changed"]) == (16, 6, 1, 7)
    assert all(s not in json.dumps(result) for s in ("synthetic", str(tree[0]), "sent_id", "expressions"))
    with pytest.raises(SystemExit) as error:
        verify.main(_cli(tree))
    assert error.value.code == 2


def _modify(root, edit, rank=0):
    path = root/"42-C"/f"rank-{rank}"/"batch-000000.json"
    obj = _load(path)
    edit(obj["rows"])
    obj["sha256"] = _fp([obj["binding"], obj["rows"]])
    _save(path, obj)
    _seal(root)


def test_recipient_swaps_can_cancel_in_pair_means(tree):
    def swap(rows):
        a, b = (r["matched"] for r in rows)
        a["fixed"], b["fixed"] = _pred([0, 0, 4, 4], False), _pred([5, 0, 9, 4], True)
    _modify(tree[0], swap, rank=1)
    with pytest.raises(SystemExit) as error:
        verify.main(_cli(tree))
    assert error.value.code == 1
    result = _load(Path(_cli(tree)[-1]))
    assert result["fixed_mismatches"] == 2 and not result["fixed_metrics_reproduced"]
    assert result["cells"]["42-C"]["accuracy_pct"]["fixed_matched"] == 90


@pytest.mark.parametrize("edit", [
    lambda x: x.reverse(), lambda x: x.append(x[-1]), lambda x: x[0].update(side=False),
    lambda x: x[0].update(photo=4), lambda x: x[0].update(pair=2), lambda x: x[0].update(extra="private"),
    lambda x: x[0]["matched"].pop("scalar"),
    lambda x: x[0]["matched"]["fixed"].update(iou=.8),
    lambda x: x[0]["matched"]["fixed"].update(box=[0, 0, 101, 4]),
    lambda x: x[0]["matched"]["fixed"].update(box=[0, 0, 3, 4]),
    lambda x: x[0]["matched"]["fixed"].update(correct=1),
    lambda x: x[0]["matched"]["scalar"].update(invalid=False),
    lambda x: x[0]["matched"]["fixed"].update(tokens=[False, 999]),
    lambda x: x[0]["matched"]["fixed"].update(eos=None),
    lambda x: x[0]["matched"]["fixed"].update(tokens=[999, 999]),
    lambda x: x[0]["matched"]["fixed"].update(at_limit=True),
])
def test_rehashed_invalid_records(tree, edit):
    _modify(tree[0], edit)
    with pytest.raises(ValueError):
        verify.verify(*tree)


def test_threshold_inclusive_and_eos_at_cap():
    p = dict(tokens=[1]*23+[9], box=[0, 0, 2, 4], correct=True, invalid=False, iou=.5, eos=[24, 9], at_limit=True)
    verify._prediction(p, [0, 0, 4, 4], [4, 4], set(), set())
    verify._prediction(dict(p, eos=None), [0, 0, 4, 4], [4, 4], set(), set())
    with pytest.raises(ValueError):
        verify._prediction(dict(p, correct=False), [0, 0, 4, 4], [4, 4], set(), set())


@pytest.mark.parametrize("field", ["tasks", "smoke", "source_report", "checkpoints", "batch_counts", "code"])
def test_wrong_job(tree, field):
    path = tree[0]/"registration.json"
    _save(path, dict(_load(path), **{field: True}))
    with pytest.raises(ValueError):
        verify.verify(*tree)


def test_original_mean_and_archive_guards(tree):
    path = tree[1]/"42-C"/"rank-0"/"batch-000000.details"
    rec = _load(path)
    rec["payload"][0][0]["metrics"]["matched"]["correct"] = False
    rec["sha256"] = _fp([rec["binding"], rec["payload"]])
    _save(path, rec)
    with pytest.raises(ValueError, match="pair mean"):
        verify.verify(*tree)
    rec["payload"][0][0]["metrics"]["matched"]["correct"] = True
    rec["payload"][0][0]["sites"].reverse()
    rec["sha256"] = _fp([rec["binding"], rec["payload"]])
    _save(path, rec)
    with pytest.raises(ValueError, match="archive"):
        verify.verify(*tree)


@pytest.mark.parametrize("fault", ["binding", "extra", "manifest", "seal", "registration", "missing", "link"])
def test_coverage_and_digest_failures(tree, fault):
    root, original, data = tree
    path = root/"43-D"/"rank-0"/"batch-000002.json"
    if fault == "binding":
        obj = _load(path)
        obj["binding"] = _load(path.with_name("batch-000001.json"))["binding"]
        obj["sha256"] = _fp([obj["binding"], obj["rows"]])
        _save(path, obj)
        _seal(root)
    elif fault == "extra":
        _save(path.with_name("batch-000003.json"), {})
    elif fault == "manifest":
        _save(data/"development.jsonl", {})
    elif fault == "seal":
        _save(root/"complete.json", {})
    elif fault == "registration":
        _save(original/"registration.json", {})
    elif fault == "missing":
        path.rename(path.with_suffix(".partial"))
    elif fault == "link":
        real = path.rename(path.with_suffix(".actual"))
        path.symlink_to(real)
    with pytest.raises(ValueError):
        verify.verify(*tree)


def test_external_pin_and_safe_failure(tree, capsys):
    job = _load(tree[0]/"registration.json")
    assert verify.verify(*tree, registration_sha256=_fp(job))["fixed_mismatches"] == 0
    with pytest.raises(ValueError, match="registration hash"):
        verify.verify(*tree, registration_sha256="a"*64)
    (tree[0]/"registration.json").write_text('{"synthetic-private":0,"synthetic-private":1}')
    with pytest.raises(SystemExit) as exc:
        verify.main(_cli(tree))
    assert exc.value.code == 2 and not Path(_cli(tree)[-1]).exists()
    err = capsys.readouterr().err
    assert "synthetic" not in err and str(tree[0]) not in err
    for raw in ("1e999", "NaN", "-Infinity"):
        with pytest.raises(ValueError):
            verify._parse(raw)
