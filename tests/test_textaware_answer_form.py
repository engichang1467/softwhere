"""Synthetic registered color panels. No pretrained assets or real records."""

import hashlib
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("transformers")
pytest.importorskip("datasets")

from tools import textaware_answer_form as form


def _hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _write(path, obj):
    path.write_text(json.dumps(obj) + "\n")


def _results(trial, budgets):
    grid = [37*y + x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    results = []
    for i, label in enumerate(("violet", "amber")):
        cases = [(0, "question_only", [], " !?"), (1369, "dense", list(range(1369)), label.upper() + ".")]
        for k in budgets:
            layouts = [[j, *grid[2:k+1]] for j in (0, 2)]
            if trial in ("A", "B", "LA"):
                cases.append((k, "image_only", layouts[0], "ambergris" if i else "Ｖｉｏｌｅｔ"))
            else:
                cases.extend(((k, "matched", layouts[i], "violet, amber, amber." if trial != "LX" else "??"),
                              (k, "swapped", layouts[1-i], "a longer response containing neither candidate")))
        for k, condition, sites, text in cases:
            results.append(dict(question=i, condition=condition, budget=k, sites=sites, hit=2*i in sites,
                                prediction=text, correct=form.normalize(text) == label,
                                reference_logp=-3., reference_tokens=1))
    return results


@pytest.fixture
def panel(monkeypatch):
    def receipt(pilot, seed, arm):
        return dict(teacher_sha256=_hash("teacher"), selector_sha256=_hash(str(seed)),
                    checkpoint_sha256=_hash(f"{arm}{seed}"), seed=seed, stage=arm,
                    update=128, microbatches=8192, horizon=2000)

    monkeypatch.setattr(form.local, "_receipt", receipt)
    monkeypatch.setattr(form.caption, "_receipt", receipt)
    monkeypatch.setattr(form.local, "_order", lambda seed: _hash("order" + str(seed)))
    with TemporaryDirectory(dir=Path(__file__).parent) as name:
        root = Path(name)
        pilot, captions, regions, receipts = [root / k for k in ("pilot", "captions", "regions", "receipts")]
        for p in (pilot / "rechecks", pilot / "receipts", captions, regions, receipts):
            p.mkdir(parents=True)
        qs = [dict(question=f"Hidden prompt {i}?", target=[2*i], answer=a)
              for i, a in enumerate(("violet", "amber"))]
        rows = [dict(id=f"ADE_train_{i:08d}", image=f"images/training/ADE_train_{i:08d}.jpg",
                     sha256=_hash(f"image{i}"), questions=qs, fresh=False, reviewed=False, visual_checks=2)
                for i in range(4)]
        manifest = root / "color.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
        pin = form.digest(manifest)
        monkeypatch.setitem(form.local.PANELS, "color", pin)
        for seed in (42, 43):
            cfg = pilot / f"seed-{seed}"
            cfg.mkdir()
            _write(cfg / "protocol.json", dict(teacher=_hash("teacher")))
            for trial in ("A", "B", "C", "D", "LA", "LC", "LX"):
                arm = form.local.TRIALS.get(trial, trial)
                tag = f"{trial}{seed}"
                newer = trial != arm
                job = (regions if newer else captions) / tag
                job.mkdir()
                budgets = [72] if newer else [72, 16, 128, 136]
                reg = dict(arm=arm, seed=seed, teacher_sha256=_hash("teacher"), checkpoint_sha256=_hash(tag),
                           pilot_updates=128, horizon=2000, development_only=True, image_count=4,
                           manifest_sha256=pin, budgets=budgets, mode="score", dense=True, world_size=4)
                control = receipt(pilot, seed, arm)
                if newer:
                    reg["trial"] = trial
                    identity = dict(seed=seed, arm=arm, trial=trial, recipe="region-1in4-v1",
                                    selector_sha256=control["selector_sha256"], init_sha256=_hash("init"+arm),
                                    fit_sha256=form.local.fingerprint(form.local._FIT), order_sha256=form.local._order(seed))
                    _write(receipts / f"{tag}-128.json", dict(pilot=identity, tokens_sha256=_hash(f"tokens{seed}"),
                           updates=128, microbatches=8192, horizon=2000, checkpoint_sha256=_hash(tag),
                           control_sha256=form.local._sha(control)))
                else:
                    for sub in ("receipts", "rechecks"):
                        _write(pilot / sub / f"{tag}-128.json", control)
                _write(job / "registration.json", reg)
                results = _results(trial, budgets)
                shards = []
                for rank, item in enumerate(rows):
                    shard = job / f"rank-{rank}.jsonl"
                    _write(shard, dict(seed=seed, arm=arm, index=rank, sha256=item["sha256"], questions=qs,
                                       seconds=.1, parity=None, results=results))
                    shards.append(dict(images=1, questions=2, decodes=len(results), parity=0,
                                       wall_s=(rank+1)/4, sha256=form.digest(shard)))
                    _write(job / f"rank-{rank}.json", shards[-1])
                done = dict(reg, elapsed_s=2., decodes=4*len(results), max_shard_s=1.)
                if newer:
                    done["rank_bindings_sha256"] = form.local._rank_bindings(reg, shards)
                _write(job / "complete.json", done)
        yield dict(pilot=pilot, captions=captions, manifest=manifest, regions=regions, receipts=receipts)


@pytest.mark.parametrize("localized", [False, True])
def test_private_report(panel, localized, capsys):
    if not localized:
        panel.pop("regions")
        panel.pop("receipts")
    out = panel["manifest"].parent / "result.json"
    args = [s for k, p in dict(panel, output=out).items() for s in ("--" + k, str(p))]
    form.main(args)
    assert stat.S_IMODE(out.stat().st_mode) == 0o600 and not out.is_symlink()
    raw = out.read_text()
    printed = capsys.readouterr().out
    assert not any(x in raw + printed for x in ("Hidden prompt", "amber", "violet", "ADE_train",
                   "ambergris", _hash("image0"), _hash("LC42"), str(out.parent)))
    data = json.loads(raw)
    assert data["study"] == ("PR61" if localized else "PR60")
    assert len(data["by_tag"]) == (10 if localized else 8)
    assert data["source_decodes"] == (432 if localized else 512)
    assert data["diagnostic_decodes"] == (288 if localized else 224)
    a = data["by_tag"]["A42"]["K72"]
    assert a["n"] == a["single_word"] == 8 and a["single_word_rate"] == 1
    assert a["correct_first"] == a["correct_anywhere"] == a["exact"] == 4
    c = data["by_tag"]["C43"]["K72"]
    assert c["n"] == c["two_to_five_words"] == c["correct_anywhere"] == c["rival_anywhere"] == 8
    assert c["correct_first"] == 4 and c["exact"] == 0
    assert data["by_tag"]["C43"]["K72_swapped"]["six_plus_words"] == 8
    assert data["pooled"]["caption"]["dense"]["exact"] == (32 if localized else 64)
    assert data["pooled"]["caption"]["question_only"]["normalized_empty"] == (32 if localized else 64)
    if localized:
        assert data["pooled"]["localized"]["K72"]["normalized_empty"] == 16
        assert data["by_tag"]["LC42"]["K72"]["correct_first"] == 4
        assert data["by_tag"]["LX42"]["K72"]["correct_first"] == 0
    with pytest.raises(ValueError, match="new JSON"):
        form.main(args)
    assert out.read_text() == raw


@pytest.mark.parametrize("case", ["swap", "digest", "pin", "token", "partial", "changed"])
def test_fail_closed(panel, case, monkeypatch):
    if case == "swap":
        for name in ("rank-1.jsonl", "rank-1.json"):
            (panel["regions"] / "LX43" / name).write_bytes((panel["regions"] / "LC43" / name).read_bytes())
    elif case == "token":
        path = panel["receipts"] / "LC42-128.json"
        _write(path, dict(form.local._read(path), tokens_sha256=_hash("wrong")))
    elif case == "partial":
        panel.pop("receipts")
    else:
        panel.pop("regions")
        panel.pop("receipts")
        shard = panel["captions"] / "B42" / "rank-1.jsonl"
        if case in ("pin", "digest"):
            target = panel["manifest"] if case == "pin" else shard
            target.write_bytes(target.read_bytes() + b" ")
        elif case == "changed":
            original = form.caption.aggregate
            def change(*args, **kwargs):
                result = original(*args, **kwargs)
                shard.write_bytes(b" " + shard.read_bytes())
                return result
            monkeypatch.setattr(form.caption, "aggregate", change)
    with pytest.raises(ValueError, match="Completion|corrupt|digest|token counts|together|changed during"):
        form.aggregate(**panel)


def test_empty_paths_and_symlinks(monkeypatch):
    with pytest.raises(SystemExit):
        form.main(["--manifest", " "])
    monkeypatch.setattr(Path, "is_symlink", lambda p: p.name == "alias")
    with pytest.raises(ValueError, match="Symlinks"):
        form._plain(Path("alias/result.json"))
