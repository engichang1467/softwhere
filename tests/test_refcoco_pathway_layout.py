"""Four-rank #70 synthetic registration / privacy checks. Never read pixels."""
import json

import numpy as np
import pytest

pytest.importorskip("transformers")
from textaware import refcoco
from tools import refcoco_pathway_layout as layout
from tools import report_refcoco_pathways as report

driver = report.driver


def _files(tmp_path, reuse=True):
    """An independent registration in driver order, including the nested adapter."""
    source = tmp_path/"source"
    paths = ["distributed_refcoco", "distributed_refcoco", "evaluate_pathways", "evaluate_refcoco",
             "evaluate", "refcoco", "flamingo", "batched_refcoco", "model", "config", "vision",
             "train", "pilot", "data", "offline", "paired_stats"]
    files = [source/"textaware"/(name+".py") for name in paths]
    files.extend(source/"lookwhere"/(name+".py") for name in
                 ("patch_selection", "modeling", "stage2_model", "device_utils"))
    files.append(source/"textaware"/"precision.py")
    if reuse:
        files.append(source/"textaware"/"refcoco_reuse.py")
    for p in files:
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text("# synthetic "+p.stem)
    return source, driver.fingerprint([refcoco.digest(p) for p in files])


def _setup(tmp_path, monkeypatch, *, limit=None):
    rows = [dict(sha256=f"{i+1000:064x}", image_id=709130+i, image="NEVER_OPEN",
                 expressions=[{"text": "PRIVATE_EXPRESSION"}]*4, pairs=[[0, 1], [2, 3]] if i == 0 else [[0, 1]],
                 split="development", size=[30+i, 50]) for i in range(9)]
    data_dir = tmp_path/"synthetic"
    data_dir.mkdir()
    manifest = data_dir/"development.jsonl"
    manifest.write_text("".join(json.dumps(row)+"\n" for row in rows))
    audit = dict(format=refcoco.FORMAT, splits={"development": dict(sha256=refcoco.digest(manifest))})
    driver._write(data_dir/"audit.json", audit)
    monkeypatch.setattr(driver, "pixels", lambda *a, **kw: pytest.fail("Loaded pixels"))
    source, code = _files(tmp_path)
    panel = driver.panel(rows, "development", limit)
    _, idx, donors, _ = panel
    commitment = driver.fingerprint([[i, rows[i]["sha256"], donors[i], rows[i]["pairs"]] for i in idx])
    common = dict(panel=commitment, audit=refcoco.digest(data_dir/"audit.json"), code=code,
                  teacher="pinned-teacher", study="pathways", mode="score", split="development",
                  world_size=4, phase=None, batch_size=1, update=128, budget=72, prompt_width=128,
                  limit=limit, images=len(idx), pairs=sum(len(rows[i]["pairs"]) for i in idx),
                  parallel_score=True, scalar_shadow=True, reuse_vision=True,
                  decoder="batched", record_geometry=False)
    return data_dir, source, panel, common


def _score(root, panel, common, tags):
    reg = dict(common, tags=list(tags), checkpoints={t: driver.fingerprint([t]) for t in tags},
               specs={t: driver.fingerprint([t, "spec"]) for t in tags})
    root.mkdir()
    driver._write(root/"registration.json", reg)
    for tag in tags:
        for rank in range(4):
            for j, (path, anchor, tasks) in enumerate(driver._parts(root, reg, tag, rank, panel)):
                path.parent.mkdir(parents=True, exist_ok=True)
                v = np.zeros((len(tasks), 15, 8))
                v[:, :, 1] = 1
                data = v.tolist()
                if j == 0 and reg["scalar_shadow"]:
                    pairs = {k: [dict(tokens=True, box=True, correct=True, abs_iou=.25),
                                 dict(tokens=False, box=False, correct=False, abs_iou=0.)]
                             for k in ("matched", "swapped")}
                    driver._write(path.with_suffix(".shadow"),
                                  dict(sha256=driver.fingerprint([anchor, pairs]), pairs=pairs))
                driver._write(path, dict(values=data, reuse=bool(j),
                                         sha256=driver.fingerprint([anchor, data, bool(j)])))
    result = driver._merge(root, panel, reg)
    if reg["scalar_shadow"]:
        expected = {tag: {name: dict(tokens=4, box=4, correct=4, abs_iou=1., recipients=8)
                          for name in ("matched", "swapped")} for tag in tags}
        if "scalar_shadow" in result:
            assert result["scalar_shadow"] == expected
        result["scalar_shadow"] = expected
    driver._write(root/"report.json", result)
    return root


def test_layout_scope_and_receipts_end_to_end(tmp_path, monkeypatch):
    data, source, panel, common = _setup(tmp_path, monkeypatch)
    roots = [_score(tmp_path/arm, panel, common, (f"42-{arm}", f"43-{arm}")) for arm in "BD"]
    output = tmp_path/"private.json"
    args = ["--data-dir", str(data), "--runs", *map(str, roots), "--output", str(output),
            "--source-root", str(source), "--require-complete", "--scalar-shadow",
            "--parallel-score", "--reuse-vision"]
    layout.main(args)
    assert output.stat().st_mode & 0o777 == 0o600
    saved = driver._read(output)
    assert set(saved) == {"indices", "pairs", "groups", "commitment"}
    assert {k: v for k, v in saved.items() if k != "commitment"} == report.layout_from_panel(panel)
    assert saved == layout.build(data, roots[::-1], source_root=source)
    aggregate = report.collect(roots, saved, require_complete=True)
    assert not aggregate["partial"] and not aggregate["restricted"]
    assert aggregate["execution"] == {k: True for k in layout.FLAGS}
    assert aggregate["outcomes"] == 20*15*4
    assert aggregate["decodes"] + aggregate["invariant_copies"] == aggregate["outcomes"]
    assert set(aggregate["shadow_disagreements"]) == set(report.TAGS)
    for tag in report.TAGS:
        for name in ("matched", "swapped"):
            assert aggregate["shadow_disagreements"][tag][name] == dict(
                recipients=8, token_mismatches=4, box_mismatches=4, correctness_mismatches=4, mean_abs_iou=.125)
    for forbidden in ("NEVER_OPEN", "PRIVATE_EXPRESSION", '"image_id"', '"sha256"', "709130", "pinned-teacher"):
        assert forbidden not in output.read_text() and forbidden not in json.dumps(aggregate)
    assert not any(k in aggregate for k in ("indices", "commitment", "tokens"))
    with pytest.raises(SystemExit):
        layout.main(args)


def test_limited_panel_and_missing_checkpoint(tmp_path, monkeypatch):
    data, source, panel, common = _setup(tmp_path, monkeypatch, limit=5)
    root = _score(tmp_path/"scores", panel, common, ["43-B"])
    saved = layout.build(data, [root], source_root=source)
    assert saved["groups"] == panel[-1].tolist() and saved["indices"] == panel[1]
    assert len(saved["indices"]) == 5
    result = report.collect([root], saved)
    assert result["partial"] and result["restricted"]
    with pytest.raises(ValueError):
        report.collect([root], saved, require_complete=True)
    with pytest.raises(ValueError):
        layout.build(data, [root], source_root=source, require_complete=True)
    with pytest.raises(ValueError):
        report.collect([root], report.layout_from_panel(panel))


@pytest.mark.parametrize("flag", layout.FLAGS)
def test_cross_root_flags_and_expected_flags(tmp_path, monkeypatch, flag):
    data, source, panel, common = _setup(tmp_path, monkeypatch)
    a = _score(tmp_path/"a", panel, common, ["42-B"])
    b = _score(tmp_path/"b", panel, dict(common, **{flag: False}), ["42-D"])
    with pytest.raises(ValueError, match="Incompatible"):
        layout.build(data, [a, b], source_root=source)
    with pytest.raises(ValueError, match="execution flag"):
        layout.build(data, [a], source_root=source, **{flag: False})
    bad = dict(common, **{flag: 1})
    with pytest.raises(ValueError):
        layout.design(bad)
    bad.pop(flag)
    with pytest.raises(ValueError):
        layout.design(bad)


@pytest.mark.parametrize("bad", ["code", "panel", "audit", "cluster", "swapped-source", "reuse", "calibration"])
def test_independent_commitments(tmp_path, monkeypatch, bad):
    data, source, panel, common = _setup(tmp_path, monkeypatch)
    root = _score(tmp_path/"scores", panel, common, ["42-D"])
    saved = layout.build(data, [root], source_root=source)
    if bad == "cluster":
        # Same cardinality, different donor links. All outcomes are identical.
        saved["groups"][0], saved["groups"][3] = saved["groups"][3], saved["groups"][0]
        with pytest.raises(ValueError, match="layout"):
            report.collect([root], saved)
        return
    if bad in ("swapped-source", "reuse"):
        name = "flamingo" if bad == "swapped-source" else "refcoco_reuse"
        (source/"textaware"/(name+".py")).write_text("# different")
    elif bad == "calibration":
        (data/"development.jsonl").write_text("[]")
    else:
        reg = driver._read(root/"registration.json")
        reg[bad] = "wrong"
        driver._write(root/"registration.json", reg)
    with pytest.raises(ValueError):
        layout.build(data, [root], source_root=source)


@pytest.mark.parametrize("bad", ["missing", "extra", "binding", "wrong-score", "wrong-type",
                                 "unregistered", "inconsistent", "private-field", "details"])
def test_sidecar_integrity(tmp_path, monkeypatch, bad):
    data, source, panel, common = _setup(tmp_path, monkeypatch)
    root = _score(tmp_path/"scores", panel, dict(common, scalar_shadow=bad != "unregistered"), ["42-D"])
    saved = layout.build(data, [root], source_root=source)
    side = root/"42-D"/"rank-0"/"batch-000000.shadow"
    if bad == "missing":
        side.unlink()
    elif bad == "extra":
        side.with_name("batch-000001.shadow").write_bytes(side.read_bytes())
    elif bad == "unregistered":
        side.write_text("{}")
    elif bad == "details":
        side.with_suffix(".details").write_text("{}")
    elif bad == "wrong-score":
        info = driver._read(root/"report.json")
        info["scalar_shadow"]["42-D"]["matched"]["tokens"] += 1
        driver._write(root/"report.json", info)
    elif bad == "binding":
        side.write_bytes((root/"42-D"/"rank-1"/side.name).read_bytes())
    else:
        pairs = driver._read(side)["pairs"]
        anchor = driver._parts(root, driver._read(root/"registration.json"), "42-D", 0, panel)[0][1]
        field, value = {"wrong-type": ("abs_iou", True), "inconsistent": ("tokens", False),
                        "private-field": ("text", "redacted")}[bad]
        pairs["matched"][0][field] = value
        driver._write(side, dict(pairs=pairs, sha256=driver.fingerprint([anchor, pairs])))
    with pytest.raises(ValueError):
        report.collect([root], saved)


@pytest.mark.parametrize("decoder", [None, "batched"])
def test_driver_registration_and_layout_use_same_source(tmp_path, monkeypatch, decoder):
    data, _, panel, _ = _setup(tmp_path, monkeypatch)
    teacher = tmp_path / "teacher"
    teacher.write_bytes(b"synthetic")
    root = tmp_path / "run"
    args = driver.parse([
        "--output", str(root), "--pilot", "mock", "--data-dir", str(data),
        "--lookwhere-checkpoint", str(teacher), "--update", "128",
        "--arms", "D", "--seeds", "42", *(["--decoder", decoder] if decoder else []),
    ])
    protocol = dict(dataset="refcoco", manifest=refcoco.digest(data/"audit.json"), engineering=False)
    monkeypatch.setattr(driver, "checkpoint_spec", lambda *a, **kw: (None, teacher, {}, 21, protocol))
    reg, _ = driver._register(args, panel, driver._adapter(args))
    assert layout.design(reg)["reuse_vision"] is False
    root.mkdir()
    driver._write(root/"registration.json", reg)
    actual = layout.build(data, [root], reuse_vision=False)
    expected = report.layout_from_panel(panel)
    assert actual == dict(**expected, commitment=layout.binding(expected, [reg]))
