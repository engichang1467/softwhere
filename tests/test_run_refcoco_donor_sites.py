"""CPU-only checks of donor registration, synthetic source trees and recovery."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS
import json

import pytest

from test_report_refcoco_donor_sites import batch, make_archive, make_panel, save
from tools import refcoco_decoder_dependence as dependence
from tools import report_refcoco_donor_sites as audit
from tools import run_refcoco_donor_sites as runner
from tools.verify_refcoco_decoder import _fp

BASE = ["--data-dir", "mock-data", "--scores", "mock-original", "--pilot", "mock-pilot",
        "--replay", "mock-primary", "--donor-replay", "mock-donor", "--lookwhere-checkpoint", "mock-teacher"]


def test_strict_modes_and_category_contract():
    assert runner.parse(BASE+["--preflight"]).output is None
    assert runner.parse(BASE+["--smoke", "--output", "new"]).smoke
    full = ["--full", "--output", "new", "--smoke-root", "smoke", "--resume"]
    with pytest.raises(SystemExit):
        runner.parse(BASE+full)
    assert runner.parse(BASE+full+["--categories", "map", "--categories-sha256", "c"*64]).resume
    for opts in ([], ["--preflight", "--resume"], ["--smoke"], ["--full", "--output", "test"],
                 ["--preflight", "--categories", "map"], ["--preflight", "--pairs-per-batch", "0"],
                 ["--preflight", "--split", "val"], ["--preflight", "--update", "42"]):
        with pytest.raises(SystemExit):
            runner.parse(BASE+opts)


def test_readonly_smoke_binding(tmp_path):
    panel = make_panel()
    root = tmp_path/"smoke"
    reg, seal = make_archive(root, panel)
    args = NS(full=True, smoke=False, smoke_root=root, pairs_per_batch=4)
    assert runner.registration(args, panel, reg["versions"])["smoke_sha256"] == _fp(seal)
    with pytest.raises(ValueError, match="protocol"):
        runner.registration(args, panel, {"fixture": "2"})
    seal["cells"]["42-D"]["anchors"] -= 1
    save(root/"complete.json", seal)
    with pytest.raises(ValueError, match="Smoke"):
        runner.registration(args, panel, reg["versions"])


def test_full_registration_blocks_missing_or_unsupported_categories(tmp_path):
    panel = make_panel()
    root = tmp_path/"smoke"
    smoke, _ = make_archive(root, panel)
    args = NS(full=True, smoke=False, smoke_root=root, pairs_per_batch=4)
    panel.classes = None
    with pytest.raises(ValueError, match="same-category"):
        runner.registration(args, panel, smoke["versions"])
    panel.classes = {r["ann_id"]: r["ann_id"]+1 for row in panel.rows for r in row["expressions"]}
    assert audit.category_support(panel) == 0
    with pytest.raises(ValueError, match="same-category"):
        runner.registration(args, panel, smoke["versions"])


def test_all_cells_both_directions_bound_to_independent_smoke(tmp_path):
    panel = make_panel()
    root = tmp_path/"smoke"
    smoke, _ = make_archive(root, panel)
    args = NS(full=True, smoke=False, smoke_root=root, pairs_per_batch=4)
    reg = runner.registration(args, panel, smoke["versions"])
    for tag in audit.TAGS:
        for rank in range(4):
            tasks = audit.plan(panel, False, 4)[rank][0]
            rows = batch(panel, tag, tasks)
            assert audit.check_overlap(reg, tag, rank, rows) == reg["smoke_overlap"][tag][rank]
            for side in (0, 1):
                for c in audit.CELLS:
                    rows[side]["cells"][c]["true"] -= 1.
                    with pytest.raises(ValueError, match="Smoke/full mismatch"):
                        audit.check_overlap(reg, tag, rank, rows)
                    rows[side]["cells"][c]["true"] += 1.
    # The alternate raster score is a valid finite likelihood, passes all
    # within-run controls and has a coherent checksum. Only the smoke differs.
    full = tmp_path/"full"
    full_reg, _ = make_archive(full, panel, smoke=False, width=4, witness=reg["smoke_sha256"])
    assert full_reg == reg
    path = full/"43-D/rank-3/batch-000000.json"
    rec = audit.read(path)
    rec["rows"][1]["cells"]["blank_swapped_raster"]["true"] -= .25
    rec["sha256"] = _fp([rec["binding"], rec["rows"]])
    save(path, rec)
    audit.validate_rows(panel, "43-D", audit.plan(panel, False, 4)[3][0], rec["rows"], set(), set())
    with pytest.raises(ValueError, match="Smoke/full mismatch"):
        audit.summarize_archive(full, panel, reg)
    with pytest.raises(ValueError, match="Smoke/full mismatch"):
        runner.check_progress(full, panel, reg, audit.plan(panel, False, 4), 3)


def test_nonoverlap(tmp_path):
    args = runner.parse(BASE+["--smoke", "--output", str(tmp_path/"new")])
    for name in ("scores", "replay", "donor_replay"):
        path = tmp_path/name
        path.mkdir(mode=0o700)
        setattr(args, name, path)
    assert runner.check_paths(args) == [args.scores, args.replay, args.donor_replay]
    args.output = args.scores/"run"
    with pytest.raises(ValueError, match="overlap"):
        runner.check_paths(args)
    args.output = tmp_path/"sym"
    args.output.symlink_to(args.replay, target_is_directory=True)
    with pytest.raises(ValueError):
        runner.check_paths(args)


def test_resume_no_recompute_and_conflict(tmp_path):
    panel = make_panel(8)
    reg = audit.registration(panel, True, 1, {})
    work = audit.plan(panel, True, 1)
    root = tmp_path/"job"
    root.mkdir(mode=0o700)
    runner.check_progress(root, panel, reg, work, 0)
    tasks = work[0][0]
    path, key = audit.paths(root, reg, "42-D", 0, 0, tasks)
    args = (NS(_write=save), path, key, panel, "42-D", tasks)
    assert runner.commit_batch(*args, lambda: batch(panel, "42-D", tasks), resume=False)
    original = path.read_bytes()
    assert not runner.commit_batch(*args, lambda: pytest.fail("Already verified"), resume=True)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="existing"):
        runner.commit_batch(*args, lambda: None, resume=False)
    record = audit.read(path)
    record["binding"] = "0"*64
    save(path, record)
    with pytest.raises(ValueError, match="checksum"):
        runner.check_progress(root, panel, reg, work, 0)
    path, key = audit.paths(root, reg, "42-B", 0, 0, tasks)
    with pytest.raises(ValueError):
        runner.commit_batch(NS(_write=save), path, key, panel, "42-B", tasks, lambda: [], resume=True)
    assert not path.exists()
    with pytest.raises(ValueError, match="conflict"):
        runner.check_progress(root, panel, reg, work, 0)


def test_measurement_roles_are_checked_before_commit():
    panel = make_panel(36)
    tasks = [(0, 0), (32, 0)]
    tag = "43-D"
    expected = batch(panel, tag, tasks)
    entries, calls = [], []
    for rec in expected:
        i, j, s = rec["key"]
        row, target, foil, _ = audit.target_info(panel, i, j, s)
        entries.append(dict(frame=NS(width=30, height=10, encode=str), ref=target,
                            sites=panel.history[tag, i, j, s][0], paired_sites=panel.history[tag, i, j, 1-s][0],
                            target=str(target["box"]), foil=str(foil["box"])))

    def measure(model, processor, entry, *, category_box, previous, anchor):
        k = len(calls)
        i, j, s = expected[k]["key"]
        assert previous == panel.history[tag, i, j, s][1]
        assert str(category_box) == entry["foil"] and entry is entries[k]
        calls.append(anchor)
        return expected[k]["cells"]

    driver = NS(_cases=lambda *a, **kw: tasks, amp_autocast=lambda _: nullcontext(), synchronize=lambda _: None)
    ds = NS(prepare_donor_batch=lambda *_: entries, measure=measure)
    model = NS(get_input_embeddings=lambda: NS(weight=NS(device="cpu")))
    args = (driver, ds, model, None, None, panel, None, tag, tasks, True)
    assert runner.score_tasks(*args) == expected and calls == [True, True, False, False]
    entries[0]["paired_sites"] = entries[0]["sites"]
    with pytest.raises(ValueError, match="drift"):
        runner.score_tasks(*args)


def test_rank_chunking_matches_original_including_short_tail():
    panel = make_panel(34)
    work = audit.plan(panel, False, 3)
    assert len(work[0][-1]) == 1
    flat = []
    for rank, shard in enumerate(work):
        ids = [task for block in shard for task in block]
        assert ids == [(i, j) for i in range(rank, 34, 4) for j in range(len(panel.rows[i]["pairs"]))]
        flat.extend(ids)
    assert len(set(flat)) == len(flat) == 35


def test_rebuild_measured_registration_and_fail_on_source_drift(monkeypatch):
    panel = make_panel(8)
    panel.source = dict(tags=list(audit.TAGS), code="f"*64,
                        checkpoints=dict.fromkeys(audit.TAGS, "a"*64), specs=dict.fromkeys(audit.TAGS, "d"*64))
    from tools import run_refcoco_shadow
    monkeypatch.setattr(run_refcoco_shadow, "_settings", lambda *args: NS())
    actual = deepcopy(panel.source)
    data = (panel.rows, list(range(8)), panel.donors, panel.groups)
    driver = NS(panel=lambda *a: data, _adapter=lambda x: None,
                _register=lambda *a: (actual, dict.fromkeys(audit.TAGS)))
    assert runner.bind_models(NS(scores=None), driver, panel)[0] is data
    actual["code"] = "e"*64
    with pytest.raises(ValueError, match="source"):
        runner.bind_models(NS(scores=None), driver, panel)


def _synthetic_sources(tmp_path, monkeypatch):
    """Generate tiny complete manifests plus #71 details and both #72 seals."""
    v = audit.old
    panel = make_panel(8, classes=False)
    rows = panel.rows
    for name, value in dict(PHOTOS=8, PAIRS=9, WIDTH=2).items():
        monkeypatch.setattr(v, name, value)
    monkeypatch.setattr(dependence, "PHOTOS", 8)
    args = NS(categories=None, categories_sha256=None)
    for name in ("scores", "replay", "donor_replay", "data_dir"):
        folder = tmp_path/name
        folder.mkdir(mode=0o700)
        setattr(args, name, folder)
    raw = b"".join(json.dumps(row).encode()+b"\n" for row in rows)
    (args.data_dir/"development.jsonl").write_bytes(raw)
    digest = save(args.data_dir/"audit.json", dict(splits=dict(development=dict(
        sha256=sha256(raw).hexdigest(), images=8, pairs=9))))
    panel_hash = _fp([[i, row["sha256"], i^1, row["pairs"]] for i, row in enumerate(rows)])
    tags = sorted(set(v.TAGS) | set(audit.TAGS))
    reg = dict(study="refcoco", split="development", mode="score", limit=None, update=128, budget=72,
               decoder="batched", prompt_width=128, world_size=4, batch_size=2, record_geometry=True,
               tags=tags, images=8, pairs=9, panel=panel_hash, audit=digest, code="c"*64,
               teacher="b"*64, checkpoints={t: _fp(t) for t in tags})
    monkeypatch.setattr(v, "SOURCE", save(args.scores/"registration.json", reg))
    monkeypatch.setattr(v, "REGISTRATION", _fp(reg))
    numbers = dict.fromkeys(v.METRICS, 0.)
    means = {t: {k: numbers for k in v.NATIVE} for t in tags}
    report = dict(reg, registration_sha256=_fp(reg), recipients=18, outcomes=18*5*len(tags),
                  decodes=18*5*len(tags), invariant_copies=0, means=means, status="diagnostic")
    monkeypatch.setattr(v, "REPORT", save(args.scores/"report.json", report))
    work = v._work(rows)
    job = dict(schema="k72-decoders-v1", source_registration=v.SOURCE, source_report=v.REPORT,
               conditions=list(v.CONDITIONS), smoke=False, checkpoints={t: reg["checkpoints"][t] for t in v.TAGS},
               tasks=_fp(work), batch_counts=list(map(len, work)), pairs=9, budget=72, prompt_width=128,
               pairs_per_batch=2, source="a"*64, code="b"*64,
               versions=dict.fromkeys(("transformers", "torch", "torch-tpu", "libtpu"), "1"))
    save(args.replay/"registration.json", job)
    monkeypatch.setattr(audit, "REPLAY", _fp(job))
    donor = dict(group_sha256=_fp(panel.groups.tolist()))
    seals, hashes = {}, {}
    for t in audit.TAGS:
        files = []
        for rank, shard in enumerate(work):
            for n, tasks in enumerate(shard):
                name = Path(t)/f"rank-{rank}"/f"batch-{n:06d}.json"
                key = _fp([reg, t, rank, n, tasks])
                metrics = {k: numbers for k in v.NATIVE}
                detail = [[dict(area_px=16, sites=panel.history[t, i, j, s][0], metrics=metrics)
                           for s in range(2)] for i, j in tasks]
                values = [[[0.]*len(numbers) for _ in v.NATIVE] for _ in tasks]
                save(args.scores/name, dict(reuse=False, values=values, sha256=_fp([key, values, False])))
                save((args.scores/name).with_suffix(".details"),
                     dict(binding=key, payload=detail, sha256=_fp([key, detail])))
                if t.endswith("D"):
                    prev = []
                    for i, j in tasks:
                        for s in (0, 1):
                            native = panel.history[t, i, j, s][1]
                            prev.append(dict(photo=i, pair=j, side=s, **{
                                k: {"scalar": native[k]} for k in v.CONDITIONS}))
                    key = _fp([job, t, rank, n, tasks])
                    files.append(save(args.replay/name, dict(binding=key, rows=prev, sha256=_fp([key, prev]))))
        if files:
            seals[t] = dict(sha256=_fp(files))
    seal = dict(registration=_fp(job), cells=seals)
    save(args.replay/"complete.json", seal)
    monkeypatch.setattr(audit, "SEAL", _fp(seal))
    donor["replay"] = _fp(seal)
    save(args.donor_replay/"registration.json", donor)
    monkeypatch.setattr(audit, "DONOR", _fp(donor))
    for t in seals:
        files = []
        for rank, shard in enumerate(work):
            for n, tasks in enumerate(shard):
                name = Path(t)/f"rank-{rank}"/f"batch-{n:06d}.json"
                prev = audit.read(args.replay/name)["rows"]
                predictions = [{"scalar": panel.history[t, i, j, s][1]["wrong_image"]}
                               for i, j in tasks for s in (0, 1)]
                anchors = [q["matched"] for q in prev if q["pair"] == 0]
                payload = dict(predictions=predictions, verified_anchors=len(anchors), anchor_sha256=_fp(anchors))
                key = _fp([donor, t, rank, n, tasks])
                files.append(save(args.donor_replay/name, dict(binding=key, record=payload,
                                                              sha256=_fp([key, payload]))))
        hashes[t] = _fp(files)
    monkeypatch.setattr(audit, "DONOR_CELLS", hashes)
    save(args.donor_replay/"complete.json", dict(registration_sha256=audit.DONOR,
         replay_sha256=audit.SEAL, donor_sha256=hashes, positive_both=False))
    return args, panel


def test_verified_historical_inputs_and_resigned_donor_mismatch(tmp_path, monkeypatch):
    args, panel = _synthetic_sources(tmp_path, monkeypatch)
    bound = audit.inputs(args)
    assert bound.history == panel.history and bound.donors == panel.donors
    path = args.donor_replay/"42-D/rank-0/batch-000000.json"
    rec = audit.read(path)
    rec["record"]["predictions"][0]["scalar"]["tokens"][0] += 1
    rec["sha256"] = _fp([rec["binding"], rec["record"]])
    save(path, rec)
    with pytest.raises(ValueError, match="Changed #72"):
        audit.inputs(args)
