"""Four synthetic CPU replicas, private disposable score roots, no launch or network."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS

import pytest

from test_refcoco_shadow_panel import Fixture, _data
from tools import run_refcoco_shadow as runner


def _write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True))
    path.chmod(0o600)


def _read(path):
    return json.loads(path.read_text())


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ctx(rank):
    # Synthetic driver metadata only. Fixture's model and all tensors stay on CPU.
    return NS(enabled=True, world_size=4, rank=rank, local_rank=rank, is_main=rank == 0,
              device=NS(type="tpu"), backend="tpu_dist")


class Driver:
    fingerprint = staticmethod(_hash)
    digest = staticmethod(_digest)
    _adapter = staticmethod(lambda opt: None)
    panel = staticmethod(lambda rows, split, limit: rows)
    pixels = staticmethod(lambda parent, row: row["image_id"]-9001)
    synchronize = staticmethod(lambda device: None)
    seed_all = staticmethod(lambda seed, device: None)

    def __init__(self, tmp, monkeypatch):
        self.base = tmp
        self.data = tmp/"data"
        self.data.mkdir()
        self.teacher = tmp/"teacher"
        self.teacher.write_bytes(b"synthetic")
        _write(self.data/"audit.json", {"version": 1})
        self.loaded = []
        self.restored = []
        self.merged = []
        self.shards = []
        self.fault = None
        self.local = threading.local()
        self.expected = {}
        self.sources = []
        self.out = tmp/"job"
        monkeypatch.setattr(runner.shadow, "_runtime", lambda: (self.local.f.driver, self.local.f.decode))

    def load_manifest(self, root, split):
        self.loaded.append(split)
        return _data()

    @staticmethod
    def batches(data, rank, size):
        rows, indices, _, _ = data
        tasks = [(i, j) for i in indices[rank::4] for j in range(len(rows[i]["pairs"]))]
        return [tasks[i:i+size] for i in range(0, len(tasks), size)]

    def checkpoint_spec(self, options, seed, arm, teacher, *, update):
        ckpt = self.base/f"pilot-{seed}-{arm}"
        return None, ckpt, dict(arm=arm, seed=seed), update*64, {"teacher": teacher}

    def add(self, k=16, tags=("42-C",), study="refcoco", reuse=False, geometry=False):
        root = self.base/f"score-{len(self.sources)}"
        root.mkdir(mode=0o700)
        self.sources.append(root)
        teacher = _digest(self.teacher)
        specs, checkpoints = {}, {}
        for tag in tags:
            spec = self.checkpoint_spec(None, int(tag[:2]), tag[-1], teacher, update=128)
            spec[1].write_text(tag)
            checkpoints[tag] = _digest(spec[1])
            specs[tag] = _hash([checkpoints[tag], *spec[2:]])
        reg = dict(mode="score", phase=None, decoder="batched", world_size=4, study=study, budget=k,
                   tags=list(tags), update=128, limit=None, batch_size=2, prompt_width=128,
                   record_geometry=geometry, scalar_shadow=True, reuse_vision=reuse, parallel_score=True,
                   teacher=teacher, audit=_digest(self.data/"audit.json"), panel=_hash("same"),
                   code=_hash("driver"), split="development", checkpoints=checkpoints, specs=specs)
        report = dict(registration_sha256=_hash(reg), status="diagnostic", recipients=38)
        self.expected[root] = (reg, report)
        _write(root/"registration.json", reg)
        _write(root/"report.json", report)
        return root

    def args(self, *extra):
        return runner.parse(["--data-dir", str(self.data), "--pilot", str(self.base/"pilot"),
                             "--lookwhere-checkpoint", str(self.teacher), "--output", str(self.out),
                             "--photos-per-rank", "3", "--runs", *map(str, self.sources), *extra])

    def _register(self, options, data, decoder):
        reg = self.expected[options.output][0]
        assert options.decoder == "batched"
        assert [f"{s}-{a}" for s in options.seeds for a in options.arms] == reg["tags"]
        return reg, {}

    def _merge(self, root, data, reg):
        self.merged.append(root)
        return self.expected[root][1]

    def restore(self, spec, device):
        self.restored.append((spec[2]["seed"], spec[2]["arm"]))
        self.local.f = f = Fixture("pathways" if spec[2]["arm"] in "BD" else "refcoco")
        f.model.pilot = spec[2]
        return f.model, f.processor

    def _write(self, path, value):
        if path.name.startswith("rank-"):
            key = path.parent.name, value["receipt"]["rank"]
            if self.fault == key:
                raise RuntimeError("synthetic rank loss")
            self.shards.append(key)
        _write(path, value)

    @contextmanager
    def _together(self, device, phase):
        try:
            yield
            self.barrier.wait()
        except BaseException:
            self.barrier.abort()
            raise

    def _consensus(self, values, ctx):
        self.consensus[ctx.rank] = _hash(values)
        self.barrier.wait()
        assert len(set(self.consensus)) == 1

    @contextmanager
    def _workspace(self, args, ctx, reg):
        with self._together(ctx.device, "registration"):
            if ctx.is_main:
                if args.resume:
                    assert _read(self.out/"registration.json") == reg
                else:
                    self.out.mkdir(mode=0o700)
                    _write(self.out/"registration.json", reg)
                self.turn = self.out/f"turn-{len(list(self.out.glob('turn-*')))}"
                self.turn.mkdir(mode=0o700)
        yield self.turn

    def run(self, *extra, failure=False):
        self.barrier = threading.Barrier(4, timeout=15)
        self.consensus = [None]*4
        args = self.args(*extra)
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(runner.run, args, _ctx(r), self) for r in range(4)]
            if failure:
                errors = [job.exception(timeout=30) for job in jobs]
                assert all(errors)
                assert any(isinstance(e, RuntimeError) and "synthetic rank loss" in str(e) for e in errors)
                return
            for job in jobs:
                job.result(timeout=30)
        return _read(self.out/"report.json")


@pytest.fixture
def driver(tmp_path, monkeypatch):
    return Driver(tmp_path, monkeypatch)


def test_multi_budget_restores_once_per_rank_and_resumes(driver):
    for k in (72, 16, 32):
        driver.add(k, tags=("42-A", "42-C", "43-A", "43-C"), geometry=True)
    original = [_digest(p/"report.json") for p in driver.sources]
    report = driver.run("--arms", "C")
    assert len(report["cells"]) == 6
    assert Counter(driver.restored) == {(42, "C"): 4, (43, "C"): 4}
    assert Counter(driver.merged) == Counter(driver.sources)
    assert len(driver.shards) == 24
    reg = _read(driver.out/"registration.json")
    assert reg["sha256"] == _hash(reg["job"]) == report["registration_sha256"]
    assert [x["count"] for x in reg["job"]["windows"]] == [3, 2, 2, 3]
    for name, cell in report["cells"].items():
        assert len(set(cell["ranks"])) == 4
        assert cell["source"] == reg["job"]["cells"][name]["source"]
        assert cell["counts"]["photos"] == 12 and cell["counts"]["recipients"] == 24
        assert len(cell["counts"]["conditions"]) == 5
        assert cell["counts"]["effects"]["matched_minus_swapped"]["difference_in_differences_pp"] == 0
    assert "private-" not in json.dumps(report) and str(driver.base) not in json.dumps(reg)
    driver.sources.reverse()
    assert driver.run("--resume", "--arms", "C") == report
    assert len(driver.restored) == 8 and len(driver.shards) == 24
    assert original == [_digest(p/"report.json") for p in reversed(driver.sources)]


def test_pathway_reuse_single_checkpoint(driver, monkeypatch):
    calls = []

    def prepare(model, processor, cases, *, gated, audit, reference):
        assert gated and not audit
        calls.append(len(cases))
        return [e for case in cases for e in reference(case)]

    monkeypatch.setitem(sys.modules, "textaware.refcoco_reuse",
                        NS(prepare_batch=prepare, resident_reader=lambda read, device: read))
    driver.add(32, tags=("43-D",), study="pathways", reuse=True)
    report = driver.run("--arms", "D", "--seeds", "43")
    result = report["cells"]["43-D-pathways-K32"]["counts"]
    assert len(result["conditions"]) == 15 and len(calls) == 10
    assert result["conditions"]["no_media"]["batched_predictions"] == 24
    assert result["conditions"]["text_only"]["scalar_predictions"] == 24


def test_restart_discards_interrupted_rank_group(driver):
    driver.add(16)
    driver.add(32)
    driver.fault = ("42-C-refcoco-K32", 2)
    driver.run(failure=True)
    assert not (driver.out/"report.json").exists()
    assert not (driver.out/"42-C-refcoco-K32").exists()
    first = driver.out/"42-C-refcoco-K16"/"complete.json"
    receipt = _digest(first)
    driver.fault = None
    driver.shards.clear()
    assert len(driver.run("--resume")["cells"]) == 2
    assert sorted(driver.shards) == [("42-C-refcoco-K32", r) for r in range(4)]
    assert _digest(first) == receipt


def _prepare(driver, *flags):
    with ExitStack() as stack:
        return runner._prepare(driver.args(*flags), driver, 0, stack)


def _change(root, **changes):
    reg = _read(root/"registration.json")
    reg.update(changes)
    _write(root/"registration.json", reg)
    _write(root/"report.json", dict(_read(root/"report.json"), registration_sha256=_hash(reg)))


@pytest.mark.parametrize("fields", [
    dict(split="testA"), dict(split="testB"), dict(split="val"), dict(split="fit"),
    dict(split="confirmation"), dict(mode="profile"), dict(decoder="textaware.unknown:run"),
    dict(budget=64), dict(prompt_width=True), dict(batch_size=0), dict(world_size=1),
    dict(tags=["42-C", "42-C"]), dict(tags=["42-../"]), dict(study="pathways"),
    dict(tags=["42-C", "43-X"]), dict(reuse_vision=1), dict(scalar_shadow=None),
])
def test_invalid_source_refused_before_any_manifest(driver, fields):
    root = driver.add()
    _change(root, **fields)
    with pytest.raises(ValueError):
        _prepare(driver)
    assert not driver.loaded and not driver.restored and not driver.out.exists()


@pytest.mark.parametrize("fault", ["report", "missing", "registration", "readable", "public",
                                   "symlink", "drift", "extra", "wrong_tag", "quota"])
def test_incomplete_or_unbound_sources(driver, fault):
    root = driver.add()
    flags = ()
    if fault == "report":
        _write(root/"report.json", dict(_read(root/"report.json"), recipients=1))
    elif fault == "missing":
        (root/"report.json").unlink()
    elif fault == "registration":
        _change(root, code="b"*64)
    elif fault == "readable":
        (root/"registration.json").chmod(0o644)
    elif fault == "public":
        root.chmod(0o755)
    elif fault == "symlink":
        alias = driver.base/"link"
        alias.symlink_to(root, target_is_directory=True)
        driver.sources[0] = alias
    elif fault == "drift":
        _write(root/"report.json", dict(_read(root/"report.json"), registration_sha256="e"*64))
    elif fault == "extra":
        driver.sources.append(root)
    elif fault == "wrong_tag":
        flags = ("--arms", "D")
    elif fault == "quota":
        flags = ("--photos-per-rank", "4")
    with pytest.raises(ValueError):
        _prepare(driver, *flags)
    assert not driver.out.exists() and not driver.restored


@pytest.mark.parametrize("field,other", [("batch_size", 1), ("panel", "7"*64), ("reuse_vision", True),
                                          ("update", 256), ("limit", 8), ("teacher", "c"*64)])
def test_incompatible_sources(driver, field, other):
    driver.add()
    _change(driver.add(32), **{field: other})
    with pytest.raises(ValueError):
        _prepare(driver)


def test_overlapping_cells_and_output(driver):
    driver.add(tags=("42-A", "42-C"))
    driver.add(tags=("42-C",))
    with pytest.raises(ValueError):
        _prepare(driver)
    driver.out = driver.sources[0]/"shadow"
    with pytest.raises(ValueError):
        _prepare(driver)
    assert not driver.out.exists()


def test_companions_checked_even_on_unscored_pairs(driver, monkeypatch):
    driver.add()
    normal = driver.batches

    def changed(*args):
        batches = normal(*args)
        batches[0][1] = (0, 2)
        return batches

    monkeypatch.setattr(driver, "batches", changed)
    with pytest.raises(ValueError):
        _prepare(driver)


@pytest.mark.parametrize("fault", ["rank", "seal", "report", "extra_rank", "misbound", "checkpoint"])
def test_resume_rejects_corrupt_receipts(driver, fault):
    driver.add()
    driver.run()
    job = _read(driver.out/"registration.json")
    cell = driver.out/"42-C-refcoco-K16"
    if fault == "checkpoint":
        with ExitStack() as stack:
            args = driver.args("--resume")
            _, _, specs = runner._prepare(args, driver, 0, stack)
            specs["42-C"][1].write_text("changed")
            with pytest.raises(ValueError):
                runner._recheck(args, driver, job, specs)
        return
    if fault == "rank":
        (cell/"rank-3.json").unlink()
    elif fault == "extra_rank":
        _write(cell/"rank-4.json", {})
    elif fault == "seal":
        _write(cell/"complete.json", {})
    elif fault == "report":
        _write(driver.out/"report.json", {})
    else:
        shard = _read(cell/"rank-0.json")
        shard["receipt"]["budget"] = 72
        shard["sha256"] = _hash([job["sha256"], cell.name, 0, shard["receipt"]])
        _write(cell/"rank-0.json", shard)
    with pytest.raises(ValueError):
        runner._readback(driver, driver.out, job)


def test_cli_rejects_unsupported_settings(driver):
    driver.add()
    for args in (("--batch-size", "3"), ("--split", "val"), ("--arms", "A", "A"),
                 ("--seeds", "44"), ("--photos-per-rank", "0")):
        with pytest.raises(SystemExit):
            driver.args(*args)


def test_disjoint_single_roots_and_full_grid(driver):
    driver.add(72, tags=("42-A", "42-C", "42-X", "43-A", "43-C", "43-X"))
    driver.add(72, tags=("42-B", "42-D", "43-B", "43-D"))
    driver.add(16, tags=("42-D",), study="pathways")
    report = driver.run("--photos-per-rank", "1")
    assert len(report["cells"]) == 11
    assert Counter(driver.restored) == {(s, a): 4 for s in (42, 43) for a in "ABCDX"}
    assert all(cell["counts"]["photos"] == 4 for cell in report["cells"].values())
    assert len(report["cells"]["42-D-pathways-K16"]["counts"]["conditions"]) == 15
    assert len(report["cells"]["42-D-refcoco-K72"]["counts"]["conditions"]) == 5


def test_divergent_checkpoint_digests_never_share_restore(driver):
    driver.add(16)
    other = driver.add(32)
    _change(other, checkpoints={"42-C": "a"*64})
    with pytest.raises(ValueError):
        _prepare(driver)


def test_checkpoint_changed_when_loading_cannot_be_committed(driver, monkeypatch):
    driver.add()
    restore = driver.restore

    def amended(spec, device):
        if driver.local.rank == 0:
            spec[1].write_bytes(b"changed during restore")
        return restore(spec, device)

    monkeypatch.setattr(driver, "restore", amended)
    driver.barrier = threading.Barrier(4, timeout=10)
    driver.consensus = [None]*4

    def rank_job(rank):
        driver.local.rank = rank
        runner.run(driver.args(), _ctx(rank), driver)

    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = [f.exception(timeout=20) for f in [pool.submit(rank_job, rank) for rank in range(4)]]
    assert all(errors) and any(isinstance(e, ValueError) for e in errors)
    assert not driver.shards and not (driver.out/"report.json").exists()
