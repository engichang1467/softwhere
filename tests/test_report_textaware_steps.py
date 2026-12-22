"""Synthetic four-rank receipts only. Exercise the verifier without disk or devices."""

from contextlib import contextmanager
from fnmatch import fnmatch
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math

import pytest

from textaware import step_sensors
from tools import report_textaware_steps as report


class _Node:
    """In-memory path protocol, including binary reads for the real digest checks."""

    def __init__(self):
        self.children = {}
        self.payload = None

    def __truediv__(self, name):
        return self.children.setdefault(name, _Node())

    def is_file(self):
        return self.payload is not None

    def is_dir(self):
        return bool(self.children)

    def is_symlink(self):
        return False

    def read_bytes(self):
        return self.payload

    def open(self, mode="r", **kwargs):
        return BytesIO(self.payload) if mode == "rb" else StringIO(self.payload.decode())

    def glob(self, pattern):
        return [v for k, v in self.children.items() if fnmatch(k, pattern)]

    def rglob(self, pattern):
        return self.glob(pattern) + [item for child in self.children.values()
                                     for item in child.rglob(pattern)]

    def put(self, obj):
        self.payload = json.dumps(obj, sort_keys=True).encode()

    def get(self):
        return json.loads(self.payload)


@pytest.fixture
def parent(monkeypatch):
    monkeypatch.setattr(step_sensors, "Path", lambda node: node)
    return _Node()


def _hash(s):
    return sha256(s.encode()).hexdigest()


def _seal(root, info):
    ranks = [sha256((root / f"rank-{i}.json").payload).hexdigest() for i in range(4)]
    (root / "complete.json").put(dict(source=info, rank_sha256=ranks))


@contextmanager
def _edit(root, name):
    """Re-seal mutated rank bytes, so semantic tests cannot pass on a hash error."""
    file = root / name
    obj = file.get()
    yield obj
    file.put(obj)
    if name.startswith("rank-"):
        _seal(root, (root / "complete.json").get()["source"])


def _comparison(tokens, drift=False):
    state = dict(exact=not drift, before_step=128, step=129)
    for key, norm in (("grads", .9999995), ("params", 10.), ("update", .02),
                      ("exp_avg", .1), ("exp_avg_sq", .01)):
        d = norm * .001 if drift else 0.
        state[key] = dict(exact=not drift, changed=int(drift), elements=500, max_abs=d,
                          reference_l2=norm, candidate_l2=norm, difference_l2=d, relative_l2=d/norm)
    n = int(drift)
    pred = dict(rows=64, tokens=tokens, site_slots=4608, site_changes=2*n, site_rows_changed=n,
                greedy_changes=n, greedy_rows_changed=n, first_changes=n, logp_changes=3*n,
                max_abs_logp=.025*n)
    return dict(state=state, predictions=pred, train_site_changes=2*n, train_rows_changed=n,
                delta_ce=.125*n, delta_kl=0., delta_preclip=0., exact=not drift, loss_exact=not drift)


def _allocator(peak=12):
    return dict(available=True, scope="allocator_since_reset", peak_bytes=peak * 2**30,
                end_bytes=10 * 2**30, capacity_bytes=31 * 2**30, capacity_source="test")


def _row(seed, rank, phase, window, path, i):
    b = int(path[1]) if path in ("b2", "b4", "b8") else 1
    drift = path == "ray"
    # Different slowest ranks for candidate and reference. Host and resident
    # are the fastest, but neither can become a deployable streaming winner.
    seconds = dict(native=10.501, fixed=10., ray=8., host=7., resident=6.).get(path, 11.)
    elapsed = seconds - .125 * (3 - rank if path == "native" else rank)
    start = 1010. + 13 * i
    ce = 4. + .125 * int(drift)
    row = dict(seed=seed, rank=rank, phase=phase, window=window, path=path, sequence=i,
               width=b, accumulation=64//b, rows=64, answer_tokens=96+rank,
               input_sha256=_hash(f"input-{seed}-{window}-{rank}"), start_sha256=_hash(f"start-{seed}"),
               end_sha256=_hash(f"end-{seed}-{window}-{drift}"), lr=.0000997, next_lr=.0000996,
               ce=ce, kl=.125, loss=ce+.125, diversity=.5, preclip_l2=2., length=45., decoder_length=199.,
               begin=start, end=start+elapsed, elapsed_s=elapsed, restore_s=1., staging_s=.25,
               optimizer_tail_s=.3, wait_s=.1, allocator=_allocator())
    if phase != "warm":
        row["comparison"] = _comparison(row["answer_tokens"], drift)
    return row


def _profile(root, info):
    path = info["candidate"]
    b = report.width(path)
    proof = {k: v for k, v in info.items() if k not in ("candidate", "mode", "order_sha256")}
    proof.update(phase="training_microbatch_replay", path=path, world_size=4, warmup=3,
                 active=5, updates_at_restore=128, optimizer_updates=0, schedule_updates=2000,
                 grad_acc_steps=64//b, batch_size=4*b, fixed_padding=True, deferred=path == "deferred",
                 ranks=[])
    summary = dict(arm="C", seed=info["seed"], active_steps=5, ranks=[])
    for r in range(4):
        folder = root / "profile" / f"rank-{r}"
        plane, trace = f"plane-{path}-{r}", f"trace-{path}-{r}"
        (folder / "test.xplane.pb").payload = plane.encode()
        (folder / "test.pt.trace.json").payload = trace.encode()
        row = dict(rank=r, xplane_sha256=_hash(plane), trace_sha256=_hash(trace))
        proof["ranks"].append(row)
        summary["ranks"].append(dict(**row, peak_hbm_gib=11., lifetime_peak_gib=12.,
                                     capacity_gib=31., marker_median_ms=31., duty_cycle_pct=60.))
    (root / "profile" / "capture.json").put(proof)
    (root / "figures" / "summary.json").put(summary)


def _job(parent, seed=42, mode="screen", candidate=None):
    tag = f"s{seed}{mode}{candidate or ''}"
    root = parent / tag
    info = dict(seed=seed, arm="C", updates=128, epoch=0, mode=mode, candidate=candidate, sample_count=558115,
                teacher_sha256=_hash("teacher"), order_sha256=_hash(f"order-{seed}"),
                selector_sha256=_hash(f"selector-{seed}"), checkpoint_sha256=_hash(f"checkpoint-{seed}"))
    timing = dict(seed=seed, mode=mode, ready=True, shutdown_ack=True, sensor_nonempty=True,
                  driver_exit=0, service_exit=0, monitor_exit=-15, exit=0, startup_s=3., teardown_s=2.,
                  startup_start_epoch_s=997., startup_end_epoch_s=1000., driver_start_epoch_s=1000.,
                  driver_end_epoch_s=1200., driver_s=200., teardown_start_epoch_s=1200., teardown_end_epoch_s=1202.)
    (root / "timing.json").put(timing)
    (root / "exit").put(0)
    sensor = dict(hbm_pct=[25]*4, duty_pct=[65]*4, tensorcore_pct=[10]*4)
    (root / "sensor.jsonl").payload = "".join(
        json.dumps(dict(sensor, unix=1000.1+i/2))+"\n" for i in range(400)).encode()
    if mode == "profile":
        _profile(root, info)
    for r in range(4):
        shard = dict(rank=r, source=info, init_s=3.+r)
        if mode in ("screen", "pairs"):
            order = [(phase, w, path) for phase, w, paths in report.schedule(seed, mode, candidate)
                     for path in paths]
            shard["records"] = [_row(seed, r, phase, w, path, i)
                                for i, (phase, w, path) in enumerate(order)]
        else:
            shard["input_sha256"] = _hash(f"input-{seed}-0-{r}")
            if mode in ("smoke", "recovery"):
                shard.update(verified_rows=64, ray_passes=2, start_sha256=_hash(f"start-{seed}"))
            if mode == "smoke":
                row = _row(seed, r, "screen", 0, "native", 0)
                shard["self_check"] = row.pop("comparison")
                for key in ("phase", "sequence"):
                    row.pop(key)
                shard["smoke"] = row
            if mode == "components":
                row = dict(h2d_ms=1., valid_ms=2., forward_ms=3., backward_ms=4., total_ms=10.)
                shard["components"] = dict(active=5, warmup=3, loss=4., native=[row]*5, local=[row]*5)
            if mode == "profile":
                shard.update(warmup=3, active=5, optimizer_updates=0)
        (root / f"rank-{r}.json").put(shard)
    _seal(root, info)
    return tag


def _study(parent, winner="fixed"):
    spec = {}
    for seed in (42, 43):
        jobs = {m: _job(parent, seed, m) for m in ("smoke", "recovery", "components", "screen")}
        for path in ("native", winner):
            jobs["profile_"+path] = _job(parent, seed, "profile", path)
        jobs["pairs"] = _job(parent, seed, "pairs", winner)
        spec[str(seed)] = jobs
    return spec


@pytest.mark.parametrize("missing", ["timing.json", "complete.json", "exit"])
def test_missing_artifact(parent, missing):
    tag = _job(parent, mode="recovery")
    (parent / tag / missing).payload = None
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "recovery")


def test_native_control_vs_exact_and_drifted_ranks(parent):
    tag = _job(parent)
    attempt = report.attempt(parent, tag, 42, "screen")
    native, fixed, ray = (attempt["steps"]["0/" + p] for p in ("native", "fixed", "ray"))
    assert native["elapsed"] == [10.501 - .125*i for i in (3, 2, 1, 0)]
    assert native["summary"]["rate"] == pytest.approx(256 / 10.501)
    assert fixed["summary"]["rate"] == pytest.approx(25.6)
    assert fixed["comparison"]["exact"] and fixed["comparison"]["loss_exact"]
    assert fixed["summary"]["grad"] == 2 and fixed["summary"]["clip"] == .9999995
    assert fixed["order_digest"] == native["order_digest"]
    comparison = ray["comparison"]
    assert not comparison["exact"] and not comparison["loss_exact"]
    assert comparison["rows"] == 256 and comparison["tokens"] == 390
    assert comparison["train_site_changes"] == comparison["site_changes"] == 8
    assert comparison["greedy_changes"] == comparison["first_changes"] == 4
    assert comparison["logp_changes"] == 12 and comparison["max_abs_logp"] == .025
    assert ray["summary"]["rel"] == pytest.approx(.001)
    assert attempt["steps"]["0/repeat"]["summary"]["exact"]
    json.dumps(attempt, allow_nan=False)


@pytest.mark.parametrize("field,value", [
    ("driver_exit", 1), ("service_exit", 3), ("monitor_exit", 1), ("exit", 5), ("ready", False),
    ("shutdown_ack", False), ("sensor_nonempty", False), ("seed", 43), ("mode", "pairs"),
    ("startup_s", 0), ("driver_s", math.nan), ("teardown_s", math.inf), ("monitor_exit", -15.0),
])
def test_failed_launcher(parent, field, value):
    tag = _job(parent, mode="smoke")
    with _edit(parent / tag, "timing.json") as timing:
        timing[field] = value
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "smoke")


@pytest.mark.parametrize("monitor", [0, -15])
def test_valid_launcher_with_gaps_and_submicrosecond_jitter(parent, monitor):
    tag = _job(parent, mode="recovery")
    with _edit(parent / tag, "timing.json") as timing:
        timing.update(monitor_exit=monitor, startup_start_epoch_s=996.5, startup_end_epoch_s=999.5,
                      teardown_start_epoch_s=1200.25, teardown_end_epoch_s=1202.25)
        timing["driver_s"] += 5e-7
    assert report.attempt(parent, tag, 42, "recovery")["wall"]["driver_s"] == timing["driver_s"]


@pytest.mark.parametrize("key", ["exit", "driver_exit", "service_exit", "monitor_exit", "exit_file"])
@pytest.mark.parametrize("value", [False, 0.0])
def test_zero_exits_require_integers(parent, key, value):
    tag = _job(parent, mode="recovery")
    root = parent / tag
    if key == "exit_file":
        (root / "exit").put(value)
    else:
        with _edit(root, "timing.json") as timing:
            timing[key] = value
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "recovery")


@pytest.mark.parametrize("key", ["ready", "shutdown_ack", "sensor_nonempty"])
@pytest.mark.parametrize("value", [1, "false"])
def test_launcher_flags_require_literal_true(parent, key, value):
    tag = _job(parent, mode="recovery")
    with _edit(parent / tag, "timing.json") as timing:
        timing[key] = value
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "recovery")


@pytest.mark.parametrize("phase", ["startup", "driver", "teardown"])
@pytest.mark.parametrize("fault", ["start", "end", "missing_duration", "reverse", "duration", "nonfinite"])
def test_each_launcher_clock_is_complete_and_consistent(parent, phase, fault):
    tag = _job(parent, mode="recovery")
    start, end = phase + "_start_epoch_s", phase + "_end_epoch_s"
    with _edit(parent / tag, "timing.json") as timing:
        if fault in ("start", "end"):
            del timing[start if fault == "start" else end]
        elif fault == "missing_duration":
            del timing[phase + "_s"]
        elif fault == "reverse":
            timing[start], timing[end] = timing[end], timing[start]
        elif fault == "duration":
            timing[phase + "_s"] += 2e-6
        else:
            timing[end] = math.nan
    with pytest.raises((ValueError, KeyError)):
        report.attempt(parent, tag, 42, "recovery")


def test_long_driver_does_not_relax_absolute_duration_tolerance(parent):
    tag = _job(parent, mode="recovery")
    with _edit(parent / tag, "timing.json") as timing:
        # A relative tolerance of 1e-9 would wrongly admit this two-microsecond difference.
        timing.update(driver_end_epoch_s=11000., driver_s=10000.000002,
                      teardown_start_epoch_s=11000., teardown_end_epoch_s=11002.)
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "recovery")


@pytest.mark.parametrize("phase,shift", [("startup", .25), ("teardown", -.25)])
def test_each_launcher_phase_is_ordered(parent, phase, shift):
    tag = _job(parent, mode="recovery")
    with _edit(parent / tag, "timing.json") as timing:
        # Duration and both local clocks stay consistent. Only cross-phase order fails.
        for boundary in ("start", "end"):
            timing[f"{phase}_{boundary}_epoch_s"] += shift
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "recovery")


def test_nested_kineto_trace_and_duplicate_rejection(parent):
    tag = _job(parent, mode="profile", candidate="fixed")
    folder = parent / tag / "profile" / "rank-2"
    payload = folder.children.pop("test.pt.trace.json").payload
    (folder / "nested" / "kineto.trace.json").payload = payload
    assert len(report.attempt(parent, tag, 42, "profile", "fixed")["profile"]) == 4
    (folder / "second.pt.trace.json").payload = payload
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "profile", "fixed")


@pytest.mark.parametrize("fault", ["exit", "missing", "bytes", "duplicate", "wrong_rank", "source", "init"])
def test_broken_seal_or_receipt(parent, fault):
    tag = _job(parent, mode="recovery")
    root = parent / tag
    file = root / "rank-2.json"
    if fault == "exit":
        (root / "exit").put(1)
    elif fault == "missing":
        file.payload = None
    elif fault == "bytes":
        file.payload += b" "
    elif fault == "duplicate":
        file.payload = b'{"rank":2,' + file.payload[1:]
        _seal(root, (root / "complete.json").get()["source"])
    else:
        with _edit(root, "rank-2.json") as shard:
            if fault == "source":
                shard["source"]["checkpoint_sha256"] = _hash("stale")
            elif fault == "wrong_rank":
                shard["rank"] = 1
            else:
                shard["init_s"] = -1
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "recovery")


@pytest.mark.parametrize("field,value", [
    ("path", "b4"), ("width", 4), ("accumulation", 31), ("seed", 43), ("rank", 1),
    ("sequence", 1), ("window", 1), ("phase", "warm"), ("rows", 63), ("answer_tokens", 97),
    ("start_sha256", _hash("new")), ("end_sha256", _hash("other")), ("input_sha256", _hash("bad")),
    ("next_lr", .1), ("lr", .1), ("elapsed_s", 0.), ("begin", 1), ("end", 1201.),
    ("optimizer_tail_s", 12.), ("wait_s", -1.), ("loss", -math.inf), ("ce", math.nan),
])
def test_reject_resealed_update(parent, field, value):
    tag = _job(parent, candidate="b2")
    with _edit(parent / tag, "rank-0.json") as shard:
        shard["records"][3][field] = value
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 42, "screen", "b2")


@pytest.mark.parametrize("fault", ["partial", "overlap", "order", "reused_window", "treatment"])
def test_pair_order_and_exposure(parent, fault):
    tag = _job(parent, 43, "pairs", "fixed")
    with _edit(parent / tag, "rank-0.json") as shard:
        rows = shard["records"]
        assert [x["path"] for x in rows[2:6]] == ["fixed", "native", "native", "fixed"]
        if fault == "partial":
            rows.pop()
        elif fault == "overlap":
            # Still ordered on this rank, but overlaps rank 3's native trial.
            rows[4]["begin"] = rows[3]["begin"] + 10.25
            rows[4]["end"] = rows[4]["begin"] + rows[4]["elapsed_s"]
        elif fault == "order":
            rows[2]["path"], rows[3]["path"] = rows[3]["path"], rows[2]["path"]
        elif fault == "reused_window":
            for row in rows[-2:]:
                row["input_sha256"] = rows[0]["input_sha256"]
    with pytest.raises(ValueError):
        report.attempt(parent, tag, 43, "pairs", "ray" if fault == "treatment" else "fixed")


@pytest.mark.parametrize("fault", ["clip", "zero", "step", "state", "exact", "tokens", "sites", "no_update"])
def test_noncomparable_state_or_prediction_counts(fault):
    native = [_row(42, i, "screen", 0, "native", 1) for i in range(4)]
    rows = [_row(42, i, "screen", 0, "fixed", 3) for i in range(4)]
    for row in rows:
        cmp = row["comparison"]
        state = cmp["state"]
        if fault == "clip":
            state["grads"]["candidate_l2"] = 1.1
        elif fault == "zero":
            state["grads"]["candidate_l2"] = 0.
        elif fault == "step":
            state["step"] = 130
        elif fault == "state":
            state["params"]["changed"] = 2
        elif fault == "exact":
            cmp["exact"] = False
        elif fault == "tokens":
            cmp["predictions"]["tokens"] -= 1
        elif fault == "sites":
            cmp["predictions"]["site_slots"] -= 1
        else:
            state["update"]["candidate_l2"] = 0.
    with pytest.raises(ValueError):
        report._parity(rows, native)


def test_headroom_fallback_and_worst_chip():
    entry = dict(device=[_allocator() for _ in range(4)], summary={"hbm": [25.]*4},
                 sensor=dict(sample_count=10, flags={"incomplete_samples": False}))
    assert report.headroom(entry) == pytest.approx(.6)
    entry["device"][2] = dict(available=False)
    assert report.headroom(entry) is None
    profile = [dict(peak_hbm_gib=12., lifetime_peak_gib=None, capacity_gib=31.) for _ in range(4)]
    profile[2].update(lifetime_peak_gib=20., capacity_gib=25.)
    assert report.headroom(entry, profile) == pytest.approx(.2)
    entry["summary"]["hbm"][1] = 90.
    assert report.headroom(entry, profile) == pytest.approx(1 - 32*.9/30)
    entry["sensor"]["flags"]["incomplete_samples"] = True
    assert report.headroom(entry, profile) is None
    entry["sensor"].update(flags={}, sample_count=4)
    assert report.headroom(entry, profile) is None
    assert report.can_double([.55, .7])
    for margins in ([.549, .9], [None, .9], [.9]):
        assert not report.can_double(margins)


def test_exact_ten_percent_capacity_margin_is_eligible():
    entry = dict(device=[_allocator(27) for _ in range(4)], summary={"hbm": [25.]*4},
                 sensor=dict(sample_count=10, flags={}))
    margin = report.headroom(entry)
    # 27 GiB of the conservative 30 GiB capacity leaves exactly 10%.
    assert margin == pytest.approx(.1)
    assert report.choose({"fixed": _choices(1.1, 1.2, free=margin)}) == "fixed"


def _choices(a, b, exact=True, free=.2):
    return [dict(headroom=free, exact=exact, ratio=x) for x in (a, b)]


def test_choose_exact_then_weaker_seed_then_mean_then_name():
    choices = dict(ray=_choices(3., 4., False), fixed=_choices(1.15, 1.15),
                   deferred=_choices(2., 1.14), b8=_choices(5., 5., free=.099))
    assert report.choose(choices) == "fixed"
    choices["deferred"] = _choices(2., 1.15)
    assert report.choose(choices) == "deferred"
    choices["b2"] = _choices(1.15, 2.)
    assert report.choose(choices) == "b2"
    assert report.choose(dict(reversed(list(choices.items())))) == "b2"
    assert report.choose({"fixed": _choices(1., 1.), "ray": _choices(1.1, 1.2, False)}) == "ray"
    assert report.choose({"b4": _choices(2., 3., free=None)}) == "resident"
    for invalid in ({"resident": _choices(2., 2.)}, {"host": _choices(3., 3.)},
                    {"ray": _choices(2., math.nan)}, {"b2": _choices(2., 2.)[:1]}):
        with pytest.raises(ValueError):
            report.choose(invalid)


def _records(root, path, window):
    """Edit the same measured path on every rank while retaining its position."""
    for rank in range(4):
        with _edit(root, f"rank-{rank}.json") as shard:
            row, = [r for r in shard["records"] if r["path"] == path and r["window"] == window
                    and r["phase"] in ("screen", "pair")]
            yield row


@pytest.mark.parametrize("seconds,passes", [(10.501, True), (10.5, False), (10.499, False)])
def test_final_strict_throughput_every_pair(parent, seconds, passes):
    spec = _study(parent)
    for row in _records(parent / spec["43"]["pairs"], "native", 6):
        if row["rank"] == 3:
            row.update(elapsed_s=seconds, end=row["begin"]+seconds)
    result, charts = report.study(parent, spec, final=True)
    assert result["candidate"] == charts["candidate"] == "fixed"
    assert result["passed"] is passes
    for key, expected in (("42", 6), ("43", 6 if passes else 5)):
        job = result["attempts"][key]["pairs"]
        assert job["paired"]["wins_over_5pct"] == expected
        assert job["paired"]["all_over_5pct"] is (expected == 6)
        assert job["paired"]["savings_pct"]["max"] < 5  # Time saving is a different gate.
        assert len(charts["seeds"][key]["pairs"]) == 6
        assert len(job["headroom"]) == 12
    assert result["attempts"]["43"]["pairs"]["paired"]["throughput_gain_pct"]["min"] == pytest.approx(
        100 * (seconds / 10 - 1))
    json.dumps([result, charts], allow_nan=False)


@pytest.mark.parametrize("fault", ["drift", "memory", "lost_samples"])
def test_fast_pair_can_still_fail(parent, fault):
    spec = _study(parent)
    root = parent / spec["42"]["pairs"]
    if fault == "lost_samples":
        (root / "sensor.jsonl").payload = b""
    else:
        for row in _records(root, "fixed", 4):
            if fault == "drift":
                row.update(comparison=_comparison(row["answer_tokens"], True),
                           end_sha256=_hash("different"), ce=4.125, loss=4.25)
            elif row["rank"] == 1:
                row["allocator"] = _allocator(28)
    result, _ = report.study(parent, spec, final=True)
    assert result["attempts"]["42"]["pairs"]["paired"]["all_over_5pct"]
    assert not result["passed"]


def test_resident_is_a_nonqualifying_fallback(parent):
    spec = _study(parent, winner="resident")
    for jobs in spec.values():
        for path in ("fixed", "deferred", "ray"):
            for row in _records(parent / jobs["screen"], path, 0):
                row["allocator"] = _allocator(29)
    result, _ = report.study(parent, spec, final=True)
    assert result["candidate"] == "resident" and not result["passed"]
    assert all(run["pairs"]["paired"]["all_over_5pct"] for run in result["attempts"].values())


def test_width_chain_and_matching_width_control(parent):
    spec = _study(parent)
    for s, jobs in spec.items():
        del jobs["pairs"]
        jobs["b2"] = _job(parent, int(s), "screen", "b2")
    result, charts = report.study(parent, spec)
    assert charts is None and result["next_width"] == "b4" and not result["passed"]
    for row in _records(parent / spec["43"]["b2"], "native", 0):
        row["end_sha256"] = _hash("wrong-native")
    for row in _records(parent / spec["43"]["b2"], "b2", 0):
        row["end_sha256"] = _hash("wrong-native")
    with pytest.raises(ValueError, match="Native control"):
        report.study(parent, spec)


@pytest.mark.parametrize("fault", ["cross_seed", "repeat", "cold", "recovery", "no_profile",
                                   "changed_profile", "missing_seed", "reused_tag", "skipped_width"])
def test_study_identity_and_controls(parent, fault):
    spec = _study(parent)
    jobs = spec["42"]
    if fault == "cross_seed":
        jobs["pairs"], spec["43"]["pairs"] = spec["43"]["pairs"], jobs["pairs"]
    elif fault == "repeat":
        with _edit(parent / jobs["screen"], "rank-1.json") as shard:
            cmp = shard["records"][-1]["comparison"]
            cmp["predictions"].update(greedy_changes=1, greedy_rows_changed=1)
            cmp["exact"] = False
    elif fault == "cold":
        for rank in range(4):
            with _edit(parent / jobs["smoke"], f"rank-{rank}.json") as shard:
                shard["smoke"]["end_sha256"] = _hash("wrong-cold-end")
    elif fault == "recovery":
        with _edit(parent / jobs["recovery"], "rank-0.json") as shard:
            shard["input_sha256"] = _hash("shuffled")
    elif fault == "no_profile":
        del jobs["profile_fixed"]
    elif fault == "changed_profile":
        (parent / jobs["profile_native"] / "profile" / "rank-1" / "test.xplane.pb").payload = b"replaced"
    elif fault == "missing_seed":
        del spec["43"]
    elif fault == "reused_tag":
        jobs["recovery"] = jobs["smoke"]
    else:
        for s, block in spec.items():
            block["b4"] = _job(parent, int(s), "screen", "b4")
    with pytest.raises(ValueError):
        report.study(parent, spec, final=True)


@pytest.mark.parametrize("fault", [
    "native_self", "warm_width", "first_token", "preclip", "profile_treatment", "rotated_reuse",
])
def test_final_must_not_certify_inconsistent_evidence(parent, fault):
    spec = _study(parent)
    jobs = spec["43"]
    if fault == "native_self":
        for row in _records(parent / jobs["screen"], "native", 0):
            # The screen's self-comparison should be exact even if the
            # candidate, smoke and repeated native controls look fine.
            row["comparison"]["exact"] = False
            row["comparison"]["predictions"].update(greedy_changes=1, greedy_rows_changed=1)
    elif fault == "warm_width":
        with _edit(parent / jobs["pairs"], "rank-1.json") as shard:
            shard["records"][0]["accumulation"] = 1
    elif fault == "first_token":
        for row in _records(parent / jobs["pairs"], "fixed", 5):
            row["comparison"]["predictions"]["first_changes"] = 1  # zero total changes
    elif fault == "preclip":
        for path in ("fixed", "native"):
            for row in _records(parent / jobs["pairs"], path, 2):
                row["preclip_l2"] = 0.  # cannot have a nonzero clipped gradient
    elif fault == "profile_treatment":
        with _edit(parent / jobs["profile_fixed"] / "profile", "capture.json") as proof:
            proof["deferred"] = True  # incompatible with the fixed-only treatment
    else:
        # Reuse all four input shards of the first confirmation in the sixth.
        # Per-rank uniqueness and a digest of the ordered list cannot catch this.
        for path in ("native", "fixed"):
            for row in _records(parent / jobs["pairs"], path, 6):
                source = (row["rank"] + 1) % 4
                row["input_sha256"] = _hash(f"input-43-1-{source}")
                row["answer_tokens"] = row["comparison"]["predictions"]["tokens"] = 96 + source
    try:
        result, _ = report.study(parent, spec, final=True)
    except ValueError:
        return
    assert not result["passed"]


def _bridged(parent, drift=True):
    spec = _study(parent)
    for key, jobs in spec.items():
        seed = int(key)
        jobs["bridge"] = _job(parent, seed, "bridge")
        for rank in range(4):
            part = f"rank-{rank}.json"
            with _edit(parent / jobs["bridge"], part) as shard:
                series = [_row(seed, rank, phase, 0, "native", i)
                          for i, phase in enumerate(("cold", "warm", "repeat"))]
                # A standard warmup does not run the extra prediction pass.
                series[1]["comparison"] = _comparison(96+rank, drift)
                if drift:
                    series[0]["end_sha256"] = _hash("cold")
                shard["records"] = series
            if drift:
                with _edit(parent / jobs["screen"], part) as shard:
                    shard["records"][0]["end_sha256"] = _hash("cold")
                with _edit(parent / jobs["smoke"], part) as shard:
                    shard["smoke"]["end_sha256"] = _hash("cold")
    return spec


@pytest.mark.parametrize("drift", [False, True])
def test_native_bridge_is_diagnostic_even_if_fast_and_exact(parent, drift):
    spec = _bridged(parent, drift)
    result, charts = report.study(parent, spec, final=True)
    assert result["bridge_diagnostic"] and result["passed"] is False
    assert result["cross_start_exact"] == {"42": not drift, "43": not drift}
    assert result["attempts"]["42"]["bridge"]["native"]["warm"]["comparison"]["exact"] is not drift
    assert charts["candidate"] == "fixed"
    if drift:
        for jobs in spec.values():
            jobs.pop("bridge")
        with pytest.raises(ValueError, match="Native baseline does not reproduce"):
            report.study(parent, spec, final=True)


@pytest.mark.parametrize("fault", ["one_seed", "wrong_cold", "wrong_warm", "lost_rank", "duplicate_order",
                                    "wrong_path", "wrong_exposure", "repeat_loss", "first_warmup", "width"])
def test_native_bridge_rejects_missing_or_incomparable_evidence(parent, fault):
    spec = _bridged(parent)
    jobs = spec["43"]
    if fault == "one_seed":
        jobs.pop("bridge")
    elif fault == "width":
        jobs["b2"] = _job(parent, 43, "screen", "b2")
    else:
        job = jobs["screen" if fault == "first_warmup" else "bridge"]
        for r in range(4):
            with _edit(parent / job, f"rank-{r}.json") as shard:
                entries = shard["records"]
                if fault in ("wrong_cold", "first_warmup"):
                    entries[0]["end_sha256"] = _hash("invented")
                elif fault == "wrong_warm":
                    entries[1]["end_sha256"] = entries[2]["end_sha256"] = _hash("invented")
                elif fault == "lost_rank" and r == 2:
                    entries.pop()
                elif fault == "duplicate_order":
                    entries[2]["begin"] = entries[1]["begin"]
                elif fault == "wrong_path":
                    entries[1]["path"] = "ray"
                elif fault == "wrong_exposure":
                    entries[2]["input_sha256"] = _hash(str(r))
                elif fault == "repeat_loss":
                    entries[2]["comparison"]["loss_exact"] = False
    with pytest.raises(ValueError):
        report.study(parent, spec, final=True)
