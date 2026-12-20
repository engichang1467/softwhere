"""Synthetic evidence only. The archive and all four shards live in memory."""

from hashlib import blake2b, sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

import signal_receipt as sr


N = 2019
BASE = [37*y + x for y in range(0, 37, 4) for x in range(0, 37, 4)][:72]
H = "a" * 64


def _slot(key, seed):
    return int(blake2b(f"{seed}:0:{key!r}".encode(), digest_size=16).hexdigest(), 16) % 72


def _key(slot, seed=42):
    return next(k for i in range(2000) if _slot(k := f"special-{slot}-{i}", seed) == slot)


def _row(t, kind="plain"):
    native = BASE.copy()
    if kind == "conflict":
        native = [0, 2] + BASE[1:71]
    if kind == "missing":
        native = [2, 74, 76, 0] + BASE[1:69]
    taken = {37*r + c for s in native[:t]
             for r in range(max(0, s//37 - 1), min(37, s//37 + 2))
             for c in range(max(0, s%37 - 1), min(37, s%37 + 2))}
    row = dict(original=native, step=t, owner=t//18, eligible=1369-len(taken),
               mismatch=False, original_score=2., score_sha256=H, valid=1000, skip=None)
    if kind == "missing":
        return dict(row, skip="no eligible neighbor", outcome="no eligible neighbor")
    ex = native.copy()
    ex[t] += 1 if ex[t] % 37 < 36 else -1
    rp = ex.copy()
    if kind == "conflict":
        return dict(row, exchange=ex, replay=[1] + BASE[1:], alternative_score=1.,
                    skip="exchange: illegal", outcome="exchange: illegal")
    changed = kind in ("positive", "negative", "disagree", "weak", "tie", "void")
    if changed:
        rp[t+1] += 37
    row.update(exchange=ex, replay=rp, alternative_score=1., slots=int(changed), changed=int(changed),
               later_map=changed and t % 18 == 17)
    if kind == "void":
        return dict(row, valid=0, outcome="void")
    hashes = [H, "b" * 64, ("c" if changed else "b") * 64]
    row.update(features=hashes.copy(), masks=hashes.copy(), loss=[1., .75, .75],
               outcome="both_prefer_alternative")
    if kind == "tie":
        row.update(loss=[1., 1., .75], outcome="tie")
    elif changed:
        row.update(loss=[1., 1.25, .75], fp64=[1., 1.125, .875], outcome="replay_only")
        if kind == "negative":
            row.update(loss=[1., .75, 1.25], fp64=[1., .875, 1.125], outcome="exchange_only")
        elif kind == "disagree":
            row["fp64"] = [1., .875, 1.125]
        elif kind == "weak":
            row["loss"][1] = 1. + 2**-15
    return row


def _arms(frozen, idx, slots, signs):
    n = len(signs)
    arms, jobs = {"frozen": frozen}, {}
    for j, name in enumerate(sr.ARMS):
        score = np.full((4, 1369), -1e-6, np.float32)
        for m in range(4):
            score[m, BASE] = np.arange(72, 0, -1) + 100*m + j
        native = BASE.copy()
        if j == 0:  # Tied alternative, lower flat ID wins.
            score[0, 1] = score[0, 0]
        if j == 4:  # The trained layout can differ from the frozen one.
            score[0, 1] = score[0, 0] + 1
            native[0] = 1
        margins = np.zeros(n)
        for i in idx:
            t = slots[i]
            x = BASE[t]
            y = x + (1 if x % 37 < 36 else -1)
            margins[i] = float(score[t//18, y]) - float(score[t//18, x])
        arms[name] = dict(scores=np.broadcast_to(score, (n, 4, 1369)), pixels=frozen["pixels"],
                          sites=np.broadcast_to(np.array(native, np.int64), (n, 72)),
                          signs=signs.copy(), margins=margins)
        signed = margins[idx] * signs[idx]
        metrics = {"eval/confirmed": len(idx), "eval/agreed": int((signed > 0).sum()),
                   "eval/margin_ties": int((signed == 0).sum()), "eval/signed_margin": float(signed.mean())}
        jobs[name] = {"done": {"metrics": metrics}}
    return arms, {"jobs": jobs}


def _encode(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False).encode()


class Memory:
    def __init__(self, files):
        self.files = files

    def __truediv__(self, name):
        return SimpleNamespace(read_bytes=lambda: self.files[name])


def _study(seed):
    keys = [_key(t, seed) for t in (0, 17, 18, 36, 71, 3, 54, 35, 20, 40)]
    keys += [f"synthetic-only-{i}" for i in range(N-len(keys))]
    steps = [_slot(k, seed) for k in keys]
    count = sr.credit._CONFIRMED[seed]
    idx = [1, 2, 6] + [i for i in range(810, N) if steps[i] != 71][:count-3]
    kinds = ["conflict", "negative", "positive", "void", "plain", "missing", "positive", "tie"]
    kinds += ["plain"] * (N - len(kinds))
    kinds[8:10] = ["disagree", "weak"]
    for i in idx[3:]:
        kinds[i] = "positive"
    signs = np.zeros(N, np.int8)
    signs[idx] = 1
    signs[1] = -1
    labels = np.full((N, 1369), -1, np.int16)
    labels[:810, :30] = np.repeat(np.arange(10), 3)
    labels[:389, 30:33] = 10
    info = dict(calibrated=N, calibration_order=sr.digest(keys), role="probe", mode="budget-replay",
                commit=sr.reference._COMMIT, seed=seed, mask="eager_bounded", projection="dense",
                world_size=4, inference_batch=1, updates=0, distance=2, ignore_index=255,
                interventions=sr.probes.PROBES, sparse_update=0, tie=1e-6, robust=1e-4,
                score_sha256=[sr.reference._SCORE[s] for s in (42, 43)],
                probe_sha256=sr.reference._READOUT[seed], reference_sha256=sr.reference.PHYSICAL[seed])
    identity = sr.digest(info)
    shards = [bytearray() for _ in range(4)]
    original = np.empty((N, 72), np.int64)
    pixels = np.empty(N, np.int64)
    templates = [_row(t) for t in range(72)]
    for i, (key, t, kind) in enumerate(zip(keys, steps, kinds, strict=True)):
        row = templates[t] if kind == "plain" else _row(t, kind)
        original[i], pixels[i] = row["original"], row["valid"]
        group = {m: {"score_sha256": H} for m in sr.probes.PROBES}
        group["soft72"] = row
        rec = dict(rank=i % 4, identity=identity, key=key, probes=group)
        shards[i % 4].extend(_encode(rec) + b"\n")
    weak = kinds.count("weak") + kinds.count("disagree")
    metrics = {"audit/exact": 1, "probe/attempted": N*7, "soft72/legal": N-2,
               "soft72/changed": count+weak+2, "soft72/reversed": count+weak, "soft72/robust": count}
    report = dict(probes=[sha256(s).hexdigest() for s in shards], metrics=metrics)
    files = {f"probes-{r}.jsonl": bytes(raw) for r, raw in enumerate(shards)}
    files.update({"run.json": _encode(info), "scoring.json": _encode(report),
                  "complete.json": _encode(dict(identity=identity, scoring_sha256=sr.digest(report)))})
    frozen = dict(sites=original, pixels=pixels, targets=labels.max(axis=1).astype(np.int64)+1)
    arms, published = _arms(frozen, idx, steps, signs)
    panel = SimpleNamespace(arms=arms, seed=seed, labels=labels, published=published,
                            keys=keys, scenes=[str(i % 2010) for i in range(N)])
    return panel, files


@pytest.fixture(scope="module")
def study():
    return _study(42)


def _mount(monkeypatch, panel, files):
    # Exercise the real _archive and _keys implementations with a fake path.
    monkeypatch.setattr(sr.credit, "Path", lambda _: Memory(files))
    monkeypatch.setitem(sr.credit._ORDER, panel.seed, (sr.digest(panel.keys), ""))
    monkeypatch.setitem(sr.credit._PROBE, panel.seed, sha256(files["complete.json"]).hexdigest())


def _seal(files):
    info, report = (json.loads(files[k]) for k in ("run.json", "scoring.json"))
    report["probes"] = [sha256(files[f"probes-{r}.jsonl"]).hexdigest() for r in range(4)]
    files["scoring.json"] = _encode(report)
    files["complete.json"] = _encode(dict(identity=sr.digest(info), scoring_sha256=sr.digest(report)))


@pytest.mark.parametrize("seed", [42, 43])
def test_full_hydration_order_support_and_privacy(monkeypatch, study, seed):
    panel, files = study if seed == 42 else _study(seed)
    _mount(monkeypatch, panel, files)
    p, audit = sr.hydrate(panel)
    assert set(p) == {"sites", "ok", "robust", "step", "gain"}
    for name, shape, dtype in (("sites", (N, 3, 72), np.int64), ("gain", (N, 2), np.float64),
                               ("ok", (N,), bool), ("robust", (N,), bool), ("step", (N,), np.int64)):
        assert p[name].shape == shape and p[name].dtype == dtype
    assert p["step"].tolist() == [_slot(k, seed) for k in panel.keys]
    assert np.array_equal(p["sites"][:, 0], panel.arms["frozen"]["sites"])
    assert np.flatnonzero(~p["ok"]).tolist() == [0, 3, 5]
    assert np.all(p["sites"][~p["ok"]] == p["sites"][~p["ok"], :1])
    assert not p["gain"][~p["ok"]].any()
    assert p["gain"][[1, 2, 7]].tolist() == [[.25, -.25], [-.25, .25], [0., .25]]
    assert np.flatnonzero(p["robust"][:810]).tolist() == [1, 2, 6]
    assert p["sites"][1, 1, 17] == p["sites"][1, 2, 17] != p["sites"][1, 0, 17]
    assert p["sites"][1, 1, 18] != p["sites"][1, 2, 18]
    assert not np.shares_memory(p["sites"], panel.arms["frozen"]["sites"])
    n = 147 if seed == 42 else 157
    assert audit["images"] == N and audit["ok"] == N-3 and audit["accepted"] == N-4
    assert audit["no_neighbor"] == audit["conflict"] == audit["void"] == audit["ties"] == 1
    assert audit["robust"] == n and audit["reversed"] == n+2 and audit["arm_checks"] == n*5
    assert audit["crowded_components"] == 8489 and audit["crowded"] == 810
    assert audit["crowded_ok"] == 807 and audit["crowded_robust"] == 3
    assert audit["receipt_sha256"] == sha256(files["complete.json"]).hexdigest()
    assert audit["shard_sha256"] == json.loads(files["scoring.json"])["probes"]
    assert all(type(v) is int or (k.endswith("_sha256") and
               (sr._hash(v) or isinstance(v, list) and all(map(sr._hash, v)))) for k, v in audit.items())
    assert "synthetic-only" not in json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize("target", ["complete.json", "run.json", "scoring.json", "probes-0.jsonl"])
def test_corrupt_pins(monkeypatch, study, target):
    panel, files = study
    files = files.copy()
    _mount(monkeypatch, panel, files)
    files[target] = b"{}" if target.endswith(".json") else files[target] + b" "
    with pytest.raises(ValueError):
        sr.hydrate(panel)


@pytest.mark.parametrize("field,value", [
    ("commit", "f"*40), ("calibration_order", H), ("probe_sha256", H),
    ("score_sha256", [H, H]), ("sparse_update", 8), ("tie", 1e-5),
    ("role", "score"), ("world_size", 1), ("seed", 43)
])
def test_wrong_design_even_when_resealed(monkeypatch, study, field, value):
    panel, files = study
    files = files.copy()
    files["run.json"] = _encode({**json.loads(files["run.json"]), field: value})
    _seal(files)
    _mount(monkeypatch, panel, files)
    with pytest.raises(ValueError):
        sr._archive(panel.seed, panel.keys)


@pytest.mark.parametrize("defect", [
    "short", "extra", "swap", "rank", "identity", "key", "methods", "score", "duplicate", "malformed"
])
def test_resealed_row_and_order_errors(monkeypatch, study, defect):
    panel, files = study
    files = files.copy()
    lines = files["probes-0.jsonl"].splitlines(keepends=True)
    row = json.loads(lines[0])
    if defect == "short":
        lines.pop()
    elif defect == "extra":
        lines.append(lines[0])
    elif defect == "swap":
        lines[:2] = lines[1::-1]
    elif defect == "duplicate":
        lines[0] = b'{"rank":0,' + lines[0][1:]
    elif defect == "malformed":
        lines[0] = b"{bad\n"
    else:
        if defect == "methods":
            del row["probes"]["matched72"]
        elif defect == "score":
            row["probes"]["soft16"]["score_sha256"] = "0" * 64
        else:
            row[defect] = 1 if defect == "rank" else "synthetic-only-tamper"
        lines[0] = _encode(row) + b"\n"
    files["probes-0.jsonl"] = b"".join(lines)
    _seal(files)
    _mount(monkeypatch, panel, files)
    with pytest.raises(ValueError) as err:
        sr.hydrate(panel)
    assert "synthetic-only" not in str(err.value)


def test_skip_priorities_and_deadbands():
    def check(row):
        return sr._check(row, 42, _key(row["step"]), np.array(row["original"]), row["valid"])

    for t, kind in ((3, "missing"), (0, "conflict"), (17, "void")):
        row = _row(t, kind)
        assert check(row) == (False, False)
        with pytest.raises(ValueError):
            check(dict(row, loss=[1., 1., 1.]))
    for t, kind in ((71, "plain"), (35, "tie"), (53, "disagree"), (18, "weak")):
        assert check(_row(t, kind)) == (True, False)
    row = _row(17, "positive")
    assert check(row) == (True, True)
    assert check(dict(row, fp64=[1., 1. + 2**-15, .5])) == (True, False)
    ordered = _row(1, "positive")
    ordered["replay"] = ordered["exchange"].copy()
    ordered["replay"][2:4] = ordered["replay"][3:1:-1]
    ordered.update(slots=2, changed=0)
    assert check(ordered) == (True, False)
    direct = _row(71)
    direct["features"][1] = H
    with pytest.raises(ValueError):
        check(direct)


@pytest.mark.parametrize("defect", [
    "step", "pixels", "owner", "eligible", "frozen_order", "original", "exchange",
    "replay", "slots", "changed", "later_map", "priority", "outcome", "skip",
    "illegal_as_legal", "false_conflict", "fp64", "missing_fp64", "spurious_fp64",
    "loss", "masks", "features"
])
def test_probe_tamper(defect):
    t = 0 if defect == "illegal_as_legal" else 17
    row = _row(t, "conflict" if t == 0 else "positive")
    frozen = np.array(row["original"])
    if defect in ("step", "owner", "eligible", "slots", "changed"):
        row[defect] += 1
    elif defect == "pixels":
        row["valid"] -= 1
    elif defect == "frozen_order":
        frozen[[0, 1]] = frozen[[1, 0]]
    elif defect in ("original", "exchange", "replay"):
        row[defect][0] = row[defect][1]
    elif defect in ("fp64", "loss"):
        row[defect][2] = np.nan
    elif defect in ("features", "masks"):
        row[defect][0] = "short"
    elif defect == "later_map":
        row["later_map"] = False
    elif defect == "priority":
        row["alternative_score"] = 3.
    elif defect == "missing_fp64":
        del row["fp64"]
    elif defect == "spurious_fp64":
        row = dict(_row(t), fp64=[1., .5, 2.])
    elif defect == "skip":
        row["skip"] = "no eligible neighbor"
    elif defect == "illegal_as_legal":
        row["skip"] = None
        row.update(slots=1, changed=1, later_map=False)
    elif defect == "false_conflict":
        row.update(skip="exchange: illegal", outcome="exchange: illegal")
        for field in ("slots", "changed", "later_map", "loss", "features", "masks", "fp64"):
            del row[field]
    else:
        row["outcome"] = "exchange_only"
    with pytest.raises(ValueError):
        sr._check(row, 42, _key(t), frozen, 1000)


@pytest.mark.parametrize("name", sr.ARMS)
def test_every_arm_validated_with_frozen_owner_and_double_subtraction(name):
    pixels = np.full(3, 1000, np.int64)
    steps = np.array([0, 18, 54])
    signs = np.array([1, -1, 0], np.int8)
    arms, published = _arms({"pixels": pixels}, [0, 1], steps, signs)
    panel = SimpleNamespace(arms=arms, published=published)
    rows = [_row(0, "positive"), _row(18, "negative"), _row(54)]
    sites = np.array([[r[k] for k in ("original", "exchange", "replay")] for r in rows])
    p = dict(step=steps, sites=sites, robust=signs != 0, gain=np.array([[-1., 1.], [1., -1.], [1., 1.]]))
    assert sr._verify_arms(panel, p, pixels) == 10
    clean = arms[name]
    for field, index, value in (
        ("signs", 0, -1), ("signs", 2, 1), ("margins", 2, .1),
        ("margins", 1, float(np.float32(clean["margins"][1]))),
        ("scores", (0, 1, 0), np.inf), ("scores", (1, 1, BASE[18]+1), -7.),
        ("sites", (0, 71), 0), ("pixels", 1, 999),
    ):
        arms[name] = {**clean, field: clean[field].copy()}
        arms[name][field][index] = value
        with pytest.raises(ValueError):
            sr._verify_arms(panel, p, pixels)
    arms[name] = clean
    published["jobs"][name]["done"]["metrics"]["eval/agreed"] += 1
    with pytest.raises(ValueError):
        sr._verify_arms(panel, p, pixels)


def test_join_counts_and_order_cannot_drift(monkeypatch, study):
    panel, files = study
    files = files.copy()
    report = json.loads(files["scoring.json"])
    report["metrics"]["soft72/changed"] += 1
    files["scoring.json"] = _encode(report)
    _seal(files)
    _mount(monkeypatch, panel, files)
    with pytest.raises(ValueError, match="aggregate"):
        sr.hydrate(panel)
    for keys in (panel.keys[::-1], panel.keys[:-1], panel.keys + ["extra"]):
        with pytest.raises(ValueError):
            sr.hydrate(SimpleNamespace(**{**vars(panel), "keys": keys}))
