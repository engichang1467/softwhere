"""Public synthetic tests for the frozen pilot. No private photo or detector needed."""

import json
from itertools import combinations

import pytest
from scipy.stats import binom, hypergeom

from tools import refine_joint_power as power
from tools import vg_blind_locate as blind
from tools import vg_exposure_audit as exposure
from tools import vg_machine_pilot as review
from tools import vg_retired_draw as draw


def test_grid():
    rows = power.grid()
    assert len(rows) == len(set(rows)) == 3393
    cal = [r for r in rows if r[0] == 44]
    valid = [r for r in rows if r[0] == 45]
    assert len(cal) == 3285 and len(valid) == 108
    assert {r[1] for r in cal} == set(range(8000, 12001, 500))
    assert sum(sum(v <= 0 for v in r[-1]) + int(min(r[-1]) <= 0) for r in cal) == 8577
    assert all(r[4] == "independent" and r[-1] == (1, 1, 1, 1) for r in valid)


@pytest.mark.parametrize(
    "n,k,m",
    [(20_000, 0, 8577), (20_000, 55, 8577), (200_000, 198653, 432), (200_000, 200_000, 432)],
)
def test_simultaneous_limits(n, k, m):
    low, high = power.limits(k, n, m)
    if k:
        assert binom.sf(k - 1, n, low) == pytest.approx(0.05 / m)
    else:
        assert low == 0
    if k < n:
        assert binom.cdf(k, n, high) == pytest.approx(0.05 / m)
    else:
        assert high == 1


def test_inputs_reject_drift():
    with pytest.raises(ValueError):
        power.check([])
    with pytest.raises(ValueError):
        power.limits(-1, 20, 2)
    with pytest.raises(ValueError):
        power.limits(2, 20, 0)
    row = power.run_cell((0, (44, 8000, "ties", 1.0, "shared", (0, 0, 0, 0))))
    assert all(not any(v) for v in row["approvals"].values())
    with pytest.raises(ValueError):
        power.check([row])


def test_draw_is_independent_of_iteration():
    pairs = [(str(i), str(i + 1)) for i in range(0, 80, 2)]
    a = draw.draw(b"k", pairs, 20)
    b = draw.draw(b"k", [(r, l) for l, r in reversed(pairs)], 20)
    assert a == b and len(set(a)) == 20
    with pytest.raises(ValueError):
        draw.draw(b"k", pairs + [("0", "42")], 20)
    with pytest.raises(ValueError):
        draw.draw(b"k", pairs, 42)
    assert draw.order(b"k", "blocks", "7") != draw.order(b"k", "direction", "7")


def test_targets_aliases_and_edge_contact():
    def region(x, phrase):
        return {"x": x, "width": 4, "y": 2, "height": 2, "phrase": phrase}

    raw = [
        region(0, "a"),
        region(4, "b"),
        region(8, "c"),
        region(8, "d"),
        region(12, "F"),
        region(22, " f "),
        region(40, "G"),
    ]
    valid = draw.targets(raw, 30, 20)
    assert [t[2] for t in valid] == ["a", "b"]
    pair = draw.choose(b"unused", "image", valid)
    assert {x[0] for x in pair} == {0, 1}
    assert draw.no_overlap(pair[0][1], pair[1][1])
    assert not draw.no_overlap([0, 0, 5, 5], [4, 4, 7, 7])


def test_draw_immutable(tmp_path):
    path = tmp_path / "test.json"
    draw.write(path, [1])
    draw.write(path, [1])
    with pytest.raises(ValueError):
        draw.write(path, [2])
    assert json.loads(path.read_bytes()) == [1]


@pytest.mark.parametrize("x", [0, 1, 2, 200, 288, 300, 399, 400])
def test_exact_design(x):
    bound = review.lower(x)
    assert 0 <= bound <= 17114
    k = bound + x
    assert hypergeom.sf(x - 1, 17514, k, 400) > 0.05
    if k:
        assert hypergeom.sf(x - 1, 17514, k - 1, 400) <= 0.05


def test_enumerated_small_population():
    for k in range(11):
        population = [1] * k + [0] * (10 - k)
        bad = sum(review.lower(sum(x), 4, 10) > k - sum(x) for x in combinations(population, 4))
        assert bad / 210 <= 0.05
    assert review.lower(0) == 0
    assert review.lower(400) < 17114
    with pytest.raises(ValueError):
        review.lower(401)
    with pytest.raises(ValueError):
        review.bounds(370, 31)


def test_residual_grid():
    c = review.thresholds()
    assert len(c["lower"]) == 401 and len(c["table"]) == 36
    for t in c["table"]:
        y = t["minimum"]
        assert c["lower"][y - 1] < t["required"] <= c["lower"][y]


def test_machine_rules():
    box = [1, 1, 3, 3]
    foil = [4, 4, 5, 5]
    assert review.overlap(box, box) == 1 and review.overlap(box, foil) == 0
    assert review.overlap(box, [1, 1, 3, 2]) == 0.5
    assert review.clipped([-1, 3, 7, 9], 5, 5) == [0, 3, 5, 5]
    assert blind.checked_prompt("dino", "RED BOX ") == "red box."
    assert blind.checked_prompt("owl", "RED BOX") == "RED BOX"
    with pytest.raises(ValueError):
        blind.locate("owl", None, None, {"box": box}, None)


def test_entire_denominator_and_abstention():
    rows = []
    answers = {n: {} for n in blind.REVISIONS}
    for i in range(800):
        a, b = (
            {"ticket": str(2 * i), "box": [0, 0, 2, 2]},
            {"ticket": str(2 * i + 1), "box": [2, 2, 4, 4]},
        )
        rows.append({"targets": [a, b], "unique_source": True, "width": 4, "height": 4})
        for r in (a, b):
            for predictions in answers.values():
                predictions[r["ticket"]] = {
                    "ticket": r["ticket"],
                    "state": "located",
                    "box": r["box"],
                }
    answers["owl"]["0"] = {"ticket": "0", "state": "overlength"}
    answers["dino"]["4"]["box"] = [2, 2, 4, 4]
    counts = review.adjudicate(rows, [("ready", "")] * 800, answers, {4})
    assert counts["supply"]["confirmed"] == 397
    assert counts["supply"]["unresolved"] == 1
    assert counts["supply"]["failed"] == 2
    assert counts["models"]["dino"]["wrong_target"] == 1
    assert counts["models"]["owl"]["abstain"] == 1
    assert counts["agreement"]["both_hit"] == 1598


def test_blind_lock_is_mandatory(tmp_path):
    with pytest.raises(FileNotFoundError):
        review.verify(tmp_path, tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()


def test_similarity_and_transitivity():
    def item(i, bits):
        return {
            "jpeg": str(i),
            "decoded": str(i),
            "p": bits,
            "d": bits,
            "colors": bytes(48),
            "gray": bytes(256),
        }

    a, b, c = item(1, 0), item(2, 63), item(3, 4095)
    assert exposure.similar(a, c) is None
    graph, _ = exposure.closure([a, b, c])
    assert graph.subset(0) == {0, 1, 2}
    assert exposure.similar(a, {**b, "decoded": a["decoded"]}) == "decoded"
    assert exposure.similar(a, {**b, "jpeg": a["jpeg"]}) == "jpeg"


def test_authorized_origin_only():
    from tools.vg_stage_selected import source

    for bad in (
        "https://wrong.invalid/2.jpg",
        "/people/rak248/../2.jpg",
        "/people/rak248/VG_100K/4.jpg",
    ):
        with pytest.raises(ValueError):
            source({"key": "2", "path": bad})
    assert source({"key": "2", "path": "/people/rak248/VG_100K/2.jpg"}).startswith(
        "https://cs.stanford.edu/"
    )


def test_detector_receipt_isolation():
    task = {"ticket": "x", "state": "ready", "image": "f.jpg", "text": "r", "sha": "hash"}
    for result in [{"ticket": "x", "state": "located", "box": [0, 1, 2, 3]},
                   {"ticket": "x", "state": "overlength"},
                   {"ticket": "x", "state": "unavailable"}]:
        value = blind.wrap("owl", task, "pin", result)
        saved = json.loads(json.dumps(value))
        assert blind.unwrap("owl", task, "pin", saved) == result
        for name, job, pin, record in (
            ("dino", task, "pin", saved),
            ("owl", dict(task, text="new"), "pin", saved),
            ("owl", task, "other", saved),
            ("owl", task, "pin", dict(saved, unknown=True)),
            ("owl", task, "pin", dict(saved, result={"ticket": "x"})),
            ("owl", task, "pin", result),
        ):
            with pytest.raises(ValueError):
                blind.unwrap(name, job, pin, record)


def test_manifest_pins_exclusions_processors_and_queues(tmp_path):
    for part in ("private", "models", "blind/dino", "blind/owl"):
        (tmp_path / part).mkdir(parents=True)
    for name in ("sealed", "availability", "identity", "components", "retire", "describe"):
        draw.write(tmp_path / "private" / (name + ".json"), {})
    for name in blind.REVISIONS:
        draw.write(tmp_path / "blind" / name / "tasks.json", [])
    draw.write(tmp_path / "models" / "pins.json", {})
    path = tmp_path / "blind" / "scope.json"
    draw.write(path, review.scope(tmp_path))
    expected = blind.digest(path)
    review.check_scope(tmp_path, expected)
    for rel in ["private/identity.json", "private/components.json", "private/availability.json",
                "models/pins.json", "blind/dino/tasks.json"]:
        f = tmp_path / rel
        saved = f.read_bytes()
        f.write_bytes(b"changed")
        with pytest.raises(ValueError):
            review.check_scope(tmp_path, expected)
        f.write_bytes(saved)
    with pytest.raises(ValueError):
        review.readback(tmp_path)
    with pytest.raises(ValueError):
        review.lock(tmp_path, None)


def test_legacy_readback_requires_identical_sealed_archive(tmp_path):
    import hashlib

    jobs = [{"ticket": str(i), "state": "unavailable", "image": "f", "text": "r", "sha": None}
            for i in range(1600)]
    results = {z["ticket"]: {"ticket": z["ticket"], "state": z["state"]} for z in jobs}
    locks = {}
    for name in blind.REVISIONS:
        p = tmp_path / "blind" / name
        (p / "answers").mkdir(parents=True)
        draw.write(p / "tasks.json", jobs)
        h = blind.digest(p / "tasks.json")
        (p / "tasks.sha").write_text(h)
        for ticket, result in results.items():
            (p / "answers" / (ticket + ".json")).write_text(json.dumps(result))
        locks[name] = dict(task_digest=h, weights=blind.TENSORS[name], model=blind.REVISIONS[name],
                           outcomes=hashlib.sha256(draw.canonical(results)).hexdigest())
    with pytest.raises(ValueError, match="sealed legacy"):
        review.readback(tmp_path)
    path = tmp_path / "blind" / "lock.json"
    draw.write(path, locks)
    original = path.read_bytes()
    answers, seals = review.readback(tmp_path)
    assert answers == dict(owl=results, dino=results) and seals == locks
    assert path.read_bytes() == original
    with pytest.raises(ValueError):
        review.verify(tmp_path, tmp_path / "result")
    path.write_text("{}")
    with pytest.raises(ValueError, match="legacy lock drift"):
        review.readback(tmp_path)


def test_complete_v2_lock_rejects_swaps_and_input_changes(tmp_path):
    for part in ("private", "models", "blind/dino/answers", "blind/owl/answers"):
        (tmp_path / part).mkdir(parents=True)
    for name in ("sealed", "availability", "identity", "components", "retire", "describe"):
        draw.write(tmp_path / "private" / (name + ".json"), {})
    draw.write(tmp_path / "models" / "pins.json", {})
    tasks = [{"ticket": str(i), "state": "unavailable", "image": "f", "text": "r", "sha": None}
             for i in range(1600)]
    for name in blind.REVISIONS:
        path = tmp_path / "blind" / name / "tasks.json"
        draw.write(path, tasks)
        path.with_suffix(".sha").write_text(blind.digest(path))
    scope_file = tmp_path / "blind" / "scope.json"
    draw.write(scope_file, review.scope(tmp_path))
    pin = blind.digest(scope_file)
    for name in blind.REVISIONS:
        for task in tasks:
            result = dict(ticket=task["ticket"], state="unavailable")
            dest = tmp_path / "blind" / name / "answers" / (task["ticket"] + ".json")
            dest.write_text(json.dumps(blind.wrap(name, task, pin, result)))
    dest = tmp_path / "blind" / "owl" / "answers" / "1.json"
    orig = dest.read_bytes()
    dest.write_bytes((tmp_path / "blind" / "dino" / "answers" / "1.json").read_bytes())
    with pytest.raises(ValueError, match="receipt identity drift"):
        review.lock(tmp_path, pin)
    dest.write_bytes(orig)
    review.lock(tmp_path, pin)
    lock = tmp_path / "blind" / "lock.json"
    assert json.loads(lock.read_bytes()) == review.readback(tmp_path, pin)[1]
    (tmp_path / "private" / "identity.json").write_text('{"duplicates": [1]}')
    with pytest.raises(ValueError, match="changed decision inputs"):
        review.readback(tmp_path, pin)
