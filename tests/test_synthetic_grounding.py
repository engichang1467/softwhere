"""Study boundary tests use constructed boxes and no live detector."""

from pathlib import Path

import numpy as np
import pytest

from tools import synthetic_evaluate as ev
from tools.synthetic_blind import check_job, collect, proposals, validate
from tools.synthetic_panel import (
    MASTER,
    SIZE,
    hash_value,
    manifest,
    queue,
    render,
    write,
)


def candidate(box, k=0, score=1.0):
    return {"box": box, "candidate": k, "score": score}


def test_stable_clipped_ranking():
    boxes = [[-3, 0, 6, 4], [1, 0, 7, 4], [520, 0, 523, 4], [2, 0, 8, 4], [20, 0, 22, 4]]
    result = proposals([0.9, 0.9, 0.85, 0.8, 0.8], boxes)
    validate(result)
    assert result == [candidate([0, 0, 6, 4], 0, 0.9), candidate([2, 0, 8, 4], 3, 0.8)]
    assert proposals([], []) == [None, None]
    assert proposals([1.0, 0.5], [[6, 6, 5, 5], boxes[0]]) == [None, None]
    assert proposals([1.0], [[float("nan"), 0, 2, 2]]) == [None, None]
    assert proposals([1.0, 0.5], [boxes[0], boxes[1]])[1] is None
    with pytest.raises(ValueError):
        proposals([np.nan], [[0, 0, 1, 1]])


def test_exact_mask_boundaries():
    mask = np.zeros((SIZE, SIZE), np.uint8)
    mask[:10, :10] = 1
    mask[10:, 10:] = 2
    assert [
        ev.label(p, mask) for p in ([0, 0], [9.99, 9.99], [10, 10], [9, 10], [518, 8], [-0.1, 1], None)
    ] == [1, 1, 2, 0, -1, -1, -1]
    for t in ([0, 1], [1, 0]):
        pts = [[3, 3], [30, 30]]
        assert ev.classify(pts, mask, t)["pair"] == ("both" if t[0] == 0 else "reversed")
        assert ev.classify(pts[:1] * 2, mask, t)["pair"] == "collapsed"
        assert ev.classify([None, pts[1]], mask, t)["pair"] == "residual"


def test_blind_and_stripped_order():
    a = candidate([4, 4, 6, 6])
    b = candidate([0, 0, 2, 2], 1, 0.9)
    rows = {"full": [[a, None], [b, None]], "blind": [[a, b], [a, b]], "noun": [[b, None]] * 2}
    points = ev.points_for(rows)
    assert points["sorted"] == points["full"][::-1]
    assert points["blind"] == points["full"]
    assert points["duplicate"] == [[5, 5]] * 2
    rows["blind"][1] = [b, None]
    with pytest.raises(ValueError, match="repeatability"):
        ev.points_for(rows)


@pytest.mark.parametrize(
    "full,control,success", [(23, 0, False), (24, 23, True), (25, 20, True), (32, 24, False)]
)
def test_gate(full, control, success):
    assert ev.gate({a: full if a == "full" else control for a in ev.ARMS}) == success


def test_probability():
    a = [True, False] * 16
    assert ev.compare(a, a)["p"] == 1
    assert ev.compare([True] * 32, [False] * 32)["p"] == 2**-32
    items = [{"p": 0.5}, {"p": 0.04}, {"p": 0.05}]
    ev.holm(items)
    assert [x["adjusted"] for x in items] == [0.5, 0.12, 0.12]
    assert ev.binomtest(24, 32, alternative="greater").pvalue == pytest.approx(15033173 / 2**32)


def test_frozen_panel_and_pixel_labels():
    assert len(MASTER) == 40
    scenes = manifest()
    assert hash_value(scenes) == "569a8ba323d69b0ab534ac3db5bc98e03b0f31b3969647d2ecd93e469431d937"
    for s in scenes:
        _, mask = render(s)
        pts = [s["centers"][j] for j in s["targets"]]
        assert ev.classify(pts, mask, s["targets"])["pair"] == "both"
        assert ev.classify(pts[::-1], mask, s["targets"])["pair"] == "reversed"
    for name in ("dino", "owl"):
        tasks = queue(scenes, name)
        for t in tasks:
            check_job(t)
        with pytest.raises(ValueError):
            check_job({**tasks[0], "scene": 0})


def test_postlock_identity_and_duplicate_guard(tmp_path: Path):
    scenes = manifest()
    freeze = {"manifest": hash_value(scenes)}
    blanks = {}
    for name in ("dino", "owl"):
        jobs = queue(scenes, name)
        freeze[name] = hash_value(jobs)
        blanks[name] = {r["id"]: [None, None] for r in jobs}
    seal = {"pins": ev.PIN, "freeze": hash_value(freeze), "records": hash_value(blanks)}
    report, _ = ev.evaluate(scenes, blanks, seal)
    assert not report["pass"]
    changed = blanks["owl"]
    changed[next(iter(changed))] = [candidate([1, 2, 3, 4]), None]
    with pytest.raises(ValueError, match="changed"):
        ev.evaluate(scenes, blanks, seal)
    changed.pop(next(iter(changed)))
    with pytest.raises(ValueError, match="membership"):
        ev.evaluate(scenes, blanks, seal)
    bad = queue(scenes, "dino")
    bad[-1] = bad[0]
    freeze["dino"] = hash_value(bad)
    (tmp_path / "dino").mkdir()
    write(tmp_path / "dino" / "queue.json", bad)
    write(tmp_path / "frozen.json", freeze)
    write(tmp_path / "checked.json", {"pins": ev.PIN, "freeze": hash_value(freeze)})
    with pytest.raises(ValueError, match="duplicate"):
        collect(tmp_path)
    with pytest.raises(ValueError):
        write(tmp_path / "frozen.json", {})
