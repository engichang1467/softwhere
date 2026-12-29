import copy
import json
import hashlib

import pytest

from tools import run_refcoco_decoder as replay


def example(i, j, side):
    end = dict(tokens=[4, 1], invalid=False, box=[0, 0, 1, 1], iou=.5, correct=True,
               eos=[2, 1], at_limit=False)
    return dict(photo=i, pair=j, side=side, **{
        cond: {name: copy.deepcopy(end) for name in replay.ENDPOINTS}
        for cond in replay.CONDITIONS})


@pytest.mark.parametrize("broken", ["extra", "side", "rank", "box", "missing", "sequence", "eos", "metric"])
def test_reject_bad_rows(broken):
    rows = [example(3, 0, i) for i in range(2)]
    tasks = [(3, 0)]
    replay.validate(rows, tasks)
    recipient = rows[1]
    pred = recipient["matched"]["scalar"]
    if broken == "extra":
        rows.append(example(3, 0, 1))
    elif broken == "side":
        recipient["side"] = 0
    elif broken == "rank":
        recipient["photo"] = 7
    elif broken == "missing":
        del recipient["swapped"]["fixed"]
    elif broken == "box":
        pred["box"][3] = 0
    elif broken == "sequence":
        pred["tokens"] *= 13
    elif broken == "eos":
        pred["eos"] = None
    else:
        pred["correct"] = False
    with pytest.raises(ValueError):
        replay.validate(rows, tasks)


def test_invalid_boxes_are_errors_and_stops_at_limit_count_as_both():
    rows = [example(3, 0, i) for i in range(2)]
    pred = rows[0]["swapped"]["fixed"]
    pred.update(tokens=[8]*23+[1], eos=[24, 1], at_limit=True, box=None, invalid=True,
                iou=0., correct=False)
    replay.validate(rows, [(3, 0)])
    pred["iou"] = .2
    with pytest.raises(ValueError):
        replay.validate(rows, [(3, 0)])


class Driver:
    @staticmethod
    def fingerprint(x):
        return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _write(path, x):
        path.write_text(json.dumps(x))
        path.chmod(0o600)

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()


def test_unequal_shards_seals_resume_and_tamper(tmp_path):
    work = [[[(r, 0)]] for r in range(4)]
    work[1].append([(5, 0), (5, 1)])
    job = dict(smoke=False, pairs=6)
    for tag in replay.TAGS:
        for rank, batches in enumerate(work):
            for i, tasks in enumerate(batches):
                path, key = replay.paths(Driver, tmp_path, job, tag, rank, i, tasks)
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                rows = [example(photo, pair, side) for photo, pair in tasks for side in range(2)]
                Driver._write(path, dict(binding=key, rows=rows, sha256=Driver.fingerprint([key, rows])))
    expected = replay.seal(Driver, tmp_path, job, work)
    assert expected["paired_judgments"] == 96
    assert replay.seal(Driver, tmp_path, job, work) == expected
    with pytest.raises(ValueError):
        replay.seal(Driver, tmp_path, dict(job, changed=True), work)
    rows[1]["matched"]["fixed"]["tokens"][0] = 17
    Driver._write(path, dict(binding=key, rows=rows, sha256=Driver.fingerprint([key, rows])))
    with pytest.raises(ValueError, match="completion seal"):
        replay.seal(Driver, tmp_path, job, work)
    path.unlink()
    with pytest.raises(ValueError, match="batch count"):
        replay.seal(Driver, tmp_path, job, work)


def test_compare_preserves_companions_and_both_directions(monkeypatch):
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    def mock_batch(model, processor, entries, window, conditions, **kwargs):
        assert len(entries) == 4 and kwargs["batch_size"] == 64 and kwargs["prompt_width"] == 128
        return {name: [(f"s{i}", f"f{i}") for i in range(2*len(window.offsets))]
                for name in conditions}

    monkeypatch.setattr(replay.panel, "_compare_batch", mock_batch)
    driver = SimpleNamespace(pathways=SimpleNamespace(NATIVE={"matched": 1, "swapped": 2}))
    for smoke in (False, True):
        rows = replay.compare(None, None, [None]*4, [(0, 0), (0, 1)], 0, driver, smoke)
        assert len(rows) == (2 if smoke else 4)
        assert [r["matched"]["scalar"] for r in rows] == [f"s{i}" for i in range(len(rows))]
        assert rows[1]["swapped"]["fixed"] == "f1"
