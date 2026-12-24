import json
import pytest

from tools.refcoco_top_samples import counters, nearest


PANE = "\n".join(f"│ TPU {i}    ▎  44.1%   ▍   35%    ▊    88%  TC0  ops" for i in range(4))


def test_extract_counters_only():
    data = counters(PANE + "\n 1234 user TPU 1 5% secret")
    assert data == {i: [44.1, 35., 88.] for i in range(4)}


@pytest.mark.parametrize("broken", [PANE.replace("TPU 2", "TPU 5"), PANE.replace("88%", "108%"),
                                    PANE.replace("TPU 1", "TPU 0"), "no display"])
def test_incomplete_or_bad_sample(broken):
    with pytest.raises(ValueError):
        counters(broken)


def test_scope_and_time_are_bounded(tmp_path):
    assert nearest(tmp_path, 0) is None
    file = tmp_path / "pilot/seed-42/seed-42-C/metrics.jsonl"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"train/step": 32, "other": "private"}))
    stamp = file.stat().st_mtime
    assert nearest(tmp_path, stamp + 4) == ["pilot", "seed-42-C", 32]
    assert nearest(tmp_path, stamp + 6) is None
    file.write_text('{"train/step":')
    assert nearest(tmp_path, file.stat().st_mtime) is None
