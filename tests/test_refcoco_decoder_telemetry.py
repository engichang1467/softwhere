import json
from datetime import datetime, timezone

import pytest

from tools import report_refcoco_decoder_telemetry as meter
from tools.verify_refcoco_decoder import Invalid


def poll(t, value):
    return json.dumps({"time_utc": datetime.fromtimestamp(t, timezone.utc).isoformat(),
                       "hbm_mxu_duty_pct": {str(i):[value+i, 0, 80] for i in range(4)}})


def test_numerical_order_and_window():
    a, b, c = poll(2, 30), poll(22, 10), poll(13, 28)
    rows = meter._samples([b,c,poll(1,40),a], 2, 22)
    assert [r[0] for r in rows] == [0,11,20]
    assert meter._series(rows, 0, 20)["longest_gap_s"] == 11
    subset = meter._series(rows, 2, 20)
    assert subset["polls"] == 2
    assert subset["ranks"][3]["max_hbm_pct"] == 31
    assert subset["ranks"][3]["median_mxu_pct"] == 0
    for fixture in ([a,a,c], [a,poll(12,99),b], [a], [a,poll(20,-1)]):
        with pytest.raises(Invalid):
            meter._samples(fixture, 2, 22)


def test_phases_require_clean_run(tmp_path):
    import os

    log = ""
    base = 1_777_000_000
    for i, count in enumerate([20,21,20,20]):
        folder = tmp_path/"42-C"/f"rank-{i}"
        folder.mkdir(parents=True)
        for n in range(count):
            size = 64 if n < count-1 else 35
            file = folder/f"batch-{n:06d}.json"
            file.touch()
            stamp = base + (n+1)*7
            os.utime(file, (stamp,stamp))
            log += f"42-C rank={i} batch={n+1}/{count} pairs={size} fresh=1 seconds=4.983\n"
    def reduce(text):
        return meter._phases(text, ["42-C"], [20,21,20,20], tmp_path, base, base+160, 4)
    row = reduce(log)["42-C"]
    assert row["paired_judgments"] == 20272
    assert row["batches"] == 81
    assert row["median_full_warm_window_s"] == pytest.approx(4.983)
    with pytest.raises(Invalid):
        reduce(log.replace("fresh=1", "fresh=0", 1))
    with pytest.raises(Invalid):
        reduce(log+log)
    with pytest.raises(Invalid):
        reduce(log.replace("pairs=35","pairs=34",1))
