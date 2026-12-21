import argparse
from copy import deepcopy
import subprocess
from pathlib import Path

import pytest

from lookwhere.dense_credit_protocol import RETENTION, STUDIES, protocol, select_study
from lookwhere.dense_retention_audit import CONFIG, check_rows, verify_scope


def make_rows(arm, n=3):
    count = n if arm in ("protect", "combined", "shuffled") else 0
    soft = .7 if arm in ("combined", "shuffled", "metric") else 0.
    cost = .04 if count else 0.
    return [dict(index=0, protected=n, active=count, soft_loss=soft, task_ce=1., pair_loss=cost,
                 anchor_cost=cost, task_total=1 + soft + .1*cost, grad_norm=.4, step_matches=7,
                 pixels=200, seconds=.4, unix=123., wait=.03)]


@pytest.mark.parametrize("arm", RETENTION.arms)
@pytest.mark.parametrize("n", [0, 3, 2304])
def test_cohort_and_objective_verified(arm, n):
    rows = make_rows(arm, n)
    check_rows(arm, rows, [n])
    for key in ("soft_loss", "protected", "task_total", "pair_loss", "anchor_cost", "active"):
        wrong = deepcopy(rows)
        wrong[0][key] += 1
        with pytest.raises(ValueError):
            check_rows(arm, wrong, [n])


def test_scope_accepts_smoke_and_rejects_substituted_recipe():
    cfg = dict(CONFIG, world_size=4, steps=10, batch=32, role="smoke", arm="smoke", cadence=0,
               backend="tpu", loader="ray-cached", patch_budget=72, maps=4, distance=2,
               grid=37, resolution=518, inference_batch=1, study="pr57")
    rows = [dict(make_rows("combined")[0], index=i) for i in range(10)]
    teachers = [dict(index=i, seconds=1., wait=0., unix=123., local_active=4, local_flips=1)
                for i in range(10)]
    history = dict(targets=teachers, train=rows)
    metrics = {"train/active": 30, "train/updates": 10, "train/exposures": 320,
               "eval/images": 8, "primary/attempts": 64, "full/attempts": 320}
    verify_scope(cfg, metrics, history)
    for key, value in CONFIG.items():
        with pytest.raises(ValueError):
            verify_scope(dict(cfg, **{key: value * 2}), metrics, history)
    with pytest.raises(ValueError):
        verify_scope(cfg, dict(metrics, **{"train/active": 0}), history)
    with pytest.raises(ValueError):
        verify_scope(cfg, metrics, dict(history, train=rows[::-1]))


def test_registered_flags_require_one_study_only():
    parser = argparse.ArgumentParser()
    select_study(parser)
    args = parser.parse_args(["--retention-study"])
    assert protocol(args.live_study, args.weight_study, args.retention_study) == RETENTION
    assert len(STUDIES) == len({s.series for s in STUDIES})
    assert RETENTION.arms == ("control", "metric", "protect", "combined", "shuffled")
    for flag in ("--live-study", "--weight-study"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--retention-study", flag])
    with pytest.raises(ValueError):
        protocol(weight=True, retention=True)


@pytest.mark.parametrize("series", [56, 57])
def test_launcher_rejects_missing_study_flag_before_reserving_slice(tmp_path, series):
    # Source only the argument parser in a shell with no actual launch tools.
    script = Path("tpu/run_credit.sh").read_text()
    fragment = script[script.index("[[ ( $#"):script.index("\nstart_study\n")]
    test = f'set -euo pipefail\nWANDB_GROUP=pr{series}-control42\nTARGETS=targets\n'+fragment
    assert subprocess.run(["bash", "-c", test, "run", "42", "control"], cwd=tmp_path).returncode == 2
    flag = "--weight-study" if series == 56 else "--retention-study"
    subprocess.run(["bash", "-c", test, "run", "42", "control", flag], cwd=tmp_path, check=True)
