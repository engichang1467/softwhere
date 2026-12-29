"""Model-free contract tests for the registered same-prefix diagnostics."""
from contextlib import ExitStack
import hashlib
import json
from types import SimpleNamespace as NS

import pytest

from tools import run_refcoco_decoder_probes as probes


def observations():
    return [{c: {d: dict(tokens=[1, 2]) for d in ("scalar", "fixed")}
             for c in ("matched", "swapped")} for _ in range(128)]


def test_nonoverlap(tmp_path):
    probes.require_disjoint(tmp_path/"a", tmp_path/"b")
    for a, b in ((tmp_path, tmp_path), (tmp_path/"a", tmp_path), (tmp_path, tmp_path/"a")):
        with pytest.raises(ValueError):
            probes.require_disjoint(a, b)


@pytest.mark.parametrize("flags,valid", [
    (["--probe", "trace"], True),
    (["--probe", "trace", "--annotations-only"], False),
    (["--probe", "profile", "--decoder", "scalar", "--fit", "42-D", "--annotations-only"], True), (["--probe", "trace", "--fit", "42-D"], True),
    (["--probe", "trace", "--decoder", "scalar"], False),
    (["--probe", "profile"], False),
    (["--probe", "profile", "--decoder", "fixed", "--fit", "43-C"], True),
    (["--probe", "profile", "--decoder", "scalar", "--fit", "43-B"], False),
])
def test_command(flags, valid):
    args = ["--replay", "replay", "--output", "out", "--scores", "scores",
            "--pilot", "fit", "--lookwhere-checkpoint", "teacher", "--data-dir", "example",
            "--registration-sha256", "8"*64, *flags]
    if valid:
        arg = probes.parse(args)
        assert not arg.resume and not arg.smoke
    else:
        with pytest.raises(SystemExit):
            probes.parse(args)


def test_exploratory_selection():
    rows = observations()
    assert list(probes.witnesses(rows, "matched")) == [(0, "registered")]
    for i in [9, 3, 17]:
        rows[i]["matched"]["fixed"]["tokens"] = [4, 3]
    assert list(probes.witnesses(rows, "matched")) == [(0, "registered"), (3, "exploratory")]
    assert list(probes.witnesses(rows, "swapped")) == [(0, "registered")]
    rows[0]["matched"]["fixed"]["tokens"] = [2, 2]
    assert list(probes.witnesses(rows, "matched")) == [(0, "registered")]
    with pytest.raises(ValueError):
        list(probes.witnesses(rows[:-1], "swapped"))


def test_trace_fails_closed():
    rows = observations()
    rows[17]["matched"]["fixed"]["tokens"][1] = 3
    flags = dict(endpoint_flip=1, step=2, cached_mask_steps=2, fixed_rows_verified=128)
    def trace(*args, index, fixed_batch):
        assert len(fixed_batch) == 128
        assert fixed_batch[17] == rows[17][args[3]]["fixed"]["tokens"]
        return dict(diverged=1, **flags) if index else dict(diverged=0, step=0)

    assert len(probes.trace_rows(None, None, None, rows, trace)) == 3
    for name, val in (("step", 1), ("endpoint_flip", 0), ("cached_mask_steps", 1),
                      ("fixed_rows_verified", 127), ("margin", float("nan"))):
        before = dict(flags)
        flags[name] = val
        with pytest.raises(ValueError):
            probes.trace_rows(None, None, None, rows, trace)
        flags.clear()
        flags.update(before)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fp(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value))
    path.chmod(0o600)


def test_probe_pin(tmp_path):
    root = tmp_path/"replay"
    root.mkdir(mode=0o700)
    driver = NS(digest=digest, fingerprint=fp)
    job = dict(smoke=False)
    args = NS(replay=root, output=tmp_path/"profile", registration_sha256=fp(job))
    ctx = NS(is_main=True)
    work = [[[(rank, 0)]] for rank in range(4)]
    write(root/"registration.json", job)
    seal = dict(registration=fp(job), paired_judgments=81088, smoke=False, cells={})
    for tag in probes.primary.TAGS:
        hashes = []
        for rank in range(4):
            p, _ = probes.primary.paths(driver, root, job, tag, rank, 0, work[rank][0])
            p.parent.mkdir(mode=0o700, parents=True)
            write(p, {"key": rank})
            hashes.append(digest(p))
        seal["cells"][tag] = dict(recipients=10136, sha256=fp(hashes))
    write(root/"complete.json", seal)
    with ExitStack() as stack:
        assert probes.validate_replay(args, driver, job, work, ctx, stack) == fp(seal)
    write(p, {"key": 87})
    with ExitStack() as stack, pytest.raises(ValueError, match="changed primary"):
        probes.validate_replay(args, driver, job, work, ctx, stack)


def test_summary_detects_corruption(tmp_path):
    reg = dict(fits=["42-C"])
    records = [dict(group="registered", condition=c, observation=dict(diverged=0, step=0))
               for c in ("matched", "swapped")]
    for rank in range(4):
        p = tmp_path/f"42-C-{rank}.json"
        write(p, dict(records=records, prefill=None, sha256=fp([reg, "42-C", rank, records, None])))
    driver = NS(fingerprint=fp)
    assert len(probes.trace_summary(driver, tmp_path, reg)["fits"]["42-C"]) == 8
    write(p, dict(records=records, prefill=None, sha256=fp([reg, "42-C", 0, records, None])))
    with pytest.raises(ValueError, match="Changed frontier"):
        probes.trace_summary(driver, tmp_path, reg)
