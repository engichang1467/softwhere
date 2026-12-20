"""Offline checks of the PR54 profile release using synthetic four-rank jobs."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

from lookwhere import dense_credit_profile as profile
from lookwhere import dense_credit_profiles_audit as audit
from lookwhere import dense_credit_readback as readback


def write(file, obj):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(obj))


def read(file):
    return json.loads(file.read_bytes())


def make_job(seed, arm, serial):
    name = f"{arm}{seed}"
    root = Path(f"personal/pr54-{name}/credit-{seed}")
    check = Path("checks") / name
    role = arm if arm in ("smoke", "targets") else "train"
    identity = dict(seed=seed, role=role, arm=arm)
    cfg = dict(**identity, commit=audit.MEASURED, world_size=4, steps=10 if arm == "smoke" else 568)
    proofs = []
    for i in range(4):
        folder = root / "xprof" / f"rank-{i}"
        plane, trace = folder / "private.xplane.pb", folder / "private.trace.json"
        write(plane, ["private_plane", serial, i])
        write(trace, ["private_trace", serial, i])
        proofs.append(dict(rank=i, active=5, method=f"{arm}_r{i}",
                           trace_sha256=audit._sha(trace), xplane_sha256=audit._sha(plane)))
    write(root / "profiles.json", proofs)
    metrics = {"step": serial}
    write(root / "config.json", cfg)
    write(root / "metrics.json", metrics)
    write(root / "history.json", {"private_image": name})
    write(root / "monitor.jsonl", dict(unix=1700000000 + serial, duty_pct=[1, 2, 3, 4],
                                       tensorcore_pct=[5]*4, hbm_pct=[serial]*4))
    run = "private_run_" + name
    base = "https://wandb.ai/private_user/softwhere"
    names = [f"credit-{seed}-{arm}-{run}", f"xprof-{run}"]
    done = dict(run_id=run, url=f"{base}/runs/{run}", config=cfg, artifacts=names, metrics=metrics)
    for key in ("history", "metrics", "profiles"):
        done[key + "_sha256"] = audit._sha(root / f"{key}.json")
    complete = root / "complete.json"
    write(complete, done)
    root.with_suffix(".status").write_text("0")
    (root.parent / "confirmed.sha256").write_text(f"{audit._sha(complete)}  {complete}\n")
    _, _, files = readback._local(root)
    artifacts = {}
    for kind, collection in zip(("pr54-evidence", "xprof-profile"), names, strict=True):
        artifacts[kind] = dict(name=collection + ":v3", url=f"{base}/artifacts/{kind}/{collection}/v3",
                               sha256={k: audit._sha(v) for k, v in files[kind].items()})
    rb = dict(**identity, commit=cfg["commit"], url=done["url"], run_id=run, artifacts=artifacts,
              complete_sha256=audit._sha(complete), profiles_sha256=done["profiles_sha256"])
    write(check / "readback.json", rb)
    capture, _, _ = profile._job(dict(**identity, root=root), set())
    write(check / "capture.json", capture)
    return root, check


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(readback, "_run", lambda *_: pytest.fail("No W&B calls"))

    def render(path, *_):
        from PIL import Image
        color = tuple(hashlib.sha256(path.name.encode()).digest()[:3])
        Image.new("RGB", (2, 2), color).save(path)

    def rank(folder, proof, label, i):
        return dict(**proof, duty_cycle_pct=15.25 + i, peak_hbm_gib=2.5, roofline_efficiency_pct=8.5), []

    monkeypatch.setattr(profile, "_rank", rank)
    monkeypatch.setattr(profile, "_plot_profile", render)
    monkeypatch.setattr(profile, "_plot_monitor", render)
    return [make_job(seed, arm, i) for i, (seed, arm) in enumerate(audit.CELLS)]


def test_cli_rebuild_and_public_inventory(cohort, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["audit", "checks", "audited"])
    with monkeypatch.context() as scoped:
        scoped.setattr(audit.os, "umask", lambda mode: None)
        audit.main()
    out = Path("audited")
    assert {p.name for p in out.iterdir()} == {"plots", "audit.json"}
    index = read(out / "audit.json")
    assert index["plots"] == len(list((out / "plots").iterdir())) == 28
    assert len(index["runs"]) == 14
    assert not any(s in json.dumps(index) for s in ("private", "unix", "wandb.ai", "personal/", "duty_pct"))
    for row, (root, check) in zip(index["runs"], cohort, strict=True):
        assert row["monitor_sha256"] == audit._sha(root / "monitor.jsonl")
        assert row["capture_sha256"] == audit._sha(check / "capture.json")
        assert len(row["ranks"]) == 4 and len(row["figures"]) == 2
        assert row["figures"] == {k: audit._sha(out / "plots" / k) for k in read(check / "capture.json")["figures"]}
    with pytest.raises(ValueError, match="fresh"):
        audit.audit("checks", out)


@pytest.mark.parametrize("case", ["rank", "monitor", "swapped", "artifact", "plane", "duplicate", "receipt"])
def test_reject_drift_and_leave_no_partial_export(cohort, case):
    root, check = cohort[-1]
    capture = read(check / "capture.json")
    rb = read(check / "readback.json")
    if case == "rank":
        capture["ranks"][3]["duty_cycle_pct"] += 1e-12
    elif case == "monitor":
        capture["monitor"]["slots"][0]["max_hbm_pct"] += 1
    elif case == "swapped":
        capture = read(cohort[0][1] / "capture.json")
    elif case == "artifact":
        rb["artifacts"]["xprof-profile"] = read(cohort[0][1] / "readback.json")["artifacts"]["xprof-profile"]
    elif case == "plane":
        next(root.rglob("*.xplane.pb")).write_bytes(b"changed")
    elif case == "duplicate":
        (root / "monitor.jsonl").write_bytes((cohort[0][0] / "monitor.jsonl").read_bytes())
    else:
        rb["complete_sha256"] = "a"*64
    write(check / "capture.json", capture)
    write(check / "readback.json", rb)
    with pytest.raises(ValueError):
        audit.audit("checks", "public")
    assert not Path("public").exists()


@pytest.mark.parametrize("case", ["plot", "input", "extra", "truncated"])
def test_changed_during_render(cohort, monkeypatch, case):
    original = audit.profile_figures

    def changed(rows, plots):
        reports = original(rows, plots)
        if case == "plot":
            a, b = reports[0]["figures"]
            (plots / b).write_bytes((plots / a).read_bytes())
        elif case == "truncated":
            path = plots / reports[0]["figures"][0]
            path.write_bytes(path.read_bytes()[:8])
        elif case == "input":
            (rows[0]["root"] / "monitor.jsonl").write_text("changed")
        else:
            (plots / "extra").touch()
        return reports

    monkeypatch.setattr(audit, "profile_figures", changed)
    with pytest.raises(OSError if case == "truncated" else ValueError):
        audit.audit("checks", "public")
    assert not Path("public").exists()
