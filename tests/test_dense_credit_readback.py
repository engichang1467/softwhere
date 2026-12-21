"""Offline tests only. Fake W&B stores bytes independently of local receipts."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import traceback

import pytest

from lookwhere import dense_credit_readback as rb


BASE = "https://forge.coreweave.com/wandb/example/softwhere"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Artifact:
    def __init__(self, kind, name, files):
        self.type, self.name = kind, name + ":v2"
        self.url = f"{BASE}/artifacts/{kind}/{name}/v2"
        self.manifest = SimpleNamespace(entries=dict.fromkeys(files))
        self.files = files
        self.downloads = 0

    def download(self, root, skip_cache):
        assert skip_cache and not Path(root).exists()
        self.downloads += 1
        for name, content in self.files.items():
            write(Path(root) / name, content)
        return root


class Media:
    def __init__(self, name, content):
        self.name, self.content = name, content
        self.downloads = 0

    def download(self, root, replace):
        assert not replace
        self.downloads += 1
        path = Path(root) / self.name
        write(path, self.content)
        return path.open()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args):
        pytest.fail("Unexpected W&B client creation")

    monkeypatch.setattr(rb, "_run", fail)


def job(tmp_path, monkeypatch, seed=42, arm="replay", *, live=False):
    root = tmp_path / f"credit-{seed}"
    cfg = dict(seed=seed, role=arm if arm in ("targets", "smoke") else "train", arm=arm,
               world_size=4, commit="a"*40, steps=10 if arm == "smoke" else 568,
               settings={"rate": 3e-5, "sizes": [72, 77]})
    if live:
        cfg["study"] = "pr55"
    metrics = {"train/ce": 1.2, "audit/steps": 568, "audit/ok": True}
    proof, planes, images = [], {}, {}
    for rank in range(4):
        label = f"{arm}_r{rank}"
        folder = root / "xprof" / f"rank-{rank}"
        plane, trace = f"plane{rank}".encode(), f"trace{rank}".encode()
        write(folder / "plugins/profile/test/one.xplane.pb", plane)
        write(folder / "local.trace.json", trace)
        planes[f"{label}/plugins/profile/capture/rank-{rank}.xplane.pb"] = plane
        proof.append(dict(rank=rank, method=label, active=5, xplane_sha256=sha(plane),
                          trace_sha256=sha(trace)))
    folder = root / "xprof/rank-0"
    stats = {"xprof/duty_cycle_pct": 53.25, "xprof/bound_by": "Memory"}
    write(folder / "xprof_summary.json", {"summary": stats})
    summary = {**metrics, **stats, "private": "private-value"}
    for kind in ("dashboard", "roofline"):
        data = b"\x89PNG\r\n\x1a\n" + kind.encode()
        path = f"media/images/xprof/{kind}_0_abcd.png"
        write(folder / f"xprof_{kind}.png", data)
        images[path] = Media(path, data)
        summary["xprof/" + kind] = {"path": path, "sha256": sha(data)}
    url = BASE + "/runs/test42"
    history, logs = {}, []
    for key, prefix in (("targets", "target_rank0"), ("train", "fit")):
        if cfg["role"] in (key, "smoke"):
            history[key] = [dict(index=i, seconds=i / 10) for i in range(cfg["steps"])]
            logs.extend({f"{prefix}/{k}": v for k, v in row.items()} for row in history[key])
    logs.extend([stats, metrics])
    write(root / "selector.pt", b"private-weights")
    write(root / "history.json", history)
    write(root / "metrics.json", dict(config=cfg, metrics=metrics))
    write(root / "profiles.json", proof)
    write(root / "config.json", cfg)
    done = dict(run_id="test42", url=url, config=cfg, metrics=metrics,
                artifacts=[f"credit-{seed}-{arm}-test42", "xprof-test42"])
    for key in ("metrics", "history", "profiles"):
        done[key + "_sha256"] = sha((root / f"{key}.json").read_bytes())
    write(root / "complete.json", done)
    evidence = {name: (root / name).read_bytes() for name in
                ("metrics.json", "config.json", "profiles.json", "history.json")}
    arts = [Artifact("pr55-evidence" if live else "pr54-evidence", f"credit-{seed}-{arm}-test42", evidence),
            Artifact("xprof-profile", "xprof-test42", planes), SimpleNamespace(type="run_table")]
    run = SimpleNamespace(id="test42", url=url, config={**cfg, "other": "private-value"},
                          summary=summary, state="finished", metadata={}, files=lambda: [],
                          scan_history=lambda: iter(logs), group=root.parent.name,
                          logged_artifacts=lambda: arts, file=images.__getitem__)

    def get_run(entity, run_id):
        assert (entity, run_id) == ("example", "test42")
        return run

    monkeypatch.setattr(rb, "_run", get_run)
    return root, run, arts, images


@pytest.mark.parametrize("arm", ["control", "exchange", "replay", "exchange1", "replay1", "targets", "smoke"])
def test_public_receipt_and_fresh_downloads(tmp_path, monkeypatch, arm):
    root, run, arts, images = job(tmp_path, monkeypatch, seed=43, arm=arm)
    run.summary["train/ce"] += 1e-8
    dest = tmp_path / "downloads"
    result = rb.verify(root, dest)
    assert result == rb.verify(root, dest)
    assert result["url"] == run.url and result["arm"] == arm and result["seed"] == 43
    assert result["history_rows"] == (20 if arm == "smoke" else 568)
    assert result["role"] == run.config["role"]
    assert result["summary_metrics"] == 3 and len(result["media"]) == 2
    assert all(f.downloads == 2 for f in images.values())
    for art in arts[:2]:
        entry = result["artifacts"][art.type]
        assert art.downloads == 2 and entry["url"] == art.url and entry["files"] == 4
        assert entry["sha256"] == {k: sha(v) for k, v in art.files.items()}
    assert not list(dest.rglob("*.pt"))
    assert all(s not in json.dumps(result) for s in ("private", "selector.pt", str(root), "settings"))


@pytest.mark.parametrize("case", [
    "unfinished", "wrong_url", "wrong_seed", "wrong_id", "missing_key", "nan", "boolean",
    "xprof", "metadata", "model", "extra", "duplicate", "missing", "wrong_name", "version",
    "ref", "weight", "bad_json", "bad_plane", "bad_png", "bad_media_hash", "traversal", "no_history", "step",
])
def test_remote_mismatch(tmp_path, monkeypatch, case):
    root, run, arts, images = job(tmp_path, monkeypatch)
    evidence, profile = arts[:2]
    media = run.summary["xprof/dashboard"]
    if case == "unfinished":
        run.state = "running"
    elif case == "wrong_url":
        run.url += "x"
    elif case == "wrong_seed":
        run.config["seed"] = 43
    elif case == "wrong_id":
        run.id = "different"
    elif case == "missing_key":
        del run.summary["train/ce"]
    elif case == "nan":
        run.summary["train/ce"] = float("nan")
    elif case == "boolean":
        run.summary["audit/ok"] = 1
    elif case == "xprof":
        run.summary["xprof/duty_cycle_pct"] = 100
    elif case == "metadata":
        run.metadata["host"] = "hostname"
    elif case == "model":
        run.files = lambda: [SimpleNamespace(name="selector.pt")]
    elif case == "extra":
        arts.append(SimpleNamespace(type="model"))
    elif case == "duplicate":
        arts.append(profile)
    elif case == "missing":
        arts.remove(profile)
    elif case == "wrong_name":
        evidence.name = "wrong:v2"
    elif case == "version":
        profile.url = profile.url.replace("/v2", "/v1")
    elif case == "ref":
        evidence.manifest.entries["history.json"] = SimpleNamespace(ref="external")
    elif case == "weight":
        evidence.manifest.entries["selector.pt"] = None
    elif case == "bad_json":
        evidence.files["history.json"] = b"[]"
    elif case == "bad_plane":
        profile.files[next(iter(profile.files))] = b"corrupt"
    elif case == "bad_png":
        images[media["path"]].content = b"wrong"
    elif case == "bad_media_hash":
        media["sha256"] = "0"*64
    elif case == "no_history":
        run.scan_history = lambda: iter([])
    elif case == "step":
        next(run.scan_history())["fit/seconds"] = 100
    elif case == "traversal":
        media["path"] = "media/images/../../other.png"
    with pytest.raises(rb.ReadbackError):
        rb.verify(root, tmp_path / "downloads")


@pytest.mark.parametrize("case", ["duplicate", "trace", "label", "active", "symlink",
                                  "config", "metrics", "profiles", "history", "artifacts", "world", "role"])
def test_local_mismatch_before_network(tmp_path, monkeypatch, case):
    root, _, _, _ = job(tmp_path, monkeypatch)
    monkeypatch.setattr(rb, "_run", lambda *args: pytest.fail("contacted W&B"))
    done = json.loads((root / "complete.json").read_bytes())
    if case == "duplicate":
        write(root / "xprof/rank-2/extra.xplane.pb", b"extra")
    elif case == "trace":
        write(root / "xprof/rank-1/local.trace.json", b"modified")
    elif case in ("label", "active"):
        proof = json.loads((root / "profiles.json").read_bytes())
        proof[3].update({"method": "exchange_r3"} if case == "label" else {"active": 4})
        write(root / "profiles.json", proof)
        done["profiles_sha256"] = rb._digest(proof)
    elif case == "symlink":
        (root / "history.json").unlink()
        (root / "history.json").symlink_to(root / "selector.pt")
    elif case == "config":
        write(root / "config.json", {"other": "config"})
    elif case == "artifacts":
        done["artifacts"].reverse()
    elif case in ("metrics", "profiles", "history"):
        done[case + "_sha256"] = "f"*64
    elif case in ("world", "role"):
        done["config"].update({"world_size": 2} if case == "world" else {"role": "targets"})
        write(root / "config.json", done["config"])
    write(root / "complete.json", done)
    with pytest.raises(rb.ReadbackError):
        rb.verify(root, tmp_path / "downloads")


def test_sdk_errors_hide_sensitive_values(tmp_path, monkeypatch):
    root, _, _, _ = job(tmp_path, monkeypatch)

    def fail(*args):
        raise RuntimeError("private-signed-url")

    monkeypatch.setattr(rb, "_run", fail)
    with pytest.raises(rb.ReadbackError, match="W&B run") as error:
        rb.verify(root, tmp_path / "downloads")
    assert "private-signed-url" not in "".join(traceback.format_exception(error.value))


def test_smoke_requires_both_histories_and_clean_teardown(tmp_path, monkeypatch):
    root, run, _, _ = job(tmp_path, monkeypatch, arm="smoke")
    status = root.with_suffix(".status")
    status.write_text("0\n")
    with pytest.raises(rb.ReadbackError):
        rb.verify(root, tmp_path / "downloads")
    receipt = root / "complete.json"
    seal = root.parent / "confirmed.sha256"
    seal.write_text(f"{sha(receipt.read_bytes())}  {receipt}\n")
    result = rb.verify(root, tmp_path / "downloads")
    assert result["role"] == result["arm"] == "smoke"
    assert all(name.startswith("smoke_r") for name in result["artifacts"]["xprof-profile"]["sha256"])
    assert result["history_rows"] == 20
    run.group = "wrong"
    with pytest.raises(rb.ReadbackError, match="group"):
        rb.verify(root, tmp_path / "downloads")
    run.group = root.parent.name
    status.write_text("15\n")
    with pytest.raises(rb.ReadbackError, match="launcher"):
        rb.verify(root, tmp_path / "downloads")
    status.write_text("0\n")
    partial = [row for row in run.scan_history() if "target_rank0/index" not in row]
    run.scan_history = lambda: iter(partial)
    with pytest.raises(rb.ReadbackError, match="history"):
        rb.verify(root, tmp_path / "downloads")


def confirm(root):
    receipt = root / "complete.json"
    root.with_suffix(".status").write_text("0\n")
    (root.parent / "confirmed.sha256").write_text(f"{sha(receipt.read_bytes())}  {receipt}\n")


@pytest.mark.parametrize("seed", [42, 43])
@pytest.mark.parametrize("arm", ["smoke", "targets", "control", "exchange", "replay", "live_exchange", "live_replay"])
def test_pr55_sealed_readback(tmp_path, monkeypatch, seed, arm):
    group = tmp_path / f"pr55-{arm}{seed}"
    root, run, _, _ = job(group, monkeypatch, seed, arm, live=True)
    confirm(root)
    result = rb.verify(root, tmp_path / "downloads")
    assert result["seed"] == seed and result["arm"] == arm
    assert result["role"] == run.config["role"]
    assert result["commit"] == "a" * 40  # Revision pinning belongs to the collector.
    assert result["complete_sha256"] == sha((root / "complete.json").read_bytes())
    assert set(result["artifacts"]) == {"pr55-evidence", "xprof-profile"}
    assert result["artifacts"]["pr55-evidence"]["files"] == 4


@pytest.mark.parametrize("case", ["neither", "no_status", "no_seal", "failed", "bad_seal",
                                   "missing_study", "wrong_arm", "wrong_parent"])
def test_pr55_requires_local_confirmation_and_group(tmp_path, monkeypatch, case):
    # A shared arm without study metadata has otherwise consistent PR54 evidence.
    group = tmp_path / ("pr55-exchange42" if case == "wrong_arm" else "pr55-control42")
    if case == "wrong_parent":
        group = tmp_path / "pr54-control42"
    root, _, _, _ = job(group, monkeypatch, arm="control", live=case != "missing_study")
    if case != "neither":
        confirm(root)
    if case == "no_status":
        root.with_suffix(".status").unlink()
    elif case == "no_seal":
        (group / "confirmed.sha256").unlink()
    elif case == "failed":
        root.with_suffix(".status").write_text("1\n")
    elif case == "bad_seal":
        (root / "complete.json").write_bytes((root / "complete.json").read_bytes() + b"\n")
    monkeypatch.setattr(rb, "_run", lambda *args: pytest.fail("Expected local rejection"))
    with pytest.raises(rb.ReadbackError):
        rb.verify(root, tmp_path / "downloads")


@pytest.mark.parametrize("case", ["wrong_group", "legacy_evidence"])
def test_pr55_remote_mismatch(tmp_path, monkeypatch, case):
    root, run, arts, _ = job(tmp_path / "pr55-live_replay42", monkeypatch, arm="live_replay", live=True)
    confirm(root)
    if case == "wrong_group":
        run.group = "pr55-live_replay43"
    else:
        arts[0] = Artifact("pr54-evidence", arts[0].name.partition(":")[0], arts[0].files)
    with pytest.raises(rb.ReadbackError):
        rb.verify(root, tmp_path / "downloads")
