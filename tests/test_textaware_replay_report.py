"""End-to-end shard and registration checks without loading a checkpoint."""
import hashlib
import json

import pytest

from tools import report_textaware_replay as report


def dump(path, value):
    path.write_text(json.dumps(value))


def panel(tmp_path, monkeypatch):
    source = tmp_path / "panel.jsonl"
    entries = [dict(sha256=str(i), questions=[{}, {}], fresh=False, reviewed=False, visual_checks=2)
               for i in range(4)]
    source.write_text("".join(json.dumps(e) + "\n" for e in entries))
    pin = hashlib.sha256(source.read_bytes()).hexdigest()
    def check(records, budgets):
        assert budgets == (72,) and len(records) == 32
        return dict(image_count=4, dense=True, status="exploratory",
                    contrasts={str(i): dict(primary=True, bonferroni_95=[-0.1, 0.2]) for i in range(8)})
    monkeypatch.setattr(report, "summarize", check)
    monkeypatch.setattr(report, "_receipt", lambda _, seed, arm: {"checkpoint_sha256": arm + str(seed)})
    for seed in [42, 43]:
        parent = tmp_path / f"seed-{seed}"
        parent.mkdir()
        dump(parent / "protocol.json", {"teacher": "known"})
        for arm in "ABCD":
            tag = f"{arm}{seed}"
            folder = tmp_path / tag
            folder.mkdir()
            reg = dict(arm=arm, seed=seed, checkpoint_sha256=tag, teacher_sha256="known",
                       pilot_updates=128, horizon=2000, development_only=True, image_count=4,
                       manifest_sha256=pin, budgets=[72], mode="score", dense=True, world_size=4)
            dump(folder / "registration.json", reg)
            decodes = 6 if arm in "AB" else 8
            for rank, entry in enumerate(entries):
                path = folder / f"rank-{rank}.jsonl"
                dump(path, dict(entry, seed=seed, arm=arm, index=rank, results=[{}]*decodes))
                dump(folder / f"rank-{rank}.json", dict(images=1, decodes=decodes, wall_s=1., sha256=report.digest(path)))
            dump(folder / "complete.json", dict(reg, decodes=decodes*4, max_shard_s=1., elapsed_s=1.2))
    return source, pin


@pytest.mark.parametrize("corrupt", ["none", "manifest", "shard", "time", "identity", "model"])
def test_private_shards(tmp_path, monkeypatch, corrupt):
    path, pin = panel(tmp_path, monkeypatch)
    target = tmp_path / "C43"
    if corrupt == "manifest":
        pin = "wrong"
    elif corrupt == "shard":
        dump(target / "rank-2.jsonl", {})
    elif corrupt == "time":
        run = target / "complete.json"
        dump(run, dict(report.read(run), elapsed_s=.1))
    elif corrupt in ("identity", "model"):
        reg = target / "registration.json"
        dump(reg, dict(report.read(reg), **({"seed": 42} if corrupt == "identity" else {"checkpoint_sha256": "A43"})))
    def execute():
        return report.aggregate(tmp_path, path, pin, tmp_path, budgets=(72,), dense=True)
    if corrupt != "none":
        with pytest.raises(ValueError):
            execute()
    else:
        values, used = execute()
        assert used == {"0", "1", "2", "3"} and values["decodes"] == 224
        assert values["adjusted_positive"] == 0 and len(values["timings"]) == 8
