"""No remote data or services are needed for the width and branch tests."""

from collections import Counter
from hashlib import blake2b
import os
import sys

import numpy as np
import pytest
import torch

from lookwhere import wandb_xprof
from lookwhere.dense_budget import BUDGETS, METHODS, WIDTHS, encode_panel, expected_shapes, grid, layout, require_layout
from lookwhere.dense_budget_batch import windows
from lookwhere.dense_budget_latency import schedule, targets
from lookwhere.dense_budget_probes import PROBES, _high_precision, classify, confirmed, decision, reverse
from lookwhere.dense_mask_latency import verify_intervals
from lookwhere.dense_physical import ANCHORS
from lookwhere.dense_physical_stats import component_hits
from lookwhere.patch_selection import select_per_map_nms_batched


@pytest.mark.parametrize("k", WIDTHS)
@pytest.mark.parametrize("family,maps", [("matched", 1), ("soft", 4)])
def test_fresh_quotas_are_production_order_even_with_ties(k, family, maps):
    x = torch.randint(-2, 3, (maps, 1369), generator=torch.Generator().manual_seed(14)).float()
    chosen = layout(x.numpy(), f"{family}{k}")
    np.testing.assert_array_equal(chosen, select_per_map_nms_batched(x[None], k, 37, min_dist=2)[0])
    require_layout(chosen, k)
    assert expected_shapes()[f"{family}{k}"]["sequence"] == [1, 5+k, 768]


def test_shortcut_is_an_explicit_different_history():
    scores = np.zeros((4, 1369), np.float32)
    skip = layout(scores, "skip64")
    np.testing.assert_array_equal(skip, layout(scores, "soft72")[ANCHORS])
    assert not np.array_equal(skip, layout(scores, "soft64"))
    for s in [scores[:1], scores.astype(float), scores + np.float32(np.nan)]:
        with pytest.raises(ValueError):
            layout(s, "soft64")


def test_grid_and_physical_receipts_no_padding_hits():
    picked = []
    for k in BUDGETS.values():
        sites = grid(k)
        require_layout(sites, k)
        counts = np.unique(sites//37, return_counts=True)[1]
        assert np.ptp(counts) <= 1
        picked.append(sites)
    panel = encode_panel([picked])
    labels = np.full((1, 1369), -1, dtype=int)
    labels[0, -1] = 0
    assert component_hits(labels, panel, budgets=BUDGETS)[1].sum() == 0
    panel[0, 0, -1] = 0
    with pytest.raises(ValueError):
        component_hits(labels, panel, budgets=BUDGETS)


def _at(step, k=16):
    return next(i for i in range(10000)
                if int.from_bytes(blake2b(f"42:0:{i}".encode(), digest_size=16).digest(), "big") % k == step)


@pytest.mark.parametrize("name,k", PROBES.items())
def test_selected_action_and_last_pick_identity(name, k):
    scores = torch.zeros((1 if name == "matched72" else 4, 1369))
    p, row = decision(scores, name, 42, _at(k-1, k))
    assert p.step == k-1
    assert p.owner == len(scores)-1
    assert p.skip is None and p.exchange == p.replay and not row["slots"]
    assert list(p.original) == select_per_map_nms_batched(scores[None], k, 37, min_dist=2)[0].tolist()


def _scores():
    s = torch.zeros(4, 1369)
    s[0, :4] = torch.tensor([9, 10, 8, 7])
    return s


def test_original_blocked_site_reenters_and_no_resampling_on_illegal_swap():
    s = _scores()
    p, r = decision(s, "soft16", 42, _at(0))
    assert p.original[:2] == (1, 3) and p.exchange[:2] == (0, 3)
    assert p.replay[:2] == (0, 2) and r["changed"] and not r["skip"]
    s[0, 0] = 6
    p, r = decision(s, "soft16", 42, _at(0))
    assert p.exchange[0] == 2 and r["skip"] == "exchange: illegal"
    assert classify(r) == p.skip


def test_probe_orientation_and_robustness():
    r = dict(skip=None, valid=4, loss=[1., .9, 1.1], changed=2, fp64=[1., .91, 1.09])
    assert classify(r) == "exchange_only" and confirmed(r)
    assert not confirmed(dict(r, changed=0))
    assert not confirmed(dict(r, fp64=[1., 1.09, .91]))
    assert classify(dict(r, loss=[1., 1.1, .9])) == "replay_only"
    assert classify(dict(r, loss=[1., .9999999, 1.1])) == "tie"
    assert classify(dict(r, valid=0)) == "void"
    assert not confirmed(dict(r, loss=[1., .99999, 1.1]))
    with pytest.raises(ValueError):
        reverse([.1, .5, np.nan])


def test_resized_reference_excludes_void_and_sparse_order():
    head = torch.nn.Linear(3, 2).double()
    head.weight.data.zero_()
    head.bias.data.copy_(torch.tensor([0., 1.]))
    target = torch.full((1, 518, 518), 255, dtype=torch.long)
    target[0, 2, 7] = 1
    f = torch.rand(1, 16, 3)
    ids = grid(16).tolist()
    assert _high_precision(f, ids, head, target) == pytest.approx(np.log1p(np.exp(-1)))
    assert _high_precision(f.flip(1), ids[::-1], head, target) == pytest.approx(np.log1p(np.exp(-1)))


@pytest.mark.parametrize("seed", (42, 43))
def test_latency_bursts_and_rotations(seed):
    keys = [str(i) for i in range(2019)]
    scenes = {k: f"s{i}" for i, k in enumerate(keys)}
    plans = [schedule(keys, scenes, seed, role) for role in ("A", "B")]
    a, b = [p["blocks"] for p in plans]
    assert [dict(block, rank=(block["rank"]+1)%4) for block in a] == b[1:]+b[:1]
    jobs = list(windows(plans[0]))
    assert len(set(k for keys, _ in jobs for k in keys)) == 1024
    assert all(set(row) == set(METHODS) for row in zip(*(order for _, order in jobs), strict=True))
    assert Counter(m for j in range(4) for m in targets(seed, f"P{j}")) == Counter(METHODS)
    block = a[0]
    table = np.arange(1, 1025).reshape(32, 16, 2)
    z = dict(rank=0, ids=np.array(block["keys"]), orders=np.array(block["orders"]),
             intervals=table, observed="OK")
    assert verify_intervals(z, block, "OK", 0, METHODS, METHODS)[2] == 1024
    for wrong in (dict(rank=2), dict(observed="no"), dict(orders=z["orders"][:, ::-1].copy()),
                  dict(intervals=table[::-1])):
        with pytest.raises(ValueError):
            verify_intervals({**z, **wrong}, block, "OK", 0, METHODS, METHODS)


def test_budget_dotenv_and_command_allowlist(tmp_path, monkeypatch):
    private = tmp_path / ".env"
    private.write_text("WANDB_RUN_ID=old\nWANDB_RESUME=must\nWANDB_PROJECT=example\n")
    monkeypatch.setattr(os, "environ", {"SOFTWHERE_LAUNCHER": "tpu/run_budget_replay.sh"})
    monkeypatch.setattr(type(private), "is_file", lambda p: p == private)
    wandb_xprof.load_dotenv_files([private])
    assert "WANDB_RESUME" not in os.environ and "WANDB_RUN_ID" not in os.environ
    assert os.getenv("WANDB_PROJECT") == "example"
    monkeypatch.undo()
    monkeypatch.setenv("SOFTWHERE_LAUNCHER", "tpu/run_budget_replay.sh")
    monkeypatch.delenv("SOFTWHERE_MAKE_TARGET", raising=False)
    monkeypatch.setattr(sys, "argv", ["dense_budget_run.py", "--seed", "43", "--role", "A",
                                    "--passes", "/private/path", "value", "--output", "/work"])
    meta = wandb_xprof._launch_metadata()
    assert meta["script_command"] == "python -m lookwhere.dense_budget_run --seed 43 --role A"
    assert meta["launch_command"] == "./tpu/run_budget_replay.sh 43 A"


def test_burst_proof_requires_concurrency_and_counts_b1_drift(tmp_path):
    import hashlib
    from lookwhere.dense_audit import digest, write_json
    from lookwhere.dense_budget_batch import collect_bursts

    keys = [str(i) for i in range(1052)]
    plan = schedule(keys, dict(zip(keys, keys)), 42, "A")
    panel = np.zeros((len(keys), 16, 72), dtype=np.int64)
    truth = dict(sites=panel, masks=np.full((len(keys), 16), "a"*64))
    evidence = [[] for _ in range(4)]
    for w, (ids, order) in enumerate(windows(plan)):
        for j, m in enumerate(order):
            stamp = hashlib.sha256(np.zeros(BUDGETS[m], dtype="<i8").tobytes()).hexdigest()
            for rank, shard in enumerate(evidence):
                start = 20 * (1 + 16*w+j) + rank
                shard.append(dict(window=w, method=m, rank=rank, ids=digest(ids[rank::4]),
                                  interval=[start, start+10], checks=[[[stamp, "a"*64] for _ in range(8)] for _ in range(2)]))
    evidence[0][0]["checks"][0][0] = ["c"*64, "b"*64]
    for rank, rows in enumerate(evidence):
        write_json(tmp_path / f"bursts-{rank}.json", rows)
    m = collect_bursts(tmp_path, plan, keys, truth)["metrics"]
    assert m["soft16/b1_b8_changed_masks"] == m["soft16/b1_b8_changed_sites"] == 1
    assert m["grid72/b1_b8_changed_sites"] == 0
    evidence[3][0]["interval"] = [35, 38]
    write_json(tmp_path / "bursts-3.json", evidence[3])
    with pytest.raises(ValueError, match="non-concurrent"):
        collect_bursts(tmp_path, plan, keys, truth)


def test_k219_fallback_can_reenter_and_must_be_excluded():
    # Replacing (1,2) by (1,1) frees (1,3), suppressing two native successors.
    # Its new 218-site cover exhausts D2, so the last pick is a pooled fallback.
    centers = [(1, x) for x in range(6, 37, 3)]
    for y in [*range(4, 35, 3), 36]:
        centers.extend((y, x) for x in np.linspace(1, 35, 18 if y == 4 else 17, dtype=int))
    order = [(1, 2), (1, 1), (1, 3), (0, 4), (2, 4), *centers]
    scores = torch.zeros(4, 1369)
    for i, (y, x) in enumerate(order):
        scores[:, y*37+x] = len(order)-i
    p, row = decision(scores, "soft219", 42, _at(0, 219))
    assert p.replay[-1] == p.original[0]
    assert row["skip"] == "replay: fallback" and not confirmed(row)


def test_reject_tampered_branch_and_void_evidence():
    from lookwhere.dense_budget_probes import verify_pair

    p, row = decision(_scores(), "soft16", 42, _at(0))
    row["valid"] = 1
    verify_pair(row, "soft16", 1)
    for change in (dict(changed=100), dict(slots=0), dict(replay=p.original), dict(valid=2),
                   dict(skip="exchange: illegal", loss=[1., .9, 1.1])):
        with pytest.raises(ValueError):
            verify_pair({**row, **change}, "soft16", 1)
    with pytest.raises(ValueError):
        verify_pair(dict(row, valid=0, loss=[1., .9, 1.1]), "soft16", 0)


def test_reject_changed_host_or_reused_run(tmp_path):
    from lookwhere.dense_audit import write_json
    from lookwhere.dense_budget_proof import bind_passes

    device = dict(chips=[dict(rank=i, pci=[str(i)], vfio_groups=[i]) for i in range(4)])
    roots = [tmp_path / k / "trial" for k in ("a", "b", "c")]
    for i, root in enumerate(roots):
        root.mkdir(parents=True)
        write_json(root / "scoring.json", dict(device=device, span=[1+3*i, 2+3*i], host="boot"))
        write_json(root / "complete.json", dict(wandb_id=str(i)))
        for path in ("packages.txt", "lock.sha256"):
            (root.parent / path).write_text("ok")
    bind_passes(roots[:2], roots[2], device, "boot", 7, "2")
    for host, start, run in (("other", 7, "2"), ("boot", 4, "2"), ("boot", 7, "1")):
        with pytest.raises(ValueError):
            bind_passes(roots[:2], roots[2], device, host, start, run)


def test_historical_projection_digest_unchanged():
    from lookwhere.dense_mask_raw import verify_operators
    verify_operators()
