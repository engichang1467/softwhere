from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from lookwhere.dense_mask_ops import columns, gather_rows
from lookwhere.dense_mask_pack import (
    ARMS, ORDERS, LookupProjection, aggregate, arm_order, check_sites, digest, equal_bits, generate, pack,
    row_table, summarize, write_json,
)


def test_patch_addresses_cover_image_exactly():
    rows = row_table("cpu")
    assert rows.shape == (1369, 14)
    assert torch.equal(rows.sort(0).values, rows)
    assert torch.equal(rows.flatten().sort().values, torch.arange(518 * 37))
    for n, block in enumerate(rows.tolist()):
        r, c = divmod(n, 37)
        assert block == [(14*r+i)*37+c for i in range(14)]


@pytest.mark.parametrize("width", [64, 72])
def test_lookup_corners_and_input_order(width):
    model = SimpleNamespace(
        patch_embed=SimpleNamespace(proj=nn.Conv2d(3, 4, 14, 14), norm=nn.Identity(), flatten=True),
        pos_embed=torch.zeros(1, 1369, 4),
    )
    live = LookupProjection(model, compile=False)
    assert not live.state_dict()
    x, sites, _ = next(generate(43, 0, width, "cpu"))
    assert sites[0, :4].tolist() == [1368, 36, 1332, 0]
    x[..., -1, -1] = -0.
    expected = columns(gather_rows(x, sites, torch.arange(14)).transpose(0, 1))
    assert equal_bits(live.packed(x, sites), expected)
    assert equal_bits(pack(x, sites.flip(-1), live.rows), expected.flip(0))
    assert not equal_bits(expected, expected.abs())
    assert not equal_bits(torch.zeros(1), -torch.zeros(1))
    for a, b in ((x.bfloat16(), sites), (x, sites.int()), (x, sites[:, 1:])):
        with pytest.raises(ValueError):
            live.packed(a, b)


def test_every_width_uses_both_comparators_and_strict_wins():
    times = np.tile(np.array([100, 100, 95]), (96, 1))
    assert summarize(times)["pass"] == 1
    times[:18, 1] = 95
    assert summarize(times)["wins_vs_eager"] == 13
    times[:24, 1] = 95
    assert summarize(times)["pass"] == 0
    times[:, 1] = 99
    assert summarize(times)["pass"] == 0
    with pytest.raises(ValueError):
        summarize(times[1:])


def test_screen_rejects_incorrect_execution_order_and_overlap(tmp_path):
    cfg = {"seed": 42}
    t = 10
    for rank in range(4):
        write_json(tmp_path / f"chip-{rank}.json", dict(rank=rank, vfio_groups=[rank], pci=[str(rank)]))
        samples = {}
        for k in ((64, 72) if rank % 2 == 0 else (72, 64)):
            times = [[120, 130, 110]] * 96
            turns = [ORDERS.index(arm_order(i, cfg["seed"], rank, k)) for i in range(-6, 96)]
            intervals = []
            for turn in turns:
                for arm in ORDERS[turn]:
                    end = t + times[0][ARMS.index(arm)]
                    intervals.append([t, end])
                    t = end + 10
            samples[str(k)] = dict(us=summarize(times), times=times, intervals=intervals, order=turns[6:])
        proof = dict(rank=rank, identity=digest(cfg), graphs=2,
                     checks={k: [[True]*3]*102 for k in samples}, samples=samples)
        path = tmp_path / f"pack-{rank}.json"
        write_json(path, proof)
    assert aggregate(tmp_path, cfg)["metrics"]["screen/pass"] == 1
    original = samples["72"]["order"][1]
    samples["72"]["order"][1] = samples["72"]["order"][0]
    write_json(path, proof)
    with pytest.raises(ValueError, match="sequence"):
        aggregate(tmp_path, cfg)
    samples["72"]["order"][1] = original
    samples["72"]["intervals"][0][0] = 0
    write_json(path, proof)
    with pytest.raises(ValueError, match="overlap"):
        aggregate(tmp_path, cfg)


@pytest.mark.parametrize("value", [-1, 1369, 12])
def test_projection_screen_rejects_bad_sites(value):
    x = torch.arange(64)
    x[0] = value
    with pytest.raises(ValueError, match="sites"):
        check_sites(x, 64)


def test_arm_orders_balance_within_and_between_inputs():
    for seed in (42, 43):
        for rank in range(4):
            for k in (64, 72):
                turns = [arm_order(i, seed, rank, k) for i in range(96)]
                for i in range(0, 96, 6):
                    assert set(turns[i:i+6]) == set(ORDERS)
                hist = Counter((a[2], b[0]) for a, b in zip(turns, turns[1:]))
                assert len(hist) == 9 and set(hist.values()) == {10, 11}


def test_packing_trigger_authenticates_raw_parity_and_device_artifacts():
    from lookwhere.dense_mask_pack_gate import check_evidence

    raw = [dict(seed=s, metrics={"raw/changed_images": 0, "raw/scalars": 843_522_048},
                rank_totals=[[["policy", 1, 1, 843_522_048, 0, 0, 0, 0]]]) for s in (42, 43)]
    study = dict(raw_supplement=raw, measurements=[])
    from lookwhere.dense_mask_xprof import targets

    rows, runs = [], []
    for i in range(16):
        seed, role = 42 + i // 8, f"P{i%8}"
        run = f"https://example.org/project/runs/id{i}"
        url = f"https://example.org/project/artifacts/xprof-profile/xprof-id{i}/v0"
        runs.append(dict(seed=str(seed), role=role, wandb_url=run))
        study["measurements"].append(dict(seed=seed, role=role, run=run, artifact=dict(bytes=8, files=4, url=url)))
        for rank, label in enumerate(targets(seed, role)):
            variant, method = label.split("__")
            active = int(variant in ("project", "both"))
            rows.append(dict(**runs[-1], method=method, variant=variant, rank=str(rank),
                             xplane_bytes=2, xplane_sha256=str(len(rows)), xprof_artifact=url,
                             host_select_n=active, host_pad_n=0, marker_index_select_n=5*active,
                             marker_index_select_us=10*active, host_pack_active_us=100*active,
                             host_projection_ops=3+active))
    host = [row.copy() for row in rows]

    def check():
        return check_evidence(study, rows, host, runs)

    assert check() == {"64": (100, 1), "72": (100, 1)}
    for row, key, bad, message in [
            (raw[1]["metrics"], "raw/changed_images", 1, "Raw projection"),
            (rows[-1], "xplane_sha256", "0", "Duplicate"),
            (rows[-1], "xplane_bytes", 1, "totals"),
            (rows[-1], "marker_index_select_n", 4, "Ambiguous"),
            (rows[-1], "rank", "1", "Unpaired"),
            (host[1], "xplane_sha256", "different", "Unpaired"),
            (host[1], "role", "P3", "assignment"),
            (rows[0], "wandb_url", runs[1]["wandb_url"], "assignment"),
            (runs[0], "wandb_url", runs[1]["wandb_url"], "misassigned")]:
        old = row[key]
        row[key] = bad
        with pytest.raises(ValueError, match=message):
            check()
        row[key] = old
    # A permutation keeps all per-artifact bytes and file counts unchanged.
    rows[0]["xprof_artifact"], rows[-1]["xprof_artifact"] = rows[-1]["xprof_artifact"], rows[0]["xprof_artifact"]
    with pytest.raises(ValueError, match="assignment"):
        check()
