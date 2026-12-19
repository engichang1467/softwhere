import pytest
import torch

from lookwhere import dense_burst as burst
from lookwhere import dense_replay


def test_disjoint_bounded_windows():
    ids = []
    for rank in range(4):
        warm, windows = burst._plan(rank, 4, 18176)
        assert len(warm) == 3 and len(windows) == 6
        assert all(len(steps) == 8 for steps in windows)
        ids.extend(i for batches in [warm, *windows] for batch in batches for i in batch)
    assert sorted(ids) == list(range(51 * 32))
    with pytest.raises(ValueError):
        burst._plan(0, 1, 18176)


def test_compare_inputs_and_state_exactly():
    state = {"weights": [torch.ones(2), {"adam": torch.zeros(1)}], "ids": ("a", "b")}
    a = burst._cpu_tree(state)
    assert burst._equal(a, burst._cpu_tree(state))
    state["weights"][1]["adam"].add_(1e-6)
    assert not burst._equal(a, burst._cpu_tree(state))


def test_block_order_and_slowest_rank():
    def result(rank):
        return [dict(arm=arm, seconds=(4 + rank if arm == "core" else 6), wait_s=1, trace_sha256="same")
                for arm in ("core", "array", "array", "core") * 3]
    rows = [result(i) for i in range(4)]
    out = burst.summarize(rows, ("core", "array"))
    assert out["all_over_five"] and out["median_gain_pct"] == pytest.approx(100 / 6)
    rows[3][0]["trace_sha256"] = "drift"
    with pytest.raises(ValueError):
        burst.summarize(rows, ("core", "array"))


@pytest.mark.parametrize("opts", [
    ["speed"], ["pilot", "--change", "index"],
    ["speed", "--change", "index", "--loader", "ray-core", "--resume"],
    ["speed", "--change", "index", "--loader", "ray-core", "--limit-fit", "3"],
])
def test_bounded_comparison_cannot_become_a_full_fit(opts):
    with pytest.raises(SystemExit):
        dense_replay.main([*opts, "--output", "unused"])


@pytest.mark.parametrize("change", ["trace-core", "trace-retained"])
def test_short_profiler_stays_bounded(change, monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext

    calls = []
    ctx = SimpleNamespace()
    monkeypatch.setattr(dense_replay, "ray_client", lambda _: nullcontext())
    monkeypatch.setattr(dense_replay, "init_distributed", lambda: ctx)
    monkeypatch.setattr(dense_replay, "cleanup_distributed", lambda: None)
    monkeypatch.setattr(burst, "execute", lambda args, ctx, **kw: calls.append((args.mode, args.change)))
    monkeypatch.setattr(dense_replay, "execute", lambda *args: pytest.fail("entered full fit"))
    dense_replay.main(["speed", "--output", "unused", "--change", change, "--loader", "ray-core"])
    assert calls == [("speed", change)]
