"""Pre-normalization bitwise checks for both projected widths."""

import hashlib

import numpy as np
import pytest
import torch

from lookwhere.dense_audit import digest
from lookwhere.dense_mask_raw import bits, checked_rows, difference, layout_hash, ordered, summarize, verify_operators
from lookwhere.dense_physical import BUDGETS


@pytest.mark.parametrize("k", [64, 72])
def test_audit_bits_and_corner_order(k):
    index = np.r_[1368, 0, np.arange(k-2, 0, -1), [-1]*(72-k)].astype(np.int64)
    ids = ordered(index, k)
    assert ids.dtype == torch.long and ids.tolist() == [index[:k].tolist()]
    expected = torch.zeros(1, k, 768, dtype=torch.bfloat16)
    actual = expected.clone()
    assert difference(expected, actual, k) == dict(scalars=0, patches=0, max_abs=0.)
    actual[0, -1, 1] = -0.
    assert torch.equal(expected, actual)
    assert difference(expected, actual, k) == dict(scalars=1, patches=1, max_abs=0.)
    actual.view(torch.int16)[0, 0, -1] = 1
    assert difference(expected, actual, k)["patches"] == 2
    with pytest.raises(ValueError):
        bits(expected.float(), k)
    with pytest.raises(ValueError):
        bits(expected.transpose(1, 2), k)
    actual[0, 1, 1] = torch.inf
    with pytest.raises(ValueError):
        difference(expected, actual, k)
    for i, value in ((3, 1369), (2, 0), (4, -1), (-1, 0)):
        wrong = index.copy()
        wrong[i] = value
        with pytest.raises(ValueError):
            ordered(wrong, k)


def test_audit_coverage_preserves_repeated_layouts():
    zero = dict(scalars=0, patches=0, max_abs=0.)
    rows = [[zero for _ in BUDGETS] for _ in range(2019)]
    rows[-1][1] = rows[-1][2] = dict(scalars=2, patches=1, max_abs=0.5)
    summary = summarize(rows)
    assert summary["raw/scalars"] == 843522048
    assert summary["raw/comparisons"] == 16152
    assert summary["raw/changed_images"] == 1
    for key in ("soft_full64", "soft_skip64"):
        assert summary[f"{key}/scalar_changes"] == 2
        assert summary[f"{key}/patch_changes"] == 1
        assert summary[f"{key}/image_changes"] == 1
        assert summary[f"{key}/max_abs"] == .5
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    rows[400].pop()
    with pytest.raises(ValueError):
        summarize(rows)


def test_layout_hash_binds_recipients_and_order():
    layouts = np.arange(2*8*72).reshape(2, 8, 72)
    h = layout_hash(["a", "b"], layouts)
    assert layout_hash(["b", "a"], layouts) != h
    assert layout_hash(["a", "b"], layouts[:, ::-1]) != h


@pytest.mark.parametrize("change", ["swap", "repeat", "trim", "layout"])
def test_raw_values_bound_to_rank_input_sequence(change):
    keys = ["a", "b", "c"]
    layouts = np.arange(3 * 8 * 72).reshape(3, 8, 72)
    rows = [dict(input_sha256=layout_hash([k], x), methods=[i])
            for i, (k, x) in enumerate(zip(keys, layouts))]
    assert list(checked_rows(rows, keys, layouts)) == [[0], [1], [2]]
    if change == "swap":
        rows[1], rows[2] = rows[2], rows[1]
    elif change == "repeat":
        rows[1] = rows[0]
    elif change == "trim":
        rows.pop()
    else:
        layouts[1, 0, 1] += 1
    with pytest.raises(ValueError):
        list(checked_rows(rows, keys, layouts))


@pytest.mark.parametrize("counts", [(.5, 1, 1.), (1, 1.5, 1.), (0, 0, 1.), (0, 1, 0.), (1, 0, 0.)])
def test_raw_change_counts_are_integral_and_consistent(counts):
    n, s, e = counts
    bad = dict(patches=n, scalars=s, max_abs=e)
    with pytest.raises(ValueError, match="mismatch count"):
        summarize([[bad] * 8] * 2019)


def test_raw_input_transform_pin(tmp_path, monkeypatch):
    g = verify_operators.__globals__
    monkeypatch.setitem(g, "__file__", str(tmp_path / "audit.py"))
    monkeypatch.setitem(g, "SOURCES", ["input"])
    monkeypatch.setitem(g, "OPERATOR_DIGEST", digest({"input": hashlib.sha256(b"old").hexdigest()}))
    (tmp_path / "input.py").write_bytes(b"old")
    assert verify_operators() == g["OPERATOR_DIGEST"]
    (tmp_path / "input.py").write_bytes(b"new")
    with pytest.raises(ValueError, match="implementation"):
        verify_operators()


def test_textaware_loader_is_the_only_change_to_projection_sources(tmp_path, monkeypatch):
    from pathlib import Path

    from lookwhere import dense_mask_raw as audit

    root = Path(audit.__file__).resolve().parent
    for name in audit.SOURCES:
        (tmp_path / f"{name}.py").write_bytes((root / f"{name}.py").read_bytes())
    monkeypatch.setattr(audit, "__file__", str(tmp_path / "audit.py"))
    hashes = {name: hashlib.sha256((tmp_path / f"{name}.py").read_bytes()).hexdigest()
              for name in audit.SOURCES}
    assert verify_operators() == digest(hashes) == audit.TEXTAWARE_OPERATOR_DIGEST
    # Substitute only the measured modeling.py hash to check all eight other files.
    hashes["modeling"] = "06e3120e20c317e28090ddaa6c39b7326b5b6bd0b3cd7f19e0988335bbc1630c"
    assert digest(hashes) == audit.OPERATOR_DIGEST
    for name in ("modeling", "dense_mask_ops"):
        path = tmp_path / f"{name}.py"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="implementation"):
            verify_operators()
        path.write_bytes(original)
