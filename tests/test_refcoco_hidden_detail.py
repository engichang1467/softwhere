"""No real media, checkpoint, device selection, fitting or model scoring."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tools import refcoco_hidden_detail as detail


@pytest.fixture(scope="module")
def complete():
    return detail._run(42, detail.TEMPLATES, detail._Capture())


def test_balanced_exhaustive_bounds(complete):
    manifest, rows, summary = complete
    assert summary["passed"] and summary["isolated"] is None
    assert summary["manifest_sha256"] == sha256(detail._json(manifest)).hexdigest()
    assert summary["raw_sha256"] == sha256(b"".join(detail._json(r) for r in rows)).hexdigest()
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert "ordered_ids" not in json.dumps(summary["resize"]["rates"])
    resize = summary["resize"]
    assert resize["failures"] == {}
    assert resize["twin_comparisons"] == 216
    assert resize["checks"]["miss_input"] == 78
    assert resize["checks"]["hit_input_changed"] == 138
    for count, n, bound in ((2, 24, .75), (4, 192, .625)):
        blind, aware = (resize["rates"][str(count)][k] for k in detail.POLICIES)
        assert blind["requests"] == aware["requests"] == n
        assert blind["hits"] == n//count and blind["hit_accuracy"] == 1
        assert blind["miss_accuracy"] == .5
        assert blind["accuracy"] == blind["bound"] == blind["blind_ceiling"] == bound
        assert aware["accuracy"] == aware["hit_rate"] == aware["hit_accuracy"] == 1
        assert aware["miss_accuracy"] is None and aware["misses"] == 0


def test_negative_controls_specificity(complete):
    controls = complete[2]["negative_controls"]
    assert set(controls) == {"visible", "padding", "normalization", "boundary", "site_id", "prefix"}
    for name, r in controls.items():
        assert r["detected"] and r["failures"][detail.LEAKS[name]] > 0
    assert "preview" not in controls["site_id"]["failures"]
    assert "ordered_ids" not in controls["prefix"]["failures"]
    assert "miss_input" in controls["prefix"]["failures"]


def test_every_twin_is_matched_and_blind_layout_fixed(complete):
    manifest, rows, _ = complete
    for template in manifest["templates"]:
        name, m = template["name"], template["requests"]
        blind = set()
        for p in detail.POLICIES:
            sample = [r for r in rows if r["mode"] == "resize" and r["template"] == name and r["policy"] == p]
            for q in range(m):
                assignments = []
                for r in sample:
                    if r["request"] != q:
                        continue
                    assert not r["other_bits"] & (1 << q)
                    assignments.extend([r["other_bits"], r["other_bits"] | (1 << q)])
                    assert r["hit"][0] == r["hit"][1]
                    h = r["sha256"]
                    assert all(h[k][0] == h[k][1] for k in ("preview", "prefix", "ordered_ids", "outside"))
                    assert (h["transformer_input"][0] != h["transformer_input"][1]) == r["hit"][0]
                    if p == "blind":
                        blind.update(h["ordered_ids"])
                    assert r["answer"] == ([0, 1] if r["hit"][0] else [0, 0])
                assert sorted(assignments) == list(range(2**m))
        assert len(blind) == 1


def test_all_column_phases_exclude_real_sampling_taps():
    # Populate all phases at once. Any sampled column would make this positive.
    x = torch.zeros(1, 3, 518, 518)
    for j in range(37):
        cols = detail._null_columns(j)
        assert cols and all(14*j < col < 14*(j+1)-1 for col in cols)
        x[..., cols] = 1
    assert not detail._preview(x).count_nonzero()
    x[0, 0, 1, 1] = 1
    live = detail._preview(x)
    assert live.count_nonzero() and torch.equal(live, F.interpolate(
        x, size=(154, 154), mode="bilinear", align_corners=False))


def test_transformer_boundary_is_full_ordered_patch_content():
    image = torch.arange(3*518**2, dtype=torch.float32).view(1, 3, 518, 518)
    ids = torch.tensor([list(range(0, 142, 2)) + [1368]])
    prefix = torch.arange(5*768, dtype=torch.float32).reshape(1, 5, 768)
    actual = detail._Capture()(image, prefix, ids)
    assert actual.shape == (1, 77, 768) and torch.equal(actual[:, :5], prefix)
    for n, idx in enumerate(ids[0].tolist()):
        y, x = divmod(idx, 37)
        rgb = image[0, :, y*14:y*14+14, x*14:x*14+14]
        assert torch.equal(actual[0, n+5, :588], rgb.flatten())
        assert actual[0, n+5, -1] == idx
    assert not detail._equal(torch.tensor([0.]), torch.tensor([-0.]))


def test_layout_repeatability_boundary_and_padding():
    template = detail.TEMPLATES[1]
    raw, padding, markers, core, spare = detail._fixture(template, 41)
    assert (markers, core, spare) == detail._fixture(template, 41)[2:]
    assert core != detail._fixture(template, 42)[3] and padding.any()
    assert len(set(core)) == 71 and not set(markers).intersection(core)
    images = [detail._render(raw, markers, i) for i in (0, 1)]
    assert torch.equal(*(image[:, :, padding] for image in images))
    assert torch.equal(*(detail._preview(image) for image in images))
    for site in [*core, *markers, spare]:
        y, x = detail._slices(site)
        assert not padding[y, x].any()


def test_isolation_cannot_rescue_failed_resize(monkeypatch):
    preview = detail._preview
    def leak(image):
        observed = preview(image).clone()
        observed[:, 0] = image[:, 0].mean()
        return observed
    monkeypatch.setattr(detail, "_preview", leak)
    _, raw, out = detail._run(42, detail.TEMPLATES[:1], detail._Capture())
    assert not out["passed"] and out["resize"]["failures"]["preview"]
    assert out["isolated"]["passed"]
    assert {r["mode"] for r in raw} >= {"isolated", "resize"}


@pytest.mark.parametrize("seed", [-1, True, "42", 2**63])
def test_bad_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        detail.audit(seed)


@pytest.mark.parametrize("positions", [((0, 0), (0, 0)), ((0, 1), (1, 0)), ((0, 3), (37, 0))])
def test_invalid_markers(positions):
    with pytest.raises(ValueError):
        detail._fixture(replace(detail.TEMPLATES[0], positions=positions), 42)


def test_reject_overlaps_and_incomplete_patterns(complete):
    t = detail.TEMPLATES[0]
    with pytest.raises(ValueError, match="template"):
        detail._run(12, (t, replace(t, name="other")), detail._Capture())
    rows = [r for r in complete[1] if r["template"] == t.name]
    with pytest.raises(ValueError, match="census"):
        detail._summary(rows[1:], (t,))
    with pytest.raises(ValueError, match="census"):
        detail._summary(rows[1:]+[rows[-1]], (t,))


def test_shape_dtype_and_order_guards():
    for bad in (torch.zeros(1, 3, 517, 518), torch.zeros(1, 3, 518, 518, dtype=torch.float16)):
        with pytest.raises(ValueError, match="CPU FP32"):
            detail._preview(bad)
    for ids in (torch.arange(71), torch.arange(72).flip(0), torch.zeros(72, dtype=torch.long),
                torch.arange(72)+1360, torch.arange(72).float()):
        with pytest.raises(ValueError, match="ordered selection"):
            detail._Capture()(None, None, ids[None])


def test_cli_forwards_seed_and_rejects_reuse(monkeypatch, complete, capsys):
    monkeypatch.setattr(detail, "_run", lambda seed, *args: complete if seed == 42 else None)
    with pytest.raises(FileExistsError):
        detail.main(["--output", "tests/test_fake_summary.json"])
    with pytest.raises(ValueError, match="Unsafe"):
        detail.main(["--output", "results/manifest.json"])
    seen = []
    monkeypatch.setattr(detail, "_save", lambda path, bundle: seen.append(path))
    assert detail.main(["--seed", "42", "--output", "example/summary.json"]) == 0
    assert seen == [Path("example/summary.json")]
    assert json.loads(capsys.readouterr().out) == complete[2]


def test_undetected_leak_is_a_failure(monkeypatch):
    original = detail._render

    def omit_injection(raw, markers, mask, fault=None):
        return original(raw, markers, mask, None if fault == "boundary" else fault)

    monkeypatch.setattr(detail, "_render", omit_injection)
    _, _, summary = detail._run(42, detail.TEMPLATES[:1], detail._Capture())
    assert summary["resize"]["passed"] and summary["clean_control"]["passed"]
    assert not summary["negative_controls"]["boundary"]["detected"]
    assert not summary["passed"]


def test_miss_hash_catches_extractor_only_leak():
    # A faulty embedding leaks the full-image red mean across patch boundaries.
    # The bit remains invisible to both selectors and never changes their IDs.
    capture = detail._Capture()
    def contaminate(image):
        tokens = detail._patches(image)
        tokens[..., -2] = image[:, 0].mean()
        return tokens
    capture.model.patch_embed = contaminate
    template = detail.TEMPLATES[0]
    fixture = detail._fixture(template, 42)
    blind, _ = detail._twins(template, fixture, 1, 0, "resize", capture)
    assert blind["hit"] == [False, False]
    assert {k for k, ok in blind["checks"].items() if not ok} == {"miss_input"}


def test_quiet_templates_are_distinct_and_exclude_padding(complete):
    manifest, _, report = complete
    fixtures = manifest["templates"] + [manifest["control"]]
    assert len({r["base_sha256"] for r in fixtures}) == len(fixtures)
    assert report["clean_control"]["passed"] and report["clean_control"]["failures"] == {}
    assert all(len(set(r["common_sites"] + r["markers"])) == 71 + r["requests"] for r in fixtures)
