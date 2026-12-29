"""All score inputs are invented here. No models, data, trials or accelerator access."""
import csv
import json

import numpy as np
import pytest

pytest.importorskip("transformers")
pytest.importorskip("matplotlib")
from tools import report_refcoco_pathways as tool

driver = tool.driver


def _entry(report, term, arm="D", seed=42, metric="accuracy"):
    result, = [r for r in report["rows"] if (r["seed"], r["arm"], r["term"], r["metric"])
               == (seed, arm, term, metric)]
    return result


def _analyze(scores, groups, **kwargs):
    return tool.analyze(scores, groups, pairs=len(groups)+4, update=128, split="development", **kwargs)


def _empty(n):
    return np.zeros((n, 15, 4))


def test_linked_bootstrap_including_unequal_and_zero_groups():
    x = np.array([[0, 0], [2, -1], [0, 0], [16, 3], [5, 0], [4, 0]], float)
    groups = [0, 1, 0, 1, 1, 2]
    picked = np.random.Generator(np.random.PCG64(42)).integers(0, 3, size=(431, 3))
    blocks = [x[np.array(groups) == j] for j in range(3)]
    expected = [np.concatenate([blocks[j] for j in d]).mean(0) for d in picked]
    np.testing.assert_allclose(tool._bootstrap(x, groups, 431), expected)


def test_joint_band_is_max_of_shared_standardized_contrasts_and_is_seed_specific():
    groups = [0, 0, 1, 1, 2, 2, 3, 3]
    scores = {tag: _empty(8) for tag in tool.TAGS}
    x = np.array([0., 1., 1., 0.])
    y = np.array([1., 0., 0., 0.5])
    scores["42-D"][:, 0, 0] = x.repeat(2)
    scores["43-B"][:, 0, 3] = y.repeat(2)
    result = _analyze(scores, groups, limit=None)
    assert result["method"]["draws"] == 20000 and not result["partial"]
    assert result["method"]["unit"] == "whole_donor_group"
    assert len(result["rows"]) == 6*(15+len(tool.comparisons()))*4
    idx = np.random.default_rng(42).integers(4, size=(20000, 4))
    a, b = x[idx].mean(1), y[idx].mean(1)
    max_z = np.maximum(abs(a-x.mean())/a.std(ddof=1), abs(b-y.mean())/b.std(ddof=1))
    critical = np.quantile(max_z, .95, method="higher")
    assert result["method"]["critical"] == pytest.approx(critical)
    delta = _entry(result, "matched", "D-B")
    assert delta["unit"] == "pp" and delta["estimate"] == 50
    assert delta["sim_low"] == pytest.approx(50-100*critical*a.std(ddof=1))
    assert delta["sim_high"] == pytest.approx(50+100*critical*a.std(ddof=1))
    assert [delta["low"], delta["high"]] == pytest.approx(100*np.quantile(a, [.025, .975]))
    assert _entry(result, "matched", "D-B", 43, "margin")["estimate"] == -y.mean()
    assert _entry(result, "matched", "B", 43, "margin")["unit"] == "nats"
    assert _entry(result, "matched", "D", 43)["low"] is None


def test_effects_sign_units_and_partial_support():
    groups = [0, 0, 1, 1, 2, 2]
    scores = {tag: _empty(6) for tag in ("42-B", "42-D")}
    scores["42-D"][:, :4, 0] = [.75, .5, .125, .25]
    scores["42-B"][:, :4, 0] = [.25, .5, .375, .25]
    scores["42-D"][0, 0, 1] = 0.6
    scores["42-D"][:, 0, 2] = [0, 0, .8, .8, .9, .9]
    result = _analyze(scores, groups, limit=6)
    assert result["partial"] and result["restricted"] and result["missing"] == ["43-B", "43-D"]
    assert _entry(result, "attention_only-feedforward_only")["estimate"] == 37.5
    assert _entry(result, "attention_only-feedforward_only", "D-B")["estimate"] == 25
    assert _entry(result, "own_residual_interaction")["estimate"] == 37.5
    assert _entry(result, "own_residual_interaction", "D-B")["estimate"] == 75
    check = _entry(result, "matched", metric="iou")
    assert check["unit"] == "IoU" and check["estimate"] == pytest.approx(.1)
    assert check["support"] == "one_nonzero_group" and check["sim_low"] is check["low"] is None
    assert _entry(result, "matched", metric="valid")["low"] is not None
    assert all(row["sim_high"] is None for row in result["rows"])


def test_no_variance_does_not_create_a_positive_gate():
    scores = {k: _empty(4) for k in tool.TAGS}
    result = _analyze(scores, [0, 0, 1, 1], limit=None)
    assert result["method"]["critical"] is None
    assert all(r["support"] == "constant" and r["sim_low"] is r["low"] is None for r in result["rows"])
    single = _analyze({"42-B": _empty(2)}, [0, 0], limit=None)
    assert all(row["support"] == "single_group" for row in single["rows"])


def _run(folder, tags=("42-B", "42-D", "43-B", "43-D"), restricted=False):
    rows = [dict(image_id=100+i, sha256=f"{i:064x}", size=(10+i, 100), split="development",
                 expressions=[{}]*6, pairs=[[0, 1], [2, 3], [4, 5]] if i == 0 else [[0, 1]]) for i in range(9)]
    chosen = 8 if restricted else None
    panel = driver.panel(rows, "development", chosen)
    layout = tool.layout_from_panel(panel)
    reg = dict(study="pathways", world_size=4, mode="score", budget=72, tags=list(tags), limit=chosen,
               pairs=sum(layout["pairs"]), images=len(layout["indices"]), split="development",
               panel="private-panel", audit="private-audit", code="private-code", teacher="private-teacher",
               decoder="batched", batch_size=2, update=128, prompt_width=128,
               checkpoints={t: "private-fixture-"+t for t in tags})
    folder.mkdir()
    driver._write(folder/"registration.json", reg)
    for tag in tags:
        for rank in range(4):
            for j, (path, binding, tasks) in enumerate(driver._parts(folder, reg, tag, rank, panel)):
                values = np.zeros((len(tasks), 15, 8))
                values[:, :, 1] = 1
                for z, (i, _) in enumerate(tasks):
                    if tag.endswith("D") and i in (0, 3, 4, 8):
                        values[z, [0, 8], 0] = values[z, [0, 8], 2] = 1
                payload = values.tolist()
                reuse = bool(j)
                path.parent.mkdir(exist_ok=True, parents=True)
                driver._write(path, dict(values=payload, reuse=reuse,
                                        sha256=driver.fingerprint([binding, payload, reuse])))
    driver._write(folder/"report.json", driver._merge(folder, panel, reg))
    return layout


def test_verified_disjoint_sources_equal_photo_weights_and_private_outputs(tmp_path):
    root1, root2 = tmp_path/"first", tmp_path/"second"
    layout = _run(root1, ("42-D", "43-D"))
    _run(root2, ("42-B", "43-B"))
    result = tool.collect([root1, root2], layout)
    assert result["pairs"] == 11 and result["images"] == 9 and result["groups"] == 4
    assert result["invariant_copies"] > 0
    assert _entry(result, "matched", "D-B")["estimate"] == pytest.approx(100*4/9)
    assert not result["restricted"] and not result["partial"]
    assert result["outcomes"] == 22*4*15
    assert result["decodes"]+result["invariant_copies"] == result["outcomes"]
    out = tmp_path/"charts"
    tool.publish(result, out)
    assert sorted(p.name for p in out.iterdir()) == [
        "between.png", "conditions.png", "estimates.csv", "pathways.pdf", "report.json",
        "wandb_summary.json", "within.png"]
    assert (out/"pathways.pdf").read_bytes().startswith(b"%PDF")
    for image in out.glob("*.png"):
        assert image.read_bytes()[:4] == b"\x89PNG"
    with (out/"estimates.csv").open() as f:
        reader = csv.DictReader(f)
        assert {"image_id", "sha256", "indices", "text", "tokens", "prediction"}.isdisjoint(reader.fieldnames)
        assert len(list(reader)) == len(result["rows"])
    for path in out.iterdir():
        payload = path.read_bytes()
        assert not any(t in payload for t in (b"private-", b'"image_id"', b",image_id,", b"/tmp/", b"sha256"))
    assert all(isinstance(v, (float, int)) for v in json.loads((out/"wandb_summary.json").read_text()).values())
    with pytest.raises(ValueError):
        tool.publish(result, out)


@pytest.mark.parametrize("error", ["duplicate", "extra", "missing", "damage", "mean", "clusters", "interval"])
def test_incompatible_and_broken_evidence(tmp_path, error):
    root = tmp_path/"trial"
    layout = _run(root, ("42-D",))
    roots = [root]
    path = root/"report.json"
    report = driver._read(path)
    batch = next(root.rglob("batch-*.json"))
    if error == "duplicate":
        roots *= 2
    elif error == "extra":
        (batch.parent/"other.json").write_bytes(batch.read_bytes())
    elif error == "missing":
        batch.unlink()
    elif error == "damage":
        batch.write_text("{}")
    elif error == "mean":
        report["means"]["42-D"]["matched"]["correct"] = -1
    elif error == "clusters":
        layout["groups"] = [0]*9
    else:
        report["contrasts"]["42-D/matched-swapped"]["ci95_pp"] = [888, 999]
    driver._write(path, report)
    with pytest.raises(ValueError):
        tool.collect(roots, layout)


def test_cli_restricted_partial(tmp_path):
    root = tmp_path/"scores"
    layout = _run(root, ("42-B",), restricted=True)
    driver._write(tmp_path/"index.json", layout)
    out = tmp_path/"artifacts"
    tool.main(["--runs", str(root), "--layout", str(tmp_path/"index.json"), "--output", str(out)])
    result = driver._read(out/"report.json")
    assert result["partial"] and result["restricted"]
    assert not (out/"between.png").exists()
    assert all(r["arm"] == "B" for r in result["rows"])


def test_public_panels_have_in_frame_labels_and_restricted_notice():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    scores = {tag: _empty(5) for tag in tool.TAGS}
    for j, tag in enumerate(tool.TAGS):
        scores[tag][:, :, 0] = np.arange(5)[:, None]/(5+j)
        scores[tag][:, :, 2] = 1.
        scores[tag][:, :, 3] = np.arange(-2, 3)[:, None] * (1+j)
    result = _analyze(scores, [0, 1, 2, 2, 1], limit=5)
    lookup = {(r["seed"], r["arm"], r["term"], r["metric"]): r for r in result["rows"]}
    for fig in (tool._matrix(result, lookup), tool._forest(result, lookup, True), tool._forest(result, lookup, False)):
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        box = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
        assert box.xmin > 0 and box.ymin > 0 and box.xmax < fig.bbox.width and box.ymax < fig.bbox.height
        assert any("RESTRICTED" in text.get_text() for text in fig.texts)
        for ax in fig.axes:
            ticks = [x.get_window_extent(renderer) for x in ax.get_xticklabels() if x.get_text()]
            assert all(a.xmax < b.xmin for a, b in zip(ticks, ticks[1:]))
        fig.clear()
