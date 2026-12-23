"""Synthetic-only rendering checks against the production aggregate contract."""

import json
import re

from PIL import Image
import pytest

from textaware.offline_stats import summarize
from tools import plot_textaware_replay as plots


def _synthetic(n, flat):
    """Build legal layouts on a stride-two lattice. No images or model calls."""
    lattice = [37*y+x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    budgets = (72,) if n == 16 else (72, 16, 128, 136)
    dense = list(range(1369))
    rows = []
    for seed in (42, 43):
        for index in range(n):
            for arm in "ABCD":
                t = index + seed + ord(arm)
                questions = [dict(question=f"hidden-synthetic-{q}?", answer=answer, target=[2*q])
                             for q, answer in enumerate(("orange", "blue"))]
                results = []
                for q in range(2):
                    plans = [("question_only", []), ("dense", dense)]
                    for k in budgets:
                        filler = lattice[2:k+2]
                        if flat:
                            own = other = filler
                        elif (t+k) % 4 == 0:
                            own, other = filler, list(reversed(filler))
                        else:
                            y = int((t+k) % 3 == 0)
                            own, other = [2*y, *filler[1:]], [2*(1-y), *filler[1:]]
                        if arm in "AB":
                            plans.append(("image_only", own))
                        else:
                            a, b = (own, other) if not q else (other, own)
                            plans.extend((("matched", a), ("swapped", b)))
                    for kind, sites in plans:
                        hit = 2*q in sites
                        correct = not flat and hit and (t+q) % 3 != 1
                        pred = questions[q]["answer"] if correct else ("..." if t % 3 == 0 else " ")
                        if not flat and t % 3 == 1 and sites and sites[0] == 2:
                            pred += "!"
                        results.append(dict(question=q, condition=kind, budget=len(sites), sites=sites,
                                            hit=hit, correct=correct, prediction=pred,
                                            reference_logp=0. if flat else (-.4 if hit else -5.75),
                                            reference_tokens=1+q))
                rows.append(dict(sha256=f"hidden-synthetic-{index}", seed=seed, arm=arm,
                                 questions=questions, results=results))
    r = summarize(rows, budgets=budgets)
    r.update(manifest_sha256="hidden-synthetic-digest", timings={"unused": "hidden-synthetic-host"})
    return r


@pytest.fixture(scope="module")
def reports():
    return _synthetic(64, False), _synthetic(16, False)


def test_cli_gallery(tmp_path, reports):
    src = tmp_path / "hidden-synthetic-input"
    src.mkdir()
    for name, r in zip(("color", "relation"), reports):
        (src / (name+".json")).write_text(json.dumps(r))
    out = tmp_path / "gallery"
    args = ["--stats", str(src), "--output", str(out)]
    plots.main(args)
    expected = {name+".png" for name, _ in plots.PAGES} | {"textaware-replay.pdf"}
    assert {p.name for p in out.iterdir()} == expected and len(expected) == 7
    for file in out.iterdir():
        payload = file.read_bytes()
        assert b"hidden-synthetic" not in payload and bytes(str(tmp_path), "utf8") not in payload
        if file.suffix == ".png":
            with Image.open(file) as im:
                assert im.size == (2160, 1368)
                assert im.info["Software"] == "TextAware"
                im.verify()
        else:
            assert payload.startswith(b"%PDF") and len(re.findall(rb"/Type /Page\b", payload)) == 6
            assert b"/CreationDate" not in payload
    with pytest.raises(FileExistsError):
        plots.main(args)


def test_coincident_data_and_zero_intervals():
    color, relation = _synthetic(64, True), _synthetic(16, True)
    plots._validate(color, relation=False)
    plots._validate(relation, relation=True)
    for name, draw in plots.PAGES:
        fig = draw(relation if draw is plots._relation else color)
        plots._check_labels(fig)
        labels = [t.get_text() for t in fig.axes[0].texts]
        assert not any("hidden-synthetic" in s for s in labels)
        assert any("EXPLORATORY" in s for s in labels)
        if draw is plots._forest:
            assert labels.count("0.00   [0.00, 0.00]") == 8
        if draw in (plots._rates, plots._relation):
            assert labels.count("N/A") == 8
        if draw is plots._relation:
            assert any("SECONDARY" in s for s in labels)
        fig.clear()


def test_adjusted_not_nominal_and_budget_order(reports):
    r, _ = reports
    fig = plots._forest(r)
    labels = [t.get_text() for t in fig.axes[0].texts]
    for metric, contrast, seed in plots._primary():
        entry = r["contrasts"][f"{seed}/72/{contrast}/{metric}"]
        mid, lo, hi = [plots._signed(100*v) for v in (entry["difference"], *entry["bonferroni_95"])]
        assert f"{mid}   [{lo}, {hi}]" in labels
    fig = plots._curves(r)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert [s for s in labels if s in {"16", "72", "128", "136"}] == ["16", "72", "128", "136"] * 8


@pytest.mark.parametrize("bad", ["scope", "primary", "text", "interval", "count", "effect", "layout", "logp"])
def test_bad_report_leaves_no_gallery(bad, reports, tmp_path):
    color, relation = json.loads(json.dumps(reports))
    key = color["contrasts"]["42/72/C-swap/target_recall"]
    if bad == "scope":
        relation["status"] = "pass"
    elif bad == "primary":
        key["primary"] = False
    elif bad == "text":
        relation["conditions"]["42/A/0/question_only"]["target_recall"] = 0
    elif bad == "interval":
        key["bonferroni_95"] = [.4, -.4]
    elif bad == "count":
        color["conditions"]["43/D/16/swapped"]["questions"] -= 1
    elif bad == "effect":
        key["difference"] += .01
    elif bad == "layout":
        color["selection"]["43/C/128"]["unchanged_set"] = 65
    elif bad == "logp":
        relation["conditions"]["42/A/72/image_only"]["reference_logp"] = float("nan")
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        plots.render(color, relation, out)
    assert not out.exists()


def test_extreme_and_near_equal_annotations(reports):
    r = json.loads(json.dumps(reports[0]))
    for i, (metric, contrast, seed) in enumerate(plots._primary()):
        cell = r["contrasts"][f"{seed}/72/{contrast}/{metric}"]
        cell.update(difference=(-1)**i, bonferroni_95=[-1, 1])
    for cell in r["conditions"].values():
        cell.update(reference_logp=-110.001, reference_logp_per_token=-110.002)
    fig = plots._forest(r)
    plots._check_labels(fig)
    assert any("−100.00" in t.get_text() for t in fig.axes[0].texts)
    plots._check_labels(plots._decode(r))
    for key, cell in r["conditions"].items():
        if key.endswith("/matched"):
            cell["answer_accuracy"] = 127/128
        if key.endswith("/swapped"):
            cell["answer_accuracy"] = 1.
    fig = plots._curves(r)
    plots._check_labels(fig)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert "99.2" in labels and "100.0" in labels
