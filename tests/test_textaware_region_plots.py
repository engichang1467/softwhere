"""Synthetic panels and histories only. No checkpoint, device or dataset access."""

import json
import re

from PIL import Image
import pytest

from textaware.region_stats import summarize_regions
from tools import plot_textaware_regions as plots


def _panel(n, flat=False):
    # Two eligible ordered layouts that share 71/72 sites.
    sites = [37*y+x for y in range(0, 37, 2) for x in range(0, 37, 2)]
    x, y = [0, *sites[2:73]], [2, *sites[2:73]]
    dense = list(range(1369))
    rows = []
    for i in range(n):
        qs = [dict(question=f"Synthetic hidden-fixture {j}?", answer=ans, target=[2*j])
              for j, ans in enumerate(("amber", "violet"))]
        for seed in (42, 43):
            for a, arm in enumerate(("A", "C", "LA", "LC", "LX")):
                t = i + seed + a
                pair = (x, x)
                if arm in ("C", "LC", "LX") and not flat:
                    if t % 7 == 0:
                        pair = (x, x[::-1])
                    elif t % 5 != 0:
                        pair = (x, y) if (t % 4 < (1, 2, 2, 3, 1)[a]) else (y, x)
                results = []
                for j in range(2):
                    modes = {"dense": dense, "question_only": []}
                    if arm in ("C", "LC", "LX"):
                        modes.update(matched=pair[j], swapped=pair[1-j])
                    else:
                        modes["image_only"] = pair[j]
                    for mode, plan in modes.items():
                        hit = 2*j in plan
                        right = not flat and (hit and t % 3 != 0 or not plan and (t+j) % 11 == 0)
                        pred = qs[j]["answer"] if right else (" " if t % 3 else "...")
                        if not flat and plan and plan[0] == 2:
                            pred += "!"
                        results.append(dict(question=j, budget=len(plan), sites=plan, condition=mode,
                                            hit=hit, correct=right, prediction=pred, reference_tokens=j+1,
                                            reference_logp=0 if flat else (-.25 if hit else -3.5) - a*.11))
                rows.append(dict(questions=qs, results=results, sha256=f"hidden-fixture-{i:03d}",
                                 arm=arm, seed=seed))
    report = summarize_regions(rows)
    report.update(panel="color" if n == 64 else "relation", manifest_sha256="hidden-fixture",
                  timings={"unused": "hidden-fixture"})
    return report


def _history(arm, seed=42):
    rows = []
    for i in range(1, 129):
        a = ("LA", "LC", "LX").index(arm)
        adj = seed-42
        row = {"train/step": i, "train/region_ce": 1+4/(i/15+1)+a*.18,
               "train/caption_ce": 5-.004*i+.1*adj, "train/region_kl": .12+.02*a+.001*i,
               "train/caption_kl": .1+.02*a+.001*i+.01*adj, "train/grad_norm": .5+i/128+a*.1,
               "perf/imgs_per_sec": 11+i%3}
        if i == 1 or i % 32 == 0:
            row["probe/answer_head_grad"] = 1e-6*i
            if arm != "LA":
                row["probe/answer_question_grad"] = 1e-9*i
        rows.append(row)
    return rows


@pytest.fixture(scope="module")
def panels():
    return _panel(64), _panel(16)


def _write(root, panels):
    stats, fits = root/"hidden-fixture-stats", root/"hidden-fixture-fits"
    stats.mkdir()
    for tag, report in zip(("color", "relation"), panels):
        (stats/f"{tag}.json").write_text(json.dumps(report))
    for seed in (42, 43):
        for arm in ("LA", "LC", "LX"):
            path = fits/f"{arm}{seed}"
            path.mkdir(parents=True)
            (path/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in _history(arm, seed)))
    return stats, fits


def test_cli_gallery(tmp_path, panels):
    stats, fits = _write(tmp_path, panels)
    output = tmp_path/"gallery"
    args = ["--stats", str(stats), "--fits", str(fits), "--output", str(output)]
    plots.main(args)
    names = {name+".png" for name, _ in plots.PAGES} | {"textaware-regions.pdf"}
    assert len(names) == 8 and {p.name for p in output.iterdir()} == names
    for path in output.iterdir():
        raw = path.read_bytes()
        assert b"hidden-fixture" not in raw and bytes(str(tmp_path), "utf8") not in raw
        if path.suffix == ".png":
            with Image.open(path) as im:
                assert im.size == (2160, 1368)
                assert im.info["Software"] == "TextAware"
                im.verify()
        else:
            assert raw.startswith(b"%PDF") and b"/CreationDate" not in raw
            assert len(re.findall(rb"/Type /Page\b", raw)) == 7
    with pytest.raises(FileExistsError):
        plots.main(args)


def test_flat_or_nearly_identical_render():
    color, relation = _panel(64, True), _panel(16, True)
    plots._check_panel(color, 64)
    plots._check_panel(relation, 16)
    fits = {}
    for seed in (42, 43):
        for arm in plots.LOCAL:
            rows = _history(arm, seed)
            for row in rows:
                row.update({"train/region_ce": 0., "train/caption_ce": 1e-9, "train/grad_norm": 1.,
                            "train/region_kl": -1e-8, "train/caption_kl": 0.})
            fits[seed, arm] = plots._summarize_fit(rows, arm)
    for _, draw in plots.PAGES:
        fig = draw(fits if draw is plots._training else relation if draw is plots._relation else color)
        plots._check_labels(fig)
        labels = [t.get_text() for t in fig.axes[0].texts]
        assert not any("hidden-fixture" in label for label in labels)
        assert any("EXPLORATORY" in label for label in labels)
        if draw in (plots._relation, plots._rates):
            assert labels.count("N/A") == 10
        if draw is plots._primary:
            assert labels.count("0.00   [0.00, 0.00]") == 8
        if draw is plots._training:
            assert any("128 updates per fit" in t for t in labels)
            assert any("LOCALIZED FITS" in t for t in labels)
            assert not any("n = 64 images" in t for t in labels)
        if draw is plots._questions:
            assert "≤ 50%" in labels
        if draw is plots._relation:
            assert any("SECONDARY" in label for label in labels)
        fig.clear()


def test_family_and_swap_sign(panels):
    color, _ = panels
    labels = [t.get_text() for t in plots._primary(color).axes[0].texts]
    for key, entry in color["contrasts"].items():
        if entry["primary"]:
            mid, low, high = [plots._fmt(100*x) for x in (entry["difference"], *entry["bonferroni_95"])]
            assert f"{mid}   [{low}, {high}]" in labels
    for arm in ("C", "LC", "LX"):
        key = f"42/{arm}/72/"
        rates = color["conditions"]
        for metric in plots.METRICS:
            diff = rates[key+"matched"][metric] - rates[key+"swapped"][metric]
            assert plots._effect(color, 42, arm+"-swap", metric)[0] == pytest.approx(100*diff)
    assert plots._effect(color, 42, "LX-swap", "target_recall")[0] < 0
    assert plots._effect(color, 42, "LC-swap", "target_recall")[0] > 0


def test_clipping_and_probes():
    fit = plots._summarize_fit(_history("LA"), "LA")
    assert fit["clipped"] == 64  # Update 64 has norm exactly 1.
    assert fit["question"] is None and fit["head"] == 1e-6
    assert fit["series"]["region_kl"][0] == pytest.approx(.1245)
    assert fit["series"]["caption_kl"][-1] == pytest.approx(.2245)
    assert plots._summarize_fit(_history("LX"), "LX")["question"] == 1e-9


@pytest.mark.parametrize("case", ["short", "repeat", "nan", "extra_probe", "missing_probe", "nonpositive", "rate"])
def test_invalid_fit(case):
    rows = _history("LC")
    if case == "short":
        rows.pop()
    elif case == "repeat":
        rows[99]["train/step"] = 99
    elif case == "nan":
        rows[33]["train/caption_ce"] = float("nan")
    elif case == "extra_probe":
        rows[1]["probe/answer_head_grad"] = 1
    elif case == "missing_probe":
        del rows[31]["probe/answer_question_grad"]
    elif case == "nonpositive":
        rows[127]["probe/answer_head_grad"] = 0.
    else:
        rows[98]["perf/imgs_per_sec"] = -1
    with pytest.raises(ValueError):
        plots._summarize_fit(rows, "LC")


@pytest.mark.parametrize("case", ["status", "tag", "target", "family", "swapped", "adjusted", "layout"])
def test_invalid_panel(case, panels):
    r = json.loads(json.dumps(panels[0]))
    if case == "status":
        r["status"] = "pass"
    elif case == "tag":
        r["panel"] = "relation"
    elif case == "target":
        r["conditions"]["42/LA/0/question_only"]["target_recall"] = 0.
    elif case == "family":
        r["contrasts"]["43/72/LC-LA/target_recall"]["primary"] = False
    elif case == "swapped":
        r["contrasts"]["42/72/LX-swap/target_recall"]["difference"] *= -1
    elif case == "adjusted":
        r["contrasts"]["43/72/LC-swap/target_recall"]["bonferroni_95"] = [1., -1.]
    else:
        r["selection"]["42/LX/72"]["unchanged_order"] = 65
    with pytest.raises(ValueError):
        plots._check_panel(r, 64)


def test_missing_fit_and_empty_sources(tmp_path, panels):
    stats, fits = _write(tmp_path, panels)
    out = tmp_path/"missing"
    (fits/"LX43"/"metrics.jsonl").write_text("")
    with pytest.raises(ValueError):
        plots.render(stats, fits, out)
    assert not out.exists()
    with pytest.raises(SystemExit):
        plots.main(["--stats", "", "--fits", str(fits), "--output", str(out)])
    with pytest.raises(ValueError, match="Duplicate"):
        plots._read('{"train/step":1,"train/step":2}')


def test_aggregate_label_prior_is_optional_and_anonymous(panels):
    prior = {"distinct": 8, "most_common_count": 24, "label": "hidden-fixture"}
    color = dict(panels[0], label_priors=prior)
    fig = plots._questions(color)
    plots._check_labels(fig)
    labels = [t.get_text() for t in fig.axes[0].texts]
    assert "18.75%" in labels and "≤ 50%" not in labels
    assert not any("hidden-fixture" in label for label in labels)
    fig.clear()
    for distinct, count in ((4, 65), (2, 63), (128, 2), (8, True)):
        with pytest.raises(ValueError, match="reference counts"):
            plots._questions(dict(color, label_priors=dict(distinct=distinct, most_common_count=count)))
