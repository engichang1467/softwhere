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


def _summaries():
    return {f"{a}{s}": plots._summarize_fit(_history(a, s), a)
            for s in (42, 43) for a in ("LA", "LC", "LX")}


def _minimal_panel(panel, *, color):
    """Keep every input the gallery and its consistency checks need."""
    def take(obj, keys):
        return {key: obj[key] for key in keys}

    stats = take(panel, ("status", "split", "dense", "full_schedule", "primary", "seeds",
                         "image_count", "budgets", "draws", "bootstrap_seed", "family_size"))
    stats.update(conditions={}, selection={}, comparisons={}, contrasts={})
    if color and "label_priors" in panel:
        stats["label_priors"] = take(panel["label_priors"], ("distinct", "most_common_count"))
    ref = ("reference_logp", "reference_logp_per_token")
    pairs = ("LC-LA", "LC-C", "LA-A", "LC-LX", "C-A", "C-swap", "LC-swap", "LX-swap",
             "A-question_only", "C-question_only", "LA-question_only", "LC-question_only",
             "LX-question_only", "LC-dense")
    for seed in (42, 43):
        for arm, mode in plots._rows():
            k = {"dense": 1369, "question_only": 0}.get(mode, 72)
            key = f"{seed}/{arm}/{k}/{mode}"
            metrics = ("answer_accuracy",) if not k else plots.METRICS
            stats["conditions"][key] = take(panel["conditions"][key], (
                "questions", "blank_rate", "normalized_blank_rate", *metrics, *ref))
        for arm in ("C", "LC", "LX"):
            key = f"{seed}/{arm}/72"
            stats["selection"][key] = take(panel["selection"][key], (
                "images", "questions", "unchanged_order", "unchanged_set", "order_only", "mean_jaccard"))
        for pair in pairs:
            key = f"{seed}/72/{pair}"
            src = panel["comparisons"][key]
            cmp = stats["comparisons"][key] = {}
            if pair.endswith("-swap"):
                cmp.update(take(src, ("questions", "prediction_changes", "raw_prediction_changes")))
            if color and pair.endswith("-question_only"):
                cmp["prediction_changes"] = src["prediction_changes"]
            for m in ref:
                cmp[m] = take(src[m], ("difference", "nominal_95"))
            for m in plots.METRICS:
                if m == "target_recall" and pair.endswith("-question_only"):
                    continue
                cmp[m] = take(src[m], ("wins", "losses"))
                effect = key + "/" + m
                fields = ["primary", "difference", "nominal_95"]
                if pair in ("LC-LA", "LC-swap"):
                    fields.append("bonferroni_95")
                stats["contrasts"][effect] = take(panel["contrasts"][effect], fields)
    return stats


def test_public_cli_byte_identical_with_minimum_stats(tmp_path, panels, monkeypatch):
    color = dict(panels[0], label_priors={"distinct": 8, "most_common_count": 24, "label": "hidden-fixture"})
    stats, fits = _write(tmp_path, (color, panels[1]))
    private, public = tmp_path/"private", tmp_path/"public"
    plots.render(stats, fits, private)
    exported = plots.export_public_fits(fits)
    assert exported == _summaries()
    path = tmp_path/"public-fits.json"
    path.write_text(json.dumps(exported, sort_keys=True, allow_nan=False))
    assert "hidden-fixture" not in path.read_text()
    for name, panel in (("color", color), ("relation", panels[1])):
        minimal = _minimal_panel(panel, color=name == "color")
        assert [len(minimal[k]) for k in ("conditions", "selection", "comparisons", "contrasts")] == [36, 6, 28, 46]
        (stats/f"{name}.json").write_text(json.dumps(minimal, sort_keys=True))
    monkeypatch.setattr(plots, "_fits", lambda *_: pytest.fail("Private history read"))
    plots.main(["--stats", str(stats), "--public-fits", str(path), "--output", str(public)])
    names = {name+".png" for name, _ in plots.PAGES} | {"textaware-regions.pdf"}
    assert len(names) == 8 and {p.name for p in public.iterdir()} == names
    for name in names:
        assert (public/name).read_bytes() == (private/name).read_bytes(), name
    with pytest.raises(FileExistsError):
        plots.render_public(stats, exported, public)


@pytest.mark.parametrize(("path", "value"), [
    ((), []), (("unknown",), 1), (("LA42",), None), (("LX43", "note"), "hidden-fixture"),
    (("LA42", "question"), 0), (("LC43", "question"), None), (("LC43", "question"), "1e-9"),
    (("LX43", "head"), True), (("LC42", "rate"), 0), (("LA43", "norm"), float("nan")),
    (("LX42", "peak"), float("inf")), (("LX42", "peak"), .1), (("LA42", "head"), -1),
    (("LC43", "clipped"), False), (("LC43", "clipped"), 1.5), (("LA42", "clipped"), 129),
    (("LC42", "clipped"), -1), (("LA42", "clipped"), 0), (("LC42", "clipped"), 62),
    (("LA42", "norm"), 1.4), (("LA42", "norm"), .4), (("LA42", "series"), []),
    (("LA43", "series", "extra"), [1]*16), (("LA43", "series", "region_ce"), [1]*15),
    (("LC43", "series", "region_kl"), [0]*17), (("LC43", "series", "region_kl"), "0"*16),
    (("LC43", "series", "caption_ce", 0), -1e-12), (("LA42", "series", "caption_kl", 7), -2e-5),
    (("LC43", "series", "caption_ce", 4), False), (("LC43", "series", "caption_ce", 8), 10**400),
    (("LC43", "series", "caption_ce", 2), 1e308), (("LX42", "series", "region_kl", 12), "hidden-fixture"),
    (("LA43", "series", "region_ce", 15), float("nan")),
])
def test_malformed_public_input(path, value):
    histories = _summaries()
    node = histories
    if path:
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    else:
        histories = value
    with pytest.raises(ValueError):
        plots._public_runs(histories)


def test_public_clipping_and_kl_boundaries():
    histories = _summaries()
    for key, count, norm, peak in (("LA42", 0, 1., 1.), ("LC42", 128, 1.1, 1.2),
                                   ("LX43", 64, .9, 1.25)):
        histories[key].update(clipped=count, norm=norm, peak=peak)
        histories[key]["series"]["caption_kl"] = [-1e-5]*16
    assert len(plots._public_runs(histories)) == 6
    del histories["LX42"]
    with pytest.raises(ValueError):
        plots._public_runs(histories)


def test_reject_invalid_source_before_output(tmp_path, panels):
    stats, fits = _write(tmp_path, panels)
    out = tmp_path/"figures"
    public = tmp_path/"public.json"
    base = ["--stats", str(stats), "--output", str(out)]
    for flags in ([], ["--fits", str(fits), "--public-fits", str(public)], ["--public-fits", ""]):
        with pytest.raises(SystemExit):
            plots.main([*base, *flags])
    nonfinite = _summaries()
    nonfinite["LC42"]["head"] = float("nan")
    for invalid in ('{"LA42":1,"LA42":2}', json.dumps(nonfinite)):
        public.write_text(invalid)
        with pytest.raises(ValueError):
            plots.main([*base, "--public-fits", str(public)])
    bad = _summaries()
    del bad["LC43"]["series"]["caption_ce"]
    with pytest.raises(ValueError):
        plots.render_public(stats, bad, out)
    rows = _history("LC")
    rows[63]["train/step"] = 63
    (fits/"LC43"/"metrics.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    with pytest.raises(ValueError, match="reordered update"):
        plots.export_public_fits(fits)
    assert not out.exists()
