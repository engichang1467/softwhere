"""Synthetic aggregate fixtures only. No scores, prompts or accelerator packages."""

import json
import re

from PIL import Image
import pytest

from tools import plot_textaware_support as plots


def _summary(scale=1.0):
    arms, effects = {}, {}

    def effect(name, value, spread=.12):
        radius = spread * scale
        primary = name in ("LC42/S", "LC43/S", "LC-LX42/S", "LC-LX43/S")
        effects[name] = dict(mean=value, lo=value-radius, hi=value+radius,
                             adj_lo=value-2*radius if primary else None,
                             adj_hi=value+2*radius if primary else None)

    for seed in (42, 43):
        for arm, scores, changes in (
            ("LA", (.5, .5, .25, .25), (0, 0, 1.)),
            ("LC", (.8, -.15, .6, .1) if seed == 42 else (.55, -.2, .3, .13), (48, 36, .87)),
            ("LX", (-.1, .12, -.28, .1), (45, 14, .95)),
        ):
            tag = arm+str(seed)
            values = dict(zip(("MN", "SN", "MR", "SR", "T"), (*scores, -.35), strict=True))
            m = {k: v*scale for k, v in values.items()}
            arms[tag] = dict(margins=m, wins={k: int(55+v*25) if scale else 0 for k, v in values.items()},
                             ties={k: 3 if scale else 128 for k in values},
                             order_changed=changes[0], set_changed=changes[1], jaccard=changes[2])
            s, n = m["MR"]-m["SR"], m["MN"]-m["SN"]
            for key, value in (("S", s), ("N", n), ("O", n-s), ("V", m["MR"]-m["T"])):
                effect(f"{tag}/{key}", value, 0 if arm == "LA" and key != "V" else .12)
        effect(f"LC-LX{seed}/S", effects[f"LC{seed}/S"]["mean"]-effects[f"LX{seed}/S"]["mean"])
    return dict(images=64, seeds=[42, 43], draws=20000, bootstrap_seed=42, family_size=4,
                arms=arms, effects=effects, passed=False)


def test_gallery(tmp_path):
    data = _summary()
    src = tmp_path/"synthetic.json"
    src.write_text(json.dumps(data, sort_keys=True))
    root, repeat = tmp_path/"charts", tmp_path/"repeat"
    plots.main([str(src), "--output", str(root)])
    plots.render(data, repeat)
    assert {p.name for p in root.iterdir()} == {
        "01-support.png", "02-effects.png", "03-margins.png", "04-layouts.png", "support.pdf"}
    for path in root.iterdir():
        blob = path.read_bytes()
        assert blob == (repeat/path.name).read_bytes()
        assert str(tmp_path).encode() not in blob
        if path.suffix == ".png":
            with Image.open(path) as img:
                assert img.size == (1500, 950)
                img.verify()
        else:
            assert blob.startswith(b"%PDF-") and b"CreationDate" not in blob
            assert len(re.findall(rb"/Type /Page\b", blob)) == 4
    with pytest.raises(FileExistsError):
        plots.render(data, root)
    with pytest.raises(ValueError):
        plots.render(data, "")


@pytest.mark.parametrize("scale", [0., 1e-9, 1e6])
def test_layout_extremes(scale):
    data = _summary(scale)
    plots._validate(data)
    for _, draw in plots.PAGES:
        fig = draw(data)
        plots._check_labels(fig)
        fig.clear()


@pytest.mark.parametrize("limit,passed", [(0., False), (-1e-12, False), (1e-12, True)])
def test_unrounded_fourth_lower_bound(limit, passed):
    data = _summary()
    data["effects"]["LC43/S"]["adj_lo"] = limit
    data["passed"] = passed
    plots._validate(data)
    fig = plots._primary(data)
    labels = {t.get_text() for t in fig.axes[0].texts}
    assert ("4 / 4" if passed else "3 / 4") in labels
    assert ("Exploratory criterion met" if passed else "Exploratory criterion missed") in labels
    assert any(plots._fmt(limit) in label for label in labels)
    fig.clear()
    data["passed"] = not passed
    with pytest.raises(ValueError, match="decision"):
        plots._validate(data)


@pytest.mark.parametrize("path,invalid", [
    ("seeds", [43, 42]), ("seeds", [42., 43]), ("images", 63), ("bootstrap_seed", 43),
    ("family_size", 6), ("draws", True), ("passed", 0), ("arms.extra", "unexpected text"),
    ("arms.LC42.margins.SN", float("inf")), ("arms.LC43.ties.MR", True),
    ("arms.LC42.wins.MN", 126), ("arms.LC42.wins.MN", 0), ("arms.LC42.wins.SR", 3.5),
    ("arms.LC42.ties.T", -1), ("arms.LC42.margins.MR", "0.6"), ("arms.LA42.wins.SR", 1),
    ("arms.LC42.wins.T", 12), ("arms.LX43.ties.T", 0),
    ("arms.LX42.set_changed", 46), ("arms.LX43.order_changed", 65), ("arms.LX43.jaccard", 1.),
    ("effects.LC42/O.mean", .4), ("effects.LC-LX43/S.mean", -.55),
    ("effects.LX43/N.adj_hi", 0.), ("effects.LC42/S.adj_lo", None),
    ("effects.LC42/S.lo", .9), ("effects.LC42/S.adj_hi", .6),
    ("effects.LC43/V.mean", float("nan")), ("effects.LA42/N.lo", -.01),
    ("effects.LX42/S.detail", "injected label"),
])
def test_fail_before_output(tmp_path, path, invalid):
    data = _summary()
    *parts, field = path.split(".")
    obj = data
    for key in parts:
        obj = obj[key]
    obj[field] = invalid
    with pytest.raises(ValueError):
        plots.render(data, tmp_path/"charts")
    assert not (tmp_path/"charts").exists()


def test_cli_duplicate_key(tmp_path):
    source = tmp_path/"synthetic.json"
    source.write_text('{"images": 64,' + json.dumps(_summary())[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        plots.main([str(source), "--output", str(tmp_path/"new")])


def test_layout_invariants_must_hold_for_question_selectors_too():
    data = _summary()
    data["arms"]["LC42"].update(order_changed=0, set_changed=0, jaccard=1.)
    with pytest.raises(ValueError, match="Identical layout"):
        plots._validate(data)
    data = _summary()
    data["arms"]["LC42"].update(order_changed=64, set_changed=0, jaccard=1.)
    plots._validate(data)  # All sequences can differ while membership stays fixed.


def test_arm_and_mode_order_independent_of_json_key_order():
    data = _summary()
    fig = plots._margins(data)
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert [s for s in texts if re.fullmatch(r"L[ACX] +4[23]", s)] == [
        "LA   42", "LA   43", "LC   42", "LC   43", "LX   42", "LX   43"]
    assert "128 questions" in " ".join(texts)
    fig.clear()
