"""Issue #80 regression on scripted box strings and symbolic patch sources only."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isfinite, lcm
from statistics import fmean

import torch

from textaware.refcoco import Frame, iou
from textaware.refcoco_menu import (
    CORE, GRID, K, PATCH, _draw, build_menu, check_pair, require, valid_sites, validate_menu,
)
from textaware.synthetic_stats import paired_summary

Box = tuple[float, float, float, float]
Sites = tuple[int, ...]
READERS = ("B42", "B43")
# Each fabricated referring expression belongs to exactly one recipient.
EXPRESSIONS = (
    ("the striped oval", "the plain square"),
    ("the single red dot", "the blue triangle"),
    ("the pale green star", "the orange circle"),
    ("the yellow crescent", "the dark blue diamond"),
    ("the checkered heart", "the purple hexagon"),
    ("the silver ring", "the solid black arrow"),
    ("the dotted rectangle", "the turquoise cross"),
    ("the thin red line", "the pink pentagon"),
)
CONTROLS = ("positive", "prefix_only", "one_failure")
# First letter = patch source, second = prefix. R is recipient, D is donor.
FACTORIAL = ("RR", "RD", "DR", "DD")
ADDITIONS = ("targeted", "random")
CONDITIONS = FACTORIAL + ADDITIONS + ("targeted_R4", "random_R4")
# Adjacent synthetic canvases donate to each other. Dimensions are stored, never rotated.
SCENES = ((518, 518, 1), (518, 518, 1), (518, 378, 6), (518, 378, 1),
          (378, 518, 8), (378, 518, 1), (518, 518, 1), (518, 380, 5))


@dataclass(frozen=True, slots=True)
class Additions:
    targeted: Sites
    random: Sites
    shortfall: int
    saturated: bool
    no_overlap: bool


@lru_cache(maxsize=32)
def _valid(frame: Frame) -> frozenset[int]:
    return frozenset(valid_sites(frame))


def _axis(lo: float, hi: float, source: int, scaled: int, pad: int) -> tuple[dict[int, int], int]:
    """Compute overlap lengths with one integer denominator for the entire axis."""
    if int(lo) == lo and int(hi) == hi:
        start, end, denominator = int(lo), int(hi), 1
    else:
        a, b = Fraction(str(lo)), Fraction(str(hi))
        denominator = lcm(a.denominator, b.denominator)
        start, end = int(a * denominator), int(b * denominator)
    if source != scaled or pad:
        denominator *= source
        start = start * scaled + pad * denominator
        end = end * scaled + pad * denominator
    stride = PATCH * denominator
    spans = {i: min(end, (i+1)*stride) - max(start, i*stride)
             for i in range(start // stride, (end-1) // stride + 1)}
    return spans, end - start


def _overlaps(frame: Frame, reference: Box) -> tuple[dict[int, int], int]:
    """Sparse intersection and total area numerators in the same projected units."""
    require(len(reference) == 4 and all(type(x) in (float, int) and isfinite(x) for x in reference),
            "Invalid reference")
    left, top, right, bottom = reference
    require(0 <= left < right <= frame.width and 0 <= top < bottom <= frame.height,
            "Invalid reference")
    w, h, dx, dy = frame.layout
    xs, width = _axis(left, right, frame.width, w, dx)
    ys, height = _axis(top, bottom, frame.height, h, dy)
    return {y*GRID+x: a*b for y, b in ys.items() for x, a in xs.items()}, width*height


def additions(frame: Frame, core: Sites, reference: Box, *, photo: int, seed: int) -> Additions:
    """Rank full unused patches by exact overlap area, breaking all ties in raster order."""
    require(isinstance(frame, Frame) and all(type(n) is int and n > 0 for n in (frame.width, frame.height)),
            "Invalid frame")
    valid = _valid(frame)
    require(len(core) == CORE and all(type(i) is int and i in valid for i in core)
            and core == tuple(sorted(set(core))), "Invalid ordered core")
    remaining = valid.difference(core)
    require(len(remaining) >= 4, "Fewer than four unused sites")
    areas, _ = _overlaps(frame, reference)
    # Sample the entire unused pool independently of the oracle and expression.
    uniform = tuple(_draw(remaining, photo, seed, "synthetic-reader"))
    ranked = sorted(areas.keys() & remaining, key=lambda i: (-areas[i], i))[:4]
    shortfall = 4 - len(ranked)
    if shortfall:
        ranked.extend(sorted(remaining.difference(ranked))[:shortfall])
    saturated = shortfall == 4 and any(i in areas for i in core)
    return Additions(tuple(sorted(ranked)), uniform, shortfall, saturated,
                     no_overlap=shortfall == 4 and not saturated)


@dataclass(frozen=True, slots=True)
class Request:
    photo: int
    side: int
    frame: Frame
    expression: str
    reference: Box
    foil: Box
    fixed: Sites
    core: Sites
    extra: Additions


@lru_cache(maxsize=32)
def _layout(frame: Frame, photo: int, seed: int) -> tuple[Sites, Sites]:
    # Spread tied image-only ranks over the canvas before any donor or box lookup.
    scores = -(torch.arange(GRID**2, dtype=torch.float32, device="cpu") % 17)
    menu = build_menu(scores, frame, image_key=photo, seed=seed)
    validate_menu(menu, frame, image_key=photo, seed=seed)
    return tuple(menu["layouts"][0]), tuple(menu["core"])


def _boxes(photo: int) -> tuple[Box, Box]:
    # Core-saturated, one overlap without a center, and padding-only.
    special = {0: (0, 0, 14, 14), 1: (20, 100, 22, 104), 7: (20, 0, 30, 1)}
    return special.get(photo, (140, 140, 182, 182)), (280, 280, 336, 336)


def _panel(seed: int) -> tuple[Request, ...]:
    require(type(seed) is int and 0 <= seed < 2**63, "Invalid synthetic seed")
    requests = []
    for photo, (width, height, _) in enumerate(SCENES):
        frame = Frame(width, height)
        fixed, core = _layout(frame, photo, seed)
        boxes = _boxes(photo)
        for side, reference in enumerate(boxes):
            extra = additions(frame, core, reference, photo=photo, seed=seed)
            requests.append(Request(photo, side, frame, EXPRESSIONS[photo][side], reference,
                                    boxes[1-side], fixed, core, extra))
    return tuple(requests)


def _validate(q: Request, seed: int) -> None:
    """Bind a row to the frozen scene, independently of any regenerated outputs."""
    require(type(q.photo) is int and 0 <= q.photo < len(SCENES)
            and type(q.side) is int and q.side in (0, 1), "Invalid recipient")
    require(q.frame == Frame(*SCENES[q.photo][:2]) and q.expression == EXPRESSIONS[q.photo][q.side],
            "Changed stored frame or prompt")
    boxes = (q.reference, q.foil) if q.side == 0 else (q.foil, q.reference)
    check_pair(q.frame, [dict(text=text, ann_id=s, sent_id=s, box=boxes[s])
                         for s, text in enumerate(EXPRESSIONS[q.photo])])
    require(boxes == _boxes(q.photo), "Changed paired labels")
    fixed, core = _layout(q.frame, q.photo, seed)
    require((q.fixed, q.core) == (fixed, core) and len(q.fixed) == K
            and all(type(i) is int for i in q.fixed) and len(set(q.fixed)) == K
            and set(q.core).issubset(q.fixed), "Image-only layout changed")
    expected = additions(q.frame, q.core, q.reference, photo=q.photo, seed=seed)
    require(q.extra == expected and type(q.extra.shortfall) is int
            and type(q.extra.saturated) is type(q.extra.no_overlap) is bool
            and all(type(i) is int for i in q.extra.targeted + q.extra.random),
            "Changed additions or coverage")


@dataclass(frozen=True, slots=True)
class Inputs:
    """Only the receiving prompt and symbolic sources. No labels, scores or condition tags."""
    expression: str
    patches: int
    prefix: int
    sites: Sites
    preview_sites: Sites = ()
    marker: str = "<image>"


def _inputs(q: Request) -> dict[str, Inputs]:
    text = q.expression
    sources = {"R": q.photo, "D": q.photo ^ 1}
    result = {a+b: Inputs(text, sources[a], sources[b], q.fixed) for a, b in FACTORIAL}
    for name in ADDITIONS:
        extra = getattr(q.extra, name)
        sites = tuple(sorted(q.core + extra))
        result[name] = Inputs(text, q.photo, q.photo, sites)
        result[name+"_R4"] = Inputs(text, q.photo, q.photo, sites, extra)
    return result


@dataclass(frozen=True, slots=True)
class Output:
    inputs: Inputs
    box_text: str
    reference_logp: float
    foil_logp: float


def _script(q: Request, reader: str, control: str) -> dict[str, Output]:
    """Deliberately fabricated outcomes. No reader inference or selection on scores."""
    require(reader in READERS and control in CONTROLS, "Unknown synthetic control")
    i = 2*q.photo + q.side + READERS.index(reader)
    good = i % 5 != 0
    hits = dict(RR=good, RD=i % 3 == 0, DR=i % 7 == 0, DD=False,
                targeted=good and q.extra.shortfall < 4, random=i % 7 == 0)
    if control == "prefix_only":
        hits.update(DR=hits["RR"], DD=hits["RD"], targeted=good, random=good)
    elif control == "one_failure" and reader == "B43":
        # One gain gives a positive mean but a zero fifth percentile.
        hits["targeted"] = hits["random"] or i == 2
    if q.extra.targeted == q.extra.random:
        hits["targeted"] = hits["random"]
    # B43 has no R4 attenuation even in the positive regression control.
    hits["targeted_R4"] = hits["random"] if reader == "B42" else hits["targeted"]
    hits["random_R4"] = hits["random"]
    # A repeated layout reuses the original response, including any invalid box.
    # Resolve the fixed factorial first, independently of the ordering of the result dict.
    plan = _inputs(q)
    scripted: dict[Inputs, Output] = {}
    for key in CONDITIONS:
        inputs = plan[key]
        if inputs in scripted:
            continue
        hit = hits[key]
        text = q.frame.encode(q.reference if hit else q.foil)
        if not hit and i % 4 == 0:
            text = "[100,100,100,200]"
        scripted[inputs] = Output(inputs, text, -1.0 if hit else -4.0, -2.0)
    return {key: scripted[inputs] for key, inputs in plan.items()}


@dataclass(frozen=True, slots=True)
class Score:
    correct: bool
    valid: bool
    overlap: float
    coverage: float
    margin_nats: float


def _decoded(frame: Frame, reference: Box, row: Output, coverage: float) -> Score:
    require(all(type(v) in (float, int) and isfinite(v) and v <= 0
                for v in (row.reference_logp, row.foil_logp)), "Invalid summed log probability")
    box = frame.decode(row.box_text)
    overlap = iou(box, reference)
    return Score(overlap >= .5, box is not None, overlap, coverage,
                 row.reference_logp - row.foil_logp)


def _score(q: Request, rows: dict[str, Output], *, seed: int = 42) -> dict[str, Score]:
    _validate(q, seed)
    require(set(rows) == set(CONDITIONS), "Incomplete or unexpected cells")
    result = {}
    seen: dict[Inputs, Output] = {}
    areas, total = _overlaps(q.frame, q.reference)
    for key, expected in _inputs(q).items():
        row = rows[key]
        require(row.inputs == expected and all(type(i) is int for i in
                (row.inputs.prefix, row.inputs.patches, *row.inputs.sites, *row.inputs.preview_sites)),
                "Changed prompt, donor, prefix, sites or replay")
        require(seen.setdefault(expected, row) == row, "Conflicting outputs for identical inputs")
        coverage = sum(areas.get(i, 0) for i in expected.sites) / total
        result[key] = _decoded(q.frame, q.reference, row, coverage)
    return result


def _units(values: list[float], *, donor: bool) -> list[float]:
    """Two expressions per photograph, two complete photographs per donor block."""
    width = 4 if donor else 2
    require(len(values) == 2*len(SCENES), "Incomplete synthetic panel")
    return [fmean(values[i:i+width]) for i in range(0, len(values), width)]


def _reader(panel: tuple[Request, ...], reader: str, control: str, *,
            draws: int, seed: int) -> dict:
    require([(q.photo, q.side) for q in panel] ==
            [(p, s) for p in range(len(SCENES)) for s in (0, 1)], "Changed panel order")
    require(len({q.expression.casefold().strip() for q in panel}) == len(panel),
            "Duplicate recipient prompt")
    for q in panel:
        _validate(q, seed)
    rows = [_score(q, _script(q, reader, control), seed=seed) for q in panel]
    cells = {}
    for key in CONDITIONS:
        scores = [row[key] for row in rows]
        cells[key] = dict(n=len(scores), hits=sum(s.correct for s in scores),
                          invalid=sum(not s.valid for s in scores),
                          accuracy=fmean(s.correct for s in scores),
                          validity=fmean(s.valid for s in scores),
                          mean_iou=fmean(s.overlap for s in scores),
                          coverage=fmean(s.coverage for s in scores),
                          margin_nats=fmean(s.margin_nats for s in scores))

    def diff(a: str, b: str, *, donor: bool = True) -> list[float]:
        return _units([r[a].correct - r[b].correct for r in rows], donor=donor)

    def summary(values: list[float]) -> dict:
        return paired_summary(values, draws=draws, seed=seed)

    patch = diff("RR", "DR")
    other = diff("RD", "DD")
    same = [v for i, v in enumerate(patch) if panel[4*i].frame.layout == panel[4*i+2].frame.layout]
    h = diff("targeted", "random", donor=False)
    r4 = diff("targeted_R4", "random_R4", donor=False)
    attenuation = summary([a-b for a, b in zip(h, r4, strict=True)])
    primary = dict(patch_recipient_prefix=summary(patch), targeted_minus_random=summary(h))
    for result in primary.values():
        result["positive"] = result["lower95"] > 0
    return dict(
        cells=cells, primary=primary,
        donor_diagnostics=dict(
            equal_letterbox=summary(same), patch_donor_prefix=summary(other),
            prefix_recipient_patches=summary(diff("RR", "RD")),
            prefix_donor_patches=summary(diff("DR", "DD")),
            interaction=summary([a-b for a, b in zip(patch, other, strict=True)])),
        r4_diagnostic=dict(
            targeted_minus_random=summary(r4),
            targeted_h_minus_r4=summary(diff("targeted", "targeted_R4", donor=False)),
            random_h_minus_r4=summary(diff("random", "random_R4", donor=False)),
            attenuation=attenuation, inconclusive=attenuation["lower95"] <= 0),
    )


def exercise(seed: int = 42, *, draws: int = 20_000) -> dict:
    """Run all three scripted controls. Effects are fractions, margins are in nats."""
    panel = _panel(seed)
    donor_counts = [len(_valid(panel[2*(q.photo ^ 1)].frame).intersection(q.fixed))
                    for q in panel[::2]]
    controls = {}
    for name in CONTROLS:
        readers = {r: _reader(panel, r, name, draws=draws, seed=seed) for r in READERS}
        passes = [test["positive"] for r in READERS for test in readers[r]["primary"].values()]
        controls[name] = dict(readers=readers, all_four_positive=all(passes),
                              positive_bounds=sum(passes))
    return dict(
        source="synthetic", issue=80, released=False, real_photos=0, training_updates=0,
        provider_calls=0, reader_calls=0, seed=seed, draws=draws, controls=controls,
        interpretation="Scripted regression only. No scientific gate decision.",
        attribution_withheld=True, leakage_cleared=False, r4_is_diagnostic=True,
        attribution_limits=["synthetic only", "symbolic replay", "no independent leakage clearance"],
        box_metric="stored xyxy, IoU >= 0.5, invalid boxes count as misses",
        coverage_rule="full unpadded patches, descending overlap area, raster ties and zero-gain fill",
        units=dict(accuracy="fraction", margin="nats", coverage="fraction of reference area",
                   lower95="one-sided bootstrap fifth percentile", patch="reciprocal pair",
                   additions="whole photo"),
        factorial_order="patch then prefix, R=recipient, D=reciprocal donor",
        geometry=dict(synthetic_photos=len(SCENES), recipients=len(panel), exclusions=0,
                      donor_blocks=len(SCENES)//2, stored_axis_swaps=sum(o >= 5 for _, _, o in SCENES),
                      core_sites=CORE, fixed_sites=len(panel[0].fixed),
                      donor_eligible_sites_by_direction=donor_counts,
                      zero_eligible_directions=donor_counts.count(0),
                      equal_letterbox_blocks=sum(panel[i].frame.layout == panel[i+2].frame.layout
                                                 for i in range(0, len(panel), 4)),
                      saturated=sum(q.extra.saturated for q in panel),
                      no_eligible_overlap=sum(q.extra.no_overlap for q in panel),
                      shortfall_cases=sum(q.extra.shortfall > 0 for q in panel),
                      zero_gain_fillers=sum(q.extra.shortfall for q in panel)),
    )
