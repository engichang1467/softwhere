"""Issue #76 regression on invented outcomes only. Never authorizes scoring or fitting."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from functools import lru_cache
from itertools import combinations
from math import isfinite
from statistics import fmean
from typing import Literal, TypedDict

import torch

from textaware import refcoco_menu as menu
from textaware.refcoco import Frame
from textaware.synthetic_reader import additions
from textaware.synthetic_stats import paired_summary

Reader = Literal["B42", "B43"]
Fixture = Literal["positive", "no_headroom", "one_reader_failure"]
READERS = ("B42", "B43")
FIXTURES = ("positive", "no_headroom", "one_reader_failure")
PHOTOS = 256
PAIRS = tuple(combinations(range(4), 2))
LIMITS = {"separate_minus_default": .01, "separate_minus_random": .01,
          "separate_minus_shared": 0., "image_margin_nats": 0., "targeted_minus_random": 0.}
_FRAME = Frame(518, 518)


class Outcome(TypedDict):
    identity: str
    valid: bool
    iou: float
    correct: bool
    true_logp: float
    foil_logp: float
    margin_nats: float


class Option(TypedDict):
    option: int
    recipients: list[Outcome]


class Coverage(TypedDict):
    reference: tuple[int, int, int, int]
    box_sites: int
    core: int
    targeted_sites: tuple[int, ...]
    random_sites: tuple[int, ...]
    targeted: int
    random: int
    small: bool
    shortfall: int
    saturated: bool


class Photo(TypedDict):
    fixture: Fixture
    reader: Reader
    index: int
    seed: int
    menu: dict
    answer_lengths: list[int]
    payloads: dict[str, list[Option]]
    controls: dict[str, list[Outcome]]
    coverage: list[Coverage]


def _input_keys(reader: Reader, index: int, layout: dict, coverage: list[Coverage], *,
                fixture: Fixture, seed: int) -> dict[str, list[str]]:
    """Bind each scripted request to its visual inputs. Slot names never enter the key."""
    def key(side: int, image: int, sites: list[int], preview: tuple[int, ...] | list[int] = ()) -> str:
        # The source supplies both the prefix and the pixels. The receiving request stays fixed.
        return menu.fingerprint([fixture, seed, reader, index, side, image, sites, preview])

    keys = {}
    for j, sites in enumerate(layout["layouts"]):
        for name, preview in (("H", ()), ("R", sites), ("R4", layout["options"][j])):
            keys[f"{name}/{j}"] = [key(side, index, sites, preview) for side in range(2)]
    keys["mismatched"] = [key(side, index ^ 1, layout["layouts"][0]) for side in range(2)]
    for name in ("targeted", "random"):
        keys[name] = [key(side, index, sorted([*layout["core"], *c[name + "_sites"]]))
                      for side, c in enumerate(coverage)]
    return keys


def _outcome(identity: str, hit: bool, invalid: bool, margin: float) -> Outcome:
    valid = hit or not invalid
    overlap = .5 if hit else (.25 if valid else 0.)
    return Outcome(identity=identity, valid=valid, iou=overlap, correct=valid and overlap >= .5,
                   true_logp=-12. + margin, foil_logp=-12., margin_nats=margin)


def _check_outcome(row: Outcome) -> None:
    overlap, valid = row["iou"], row["valid"]
    menu.require(type(valid) is bool and type(overlap) in (float, int) and 0 <= overlap <= 1
                 and (valid or overlap == 0) and row["correct"] is (valid and overlap >= .5),
                 "Inconsistent validity, IoU or success")
    a, b = row["true_logp"], row["foil_logp"]
    menu.require(all(type(x) in (float, int) and isfinite(x) and x <= 0 for x in (a, b))
                 and type(row["margin_nats"]) in (float, int) and row["margin_nats"] == a - b,
                 "Inconsistent reference or foil score")


def _check_identity(reader: Reader, index: int, seed: int) -> None:
    menu.require(reader in READERS and type(index) is int and 0 <= index < PHOTOS
                 and type(seed) is int and 0 <= seed < 2**63, "Invalid synthetic identity")


def validate_photo(photo: Photo, digest: str | None = None, *, reader: Reader | None = None,
                   index: int | None = None, seed: int = 42, fixture: Fixture = "positive") -> None:
    """Check the expected panel slot and recompute geometry even for resealed observations."""
    if digest is not None:
        menu.require(menu.fingerprint(photo) == digest, "Changed synthetic photo")
    menu.require(set(photo) == Photo.__required_keys__, "Incomplete synthetic photo")
    menu.require(fixture in FIXTURES and photo["fixture"] == fixture, "Changed fixture")
    _check_identity(photo["reader"], photo["index"], photo["seed"])
    reader = photo["reader"] if reader is None else reader
    index = photo["index"] if index is None else index
    _check_identity(reader, index, seed)
    menu.require((photo["reader"], photo["index"], photo["seed"]) == (reader, index, seed),
                 "Changed reader, photo order or seed")
    layout, coverage = _geometry(index, seed)
    menu.require(menu.fingerprint(photo["menu"]) == menu.fingerprint(layout), "Changed seeded menu")
    menu.require(menu.fingerprint(photo["coverage"]) == menu.fingerprint(coverage),
                 "Changed synthetic coverage")
    lengths = photo["answer_lengths"]
    menu.require(lengths == [9, 9 + index % 2] and all(type(n) is int for n in lengths),
                 "Invalid answer length")
    menu.require(set(photo["payloads"]) == set(menu.PAYLOADS)
                 and set(photo["controls"]) == {"mismatched", "targeted", "random"},
                 "Incomplete payloads or controls")

    keys = _input_keys(reader, index, layout, coverage, fixture=fixture, seed=seed)
    observed: dict[str, Outcome] = {}

    def check_rows(rows: list[Outcome], source: str) -> None:
        menu.require(len(rows) == 2, "Incomplete requests")
        for side, row in enumerate(rows):
            key = keys[source][side]
            menu.require(set(row) == Outcome.__required_keys__ and row["identity"] == key,
                         "Changed observation identity")
            _check_outcome(row)
            menu.require(observed.setdefault(key, row) == row, "Inconsistent outcomes for identical inputs")

    for name, options in photo["payloads"].items():
        menu.require(len(options) == 4, "Incomplete layouts")
        for j, option in enumerate(options):
            menu.require(set(option) == Option.__required_keys__ and type(option["option"]) is int
                         and option["option"] == j, "Invalid layout order")
            check_rows(option["recipients"], f"{name}/{j}")
    for name, rows in photo["controls"].items():
        check_rows(rows, name)


@lru_cache(maxsize=2 * PHOTOS)
def _geometry(index: int, seed: int) -> tuple[dict, list[Coverage]]:
    # The cached template stays private. Each fabricated photo gets its own copy.
    scores = torch.zeros(menu.GRID**2, dtype=torch.float32, device="cpu")
    layout = menu.build_menu(scores, _FRAME, image_key=f"synthetic-{index}", seed=seed)
    core = tuple(layout["core"])
    return layout, [_coverage(index, side, seed, core) for side in range(2)]


def _coverage(index: int, side: int, seed: int, core: tuple[int, ...]) -> Coverage:
    # Full-patch-aligned boxes allow exact counts. Use #80's independent controls
    # over all unused sites, separate from the four deployable #75 options.
    width = (1, 1, 2, 8)[(index + side) % 4]
    top = 0 if (index + side) % 4 == 0 else 10
    left = 3 + 17 * side
    box = (left * menu.PATCH, top * menu.PATCH, (left + width) * menu.PATCH, (top + width) * menu.PATCH)
    sites = {r * menu.GRID + c for r in range(top, top + width) for c in range(left, left + width)}
    extra = additions(_FRAME, core, box, photo=index, seed=seed)
    return Coverage(reference=box, box_sites=len(sites), core=len(sites.intersection(core)),
                    targeted_sites=extra.targeted, random_sites=extra.random,
                    targeted=len(sites.intersection(extra.targeted)), random=len(sites.intersection(extra.random)),
                    small=len(sites) * menu.PATCH**2 < 9216, shortfall=extra.shortfall, saturated=extra.saturated)


def synthetic_photo(reader: Reader, index: int, *, fixture: Fixture = "positive", seed: int = 42) -> Photo:
    """One invented photo. Positive panels enumerate all 16 x 16 joint H masks."""
    _check_identity(reader, index, seed)
    menu.require(fixture in FIXTURES, "Unknown synthetic fixture")
    # Reverse the order for B43 without changing the geometry or seeded layouts.
    masks = divmod(index if reader == "B42" else 255 - index, 16)
    if fixture == "no_headroom":
        masks = tuple(15 if m & 1 else 0 for m in masks)
    elif fixture == "one_reader_failure" and reader == "B43":
        # A common successful layout whenever both requests can succeed.
        masks = (2 if masks[0] else 0, 6 if masks[1] else 0)

    layout, coverage = deepcopy(_geometry(index, seed))
    keys = _input_keys(reader, index, layout, coverage, fixture=fixture, seed=seed)
    observed: dict[str, Outcome] = {}

    def record(slot: str, side: int, hit: bool, invalid: bool, margin: float) -> Outcome:
        # Menu H is recorded first. Preserve every field on matching controls and
        # keep separate copies so corrupting one record cannot change its witness.
        key = keys[slot][side]
        if key not in observed:
            observed[key] = _outcome(key, hit, invalid, margin)
        return observed[key].copy()

    payloads: dict[str, list[Option]] = {p: [] for p in menu.PAYLOADS}
    for j in range(4):
        for p in menu.PAYLOADS:
            rows = []
            for side, mask in enumerate(masks):
                hit = bool(mask & (1 << j))
                score = (0, 1, 2, 2 + (index // 4) % 2)[(j + index + side) % 4]
                margin = 1. + score
                if p == "R":
                    hit = bool(mask & (1 << ((j + 1) % 4)))
                    margin = score * (-1., 0., 1., 1.5, 3.)[index % 5]
                elif p == "R4":
                    hit = hit and (index + j + side) % 3 != 0
                    margin = score / 2
                rows.append(record(f"{p}/{j}", side, hit, (index + j + side) % 5 == 0, margin))
            payloads[p].append(Option(option=j, recipients=rows))

    controls = {"mismatched": [record("mismatched", side, False, index % 5 == 0, -1.) for side in range(2)]}
    for name in ("targeted", "random"):
        controls[name] = [record(name, side, c["core"] + c[name] > 0, index % 7 == 0, float(c[name]))
                          for side, c in enumerate(coverage)]
    return Photo(fixture=fixture, reader=reader, index=index, seed=seed, menu=layout,
                 answer_lengths=[9, 9 + index % 2],
                 payloads=payloads, controls=controls, coverage=coverage)


def _photo_effects(photo: Photo) -> dict[str, float]:
    payloads = photo["payloads"]
    a, b = (set(entry["h_winners"]) for entry in menu.fixed_h_choices(payloads))
    separate = (bool(a) + bool(b)) / 2
    default = payloads["H"][menu.OPTIONS.index("default")]["recipients"]
    random = payloads["H"][menu.OPTIONS.index("random")]["recipients"]
    controls = photo["controls"]
    return dict(
        separate_minus_default=separate - fmean(r["correct"] for r in default),
        separate_minus_random=separate - fmean(r["correct"] for r in random),
        separate_minus_shared=.5 if a and b and a.isdisjoint(b) else 0.,
        image_margin_nats=fmean(r["margin_nats"] - w["margin_nats"]
                                for r, w in zip(default, controls["mismatched"], strict=True)),
        targeted_minus_random=fmean(t["correct"] - r["correct"]
                                    for t, r in zip(controls["targeted"], controls["random"], strict=True)),
    )


def _g(options: list[Option], a: int, b: int) -> float:
    left, right = options[a]["recipients"], options[b]["recipients"]
    return ((left[0]["margin_nats"] - right[0]["margin_nats"])
            - (left[1]["margin_nats"] - right[1]["margin_nats"])) / 2


def _contrast(photos: list[Photo], a: int, b: int) -> dict:
    values = {p: [_g(photo["payloads"][p], a, b) for photo in photos] for p in menu.PAYLOADS}
    result = dict(n=len(photos), mean_g_nats={p: fmean(v) for p, v in values.items()})
    for name, scale in (("H_minus_R", 1.), ("H_minus_half_R", .5)):
        pairs = [(h, h - scale * r) for h, r in zip(values["H"], values["R"], strict=True)]
        result[name] = dict(mean_nats=fmean(y for _, y in pairs),
                            reversals=sum(x * y < 0 for x, y in pairs),
                            sign_changes=sum(x * y < 0 or (x == 0) != (y == 0) for x, y in pairs),
                            zero_before=sum(x == 0 for x, _ in pairs),
                            zero_after=sum(y == 0 for _, y in pairs))
    return result


def _diagnostics(photos: list[Photo]) -> dict:
    counts = Counter()
    for photo in photos:
        counts["unequal_answer_lengths"] += len(set(photo["answer_lengths"])) != 1
        for side, coverage in enumerate(photo["coverage"]):
            counts["small_targets"] += coverage["small"]
            counts["saturated"] += coverage["saturated"]
            counts["shortfalls"] += coverage["shortfall"] > 0
            counts["missing_covered_sites"] += coverage["shortfall"]
            for name in ("core", "targeted", "random"):
                counts[name + "_covered_sites"] += coverage[name]
            h = [opt["recipients"][side]["identity"] for opt in photo["payloads"]["H"]]
            targeted, random = (photo["controls"][name][side]["identity"] for name in ("targeted", "random"))
            counts["targeted_matches_H"] += targeted in h
            counts["random_matches_H"] += random in h
            counts["targeted_matches_random"] += targeted == random
            counts["saturated_matches_default"] += coverage["saturated"] and targeted == h[0]
            best, hits = {}, {}
            for p, options in photo["payloads"].items():
                rows = [opt["recipients"][side] for opt in options]
                hits[p] = {j for j, row in enumerate(rows) if row["correct"]}
                counts[p + "_tied_successes"] += len(hits[p]) > 1
                counts[p + "_all_failed"] += not hits[p]
                counts[p + "_invalid_boxes"] += sum(not r["valid"] for r in rows)
                peak = max(r["margin_nats"] for r in rows)
                best[p] = {j for j, r in enumerate(rows) if r["margin_nats"] == peak}
                counts[p + "_tied_margins"] += len(best[p]) > 1
            counts["H_R_best_margin_set_changes"] += best["H"] != best["R"]
            counts["H_R_disjoint_best_margins"] += best["H"].isdisjoint(best["R"])
            counts["H_R_success_set_changes"] += hits["H"] != hits["R"]
            counts["H_to_R_gains"] += len(hits["R"] - hits["H"])
            counts["H_to_R_losses"] += len(hits["H"] - hits["R"])
    return dict(counts)


def _aggregate(photos: list[Photo]) -> dict:
    summary = menu.public_summary(photos)
    summary["controls"] = {}
    for p, totals in summary["payloads"].items():
        totals["mean_margin_nats"] = [
            fmean(row["margin_nats"] for photo in photos for row in photo["payloads"][p][j]["recipients"])
            for j in range(4)]
    for name in photos[0]["controls"]:
        rows = [row for photo in photos for row in photo["controls"][name]]
        summary["controls"][name] = dict(n=len(rows), correct=sum(r["correct"] for r in rows),
                                         valid=sum(r["valid"] for r in rows),
                                         mean_margin_nats=fmean(r["margin_nats"] for r in rows))
    return summary


def _reader(reader: Reader, fixture: Fixture, seed: int, draws: int) -> dict:
    photos = [synthetic_photo(reader, i, fixture=fixture, seed=seed) for i in range(PHOTOS)]
    for i, photo in enumerate(photos):
        validate_photo(photo, reader=reader, index=i, seed=seed, fixture=fixture)
    summary = _aggregate(photos)
    summary["diagnostics"] = _diagnostics(photos)
    summary["option_contrasts"] = {f"{a}-{b}": _contrast(photos, a, b) for a, b in PAIRS}
    effects = [_photo_effects(photo) for photo in photos]
    bounds = {}
    for name, threshold in LIMITS.items():
        values = [row[name] for row in effects]
        unit = "whole_photo"
        if name == "image_margin_nats":
            # Each recipient uses the other image in its (i, i ^ 1) donor pair.
            # _photo_effects already averages the two expressions per image.
            menu.require(len(values) % 2 == 0, "Incomplete reciprocal pair")
            values = [fmean(pair) for pair in zip(values[::2], values[1::2], strict=True)]
            unit = "reciprocal_block"
        stats = paired_summary(values, draws=draws, seed=seed)
        bounds[name] = dict(**stats, unit=unit, threshold=threshold, passed=stats["lower95"] > threshold)
    h = summary["payloads"]["H"]
    conflicts = h["disjoint_photos"]
    menu.require(h["separate_hits"] - h["shared_hits"] == conflicts
                 and bounds["separate_minus_shared"]["mean"] == .5 * conflicts / PHOTOS,
                 "Shared oracle differs from #75")
    # Only zero-conflict bootstrap draws can put mass at the shared threshold.
    p_zero = (1 - conflicts / PHOTOS) ** PHOTOS
    summary["shared_sensitivity"] = dict(zero_draw_probability=p_zero,
                                          monte_carlo_se=(p_zero * (1 - p_zero) / draws) ** .5)
    # Expected workload only. No reader calls or extra passes for the shared oracle.
    def workload(payloads: tuple[str, ...]) -> dict[str, int]:
        encodes = sum(len(photo["payloads"][p]) for photo in photos for p in payloads)
        return dict(sparse_encodes=encodes, string_scores=4 * encodes, scalar_generations=2 * encodes)

    summary["workload_before_controls"] = workload(menu.PAYLOADS)
    summary["workload_breakdown"] = dict(base_H_R=workload(("H", "R")), diagnostic_R4=workload(("R4",)))
    summary["bounds"] = bounds
    summary["synthetic_pass"] = all(row["passed"] for row in bounds.values())
    return summary


def evaluate_synthetic(*, fixture: Fixture = "positive", seed: int = 42, draws: int = 20_000) -> dict:
    """Report aggregate regression results in native units, with no external input path."""
    readers = {r: _reader(r, fixture, seed, draws) for r in READERS}
    return dict(source="synthetic", synthetic=True, fixture=fixture, issue=76, released=False,
                interpretation="Synthetic regression only. No scientific gate decision.",
                mismatched_image="Reciprocal synthetic donor pixels and prefix at the recipient default sites.",
                scientific_gate_decision=None, reader_calls=0, provider_calls=0, training_updates=0,
                real_photos=0, seed=seed, draws=draws, unit="see_per_effect_units", readers=readers,
                synthetic_pass=all(r["synthetic_pass"] for r in readers.values()))
