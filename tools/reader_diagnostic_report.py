"""Validate private PR #140 reader receipts and export only full-arm aggregates.

Run from the measurement checkout. Pass eight completed private rank JSONLs
to --inputs and their matching JSON files to --sidecars in the same order.
The manifest directory contains the pinned audit.json and engineering.jsonl.
Verification uses source files and metadata only. No pixel or model access.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from textaware.refcoco import Frame, digest, iou, load_manifest
from tools.diagnose_qwen4b import AUDIT, MANIFEST

SEEDS = (42, 43)
ARMS = "ABCDEFGH"
DISPLAY = {
    "A": "A   Native K72", "E": "E   Random +4", "F": "F   Assisted +4",
    "G": "G   Preview", "H": "H   Bypass", "matched_A": "A   Matched",
    "B": "B   Donor pixels", "C": "C   Donor prefix", "D": "D   Donor both",
}
DONOR = "BCD"
FIELDS = frozenset("seed photo expr arm donor valid correct iou prediction margin latency_ms".split())
METRICS = ("valid_pct", "accuracy_pct", "iou_pct", "margin_nats", "latency_ms")
DIFFERENCES = tuple(name.replace("_pct", "_pp") for name in METRICS)
CONTRASTS = {
    "A-G": ("A", "G"),
    "A-H": ("A", "H"),
    "F-E": ("F", "E"),
    "A-B": ("A", "B"),
    "A-C": ("A", "C"),
    "A-B-C+D": ("AD", "BC"),
}
DRAWS = 10_000
BOOT_SEED = 42


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Panel:
    sizes: tuple[int, ...]
    blocks: tuple[tuple[int, int], ...]
    foils: dict[tuple[int, int], int]
    recorded: int
    disjoint: int
    multiple: bool
    # The runner commits every partner in recorded order, even when only the first is scored.
    foil_options: tuple[dict[int, list[int]], ...] = ()

    @property
    def donors(self):
        return {p: q for a, b in self.blocks for p, q in ((a, b), (b, a))}


def panel_from_rows(rows):
    """Use manifest positions, never COCO numbers, for both pairing and lookup."""
    layouts = defaultdict(list)
    foils = {}
    options = []
    recorded = disjoint = 0
    multiple = False
    sizes = []
    for photo, row in enumerate(rows):
        layouts[Frame(*row["size"]).layout].append(photo)
        refs = row["expressions"]
        require(bool(refs), "empty photograph")
        sizes.append(len(refs))
        options.append({})
        seen = set()
        for i, j in row["pairs"]:
            require(all(type(k) is int and 0 <= k < len(refs) for k in (i, j)) and i != j,
                    "invalid expression pair")
            pair = tuple(sorted((i, j)))
            require(pair not in seen, "repeated expression pair")
            seen.add(pair)
            recorded += 1
            if iou(refs[i]["box"], refs[j]["box"]) != 0:
                continue
            disjoint += 1
            for a, b in ((i, j), (j, i)):
                # Only the first recorded disjoint partner defines this score.
                multiple |= (photo, a) in foils
                foils.setdefault((photo, a), b)
                options[photo].setdefault(a, []).append(b)
    blocks = sorted((a, b) for group in layouts.values()
                    for a, b in zip(group[::2], group[1::2]))
    return Panel(tuple(sizes), tuple(blocks), foils, recorded, disjoint, multiple, tuple(options))


def authenticated_panel(root):
    require(digest(root / "audit.json") == AUDIT and digest(root / "engineering.jsonl") == MANIFEST,
            "engineering input digest mismatch")
    rows = load_manifest(root, "engineering")
    panel = panel_from_rows(rows)
    require(len(rows) == len({r["image_id"] for r in rows}) == 32
            and all(r["split"] == "engineering" for r in rows)
            and sum(panel.sizes) == 205 and panel.recorded == 85 and panel.disjoint == 34,
            "engineering population mismatch")
    return panel


def _finite(value):
    return type(value) is float and math.isfinite(value)


def check_record(row):
    """Validate the wire schema before any private record is written or counted."""
    require(type(row) is dict and row.keys() == FIELDS, "unexpected receipt fields")
    require(type(row["seed"]) is int and row["seed"] in SEEDS and
            all(type(row[k]) is int and row[k] >= 0 for k in ("photo", "expr")),
            "invalid receipt indices")
    a = row["arm"]
    require(isinstance(a, str) and len(a) == 1 and a in ARMS, "invalid arm")
    donor = row["donor"]
    require((type(donor) is int and donor >= 0 and donor != row["photo"])
            if a in DONOR else donor is None, "invalid donor field")
    require(type(row["valid"]) is bool and type(row["correct"]) is bool,
            "expected boolean outcomes")
    overlap = row["iou"]
    require(_finite(overlap) and 0 <= overlap <= 1 and (row["valid"] or overlap == 0)
            and row["correct"] == (overlap >= 0.5), "inconsistent validity, IoU or hit")
    require(row["margin"] is None or _finite(row["margin"]), "invalid margin")
    require(_finite(row["latency_ms"]) and row["latency_ms"] > 0, "invalid decode latency")
    require(isinstance(row["prediction"], str) and re.fullmatch(r"[0-9a-f]{64}", row["prediction"]),
            "expected a lowercase SHA-256 suffix digest")


def write_receipt(path, rows):
    """Commit a complete private rank receipt atomically. Never overwrite a rank."""
    path = Path(path)
    require(path.suffix == ".jsonl", "expected a JSONL destination")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            for row in rows:
                check_record(row)
                stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
            require(stream.tell() > 0, "empty receipt")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def _records(path):
    require(path.suffix == ".jsonl" and stat.S_ISREG(path.lstat().st_mode),
            "expected a final regular JSONL receipt")
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        require(before.st_size > 0, "empty receipt")
        for line in source:
            require(line.endswith(b"\n"), "unterminated receipt")
            try:
                row = json.loads(line.decode("utf-8"), object_pairs_hook=_unique)
                check_record(row)
            except (ValueError, OverflowError, RecursionError):
                raise ValueError("malformed private receipt row") from None
            yield row
        after = path.lstat()
        require(os.path.samestat(before, after) and before.st_size == after.st_size
                and before.st_mtime_ns == after.st_mtime_ns, "receipt changed during read")


def _commitment(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode()).hexdigest()


def _measurement_pins(panel):
    """Rebuild expected private identities from the checkout and authenticated manifest."""
    from tools import reader_diagnostic as runner

    require(runner.geometry.AUDIT == AUDIT and runner.geometry.MANIFEST == MANIFEST
            and runner.fb.WORLD == 4 and runner.fb.STEPS == 128, "runner fixture or topology drift")
    source = runner.fb.source_digest()
    diagnostic = digest(Path(runner.__file__))
    geometry = digest(Path(runner.geometry.__file__))
    mapping = panel.donors
    donors = [mapping.get(p) for p in range(len(panel.sizes))]
    foils = panel.foil_options
    multiple = sum(len(v) > 1 for photo in foils for v in photo.values())
    pins = {}
    for rank in range(4):
        local = list(range(rank, len(panel.sizes), 4))
        tasks = [(p, list(range(panel.sizes[p]))) for p in local]
        paired = [p for p in local if p in mapping]
        first = next((p for p in paired if foils[p]), (paired or local)[0])
        plan = _commitment([tasks, donors, foils])
        for seed in SEEDS:
            pins[seed, rank] = dict(
                terminal=runner.TERMINAL[seed], selector=runner.SELECTORS[seed],
                recipe=_commitment(runner.fb.policy(seed)), source=source,
                diagnostic=diagnostic, geometry=geometry, plan=plan, multiple_foils=multiple,
                representative=[first, min(foils[first], default=0)],
            )
    return pins


def _sidecar(path, batch, panel, pins=None):
    """Verify the runner's completed photo commits. Keep all timing and gates private."""
    try:
        require(path.suffix == ".json" and stat.S_ISREG(path.lstat().st_mode), "invalid sidecar")
        sidecar = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        info = sidecar["identity"]
        rank, seed = info["rank"], info["seed"]
        require(sidecar["complete"] is True and info["schema"] == "engineering-reader-diagnostic-v1"
                and info["engineering"] == MANIFEST and info["mode"] == "measure"
                and info["world"] == 4 and type(rank) is int and 0 <= rank < 4
                and type(seed) is int and seed in SEEDS and info["terminal"]["start"] == 128
                and info["selector_updates"] == info["reader_updates"] == 0
                and info["scientific_release"] is False
                and info["directed_margins"] == len(panel.foils)
                and info["donor_photos"] == len(panel.donors), "wrong run identity")
        if pins is not None:
            expected = pins[seed, rank]
            require(_commitment({k: info[k] for k in expected}) == _commitment(expected),
                    "unbound reader or rank plan")
            gates = info["gates"]
            require(type(gates) is dict and len(gates) == 18
                    and all(type(v) in (float, int) and math.isfinite(v) for v in gates.values()),
                    "invalid gate readback")
        offset = 0
        for entry, p in zip(sidecar["photos"], range(rank, len(panel.sizes), 4), strict=True):
            n = panel.sizes[p] * (8 if p in panel.donors else 5)
            rows = batch[offset:offset + n]
            require(entry["photo"] == p and entry["n"] == n and len(rows) == n
                    and all(r["seed"] == seed and r["photo"] == p for r in rows),
                    "wrong rank ownership")
            if pins is not None:
                arms = ARMS if p in panel.donors else "AEFGH"
                require([(r["expr"], r["arm"]) for r in rows] ==
                        [(j, arm) for j in range(panel.sizes[p]) for arm in arms], "rank plan order")
            require(entry["digest"] == _commitment(rows), "altered photo receipt")
            offset += n
        require(offset == len(batch), "incomplete rank")
        code = tuple(info[k] for k in ("source", "geometry", "diagnostic"))
        reader = tuple(info[k] for k in ("terminal", "selector", "recipe", "gates"))
        return (seed, rank), code, reader
    except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
        raise ValueError("private sidecar failed verification") from None


def read_receipts(paths, panel, sidecars=None, *, pins=None):
    """Validate records. Only synthetic callers may omit the CLI's sidecars and pins."""
    require(pins is None or sidecars is not None, "missing private sidecars")
    donors = panel.donors
    expected = {
        (seed, p, e, arm)
        for seed in SEEDS for p, n in enumerate(panel.sizes) for e in range(n)
        for arm in ARMS if arm not in DONOR or p in donors
    }
    records, validity, overlaps = {}, {}, {}
    if sidecars is not None:
        require(len(sidecars) == len(paths) == 4 * len(SEEDS), "need four rank files per seed")
    ranks, readers, sources = set(), {}, None
    for index, path in enumerate(paths):
        batch = []
        for row in _records(Path(path)):
            p, e, a = row["photo"], row["expr"], row["arm"]
            key = row["seed"], p, e, a
            require(key in expected, "unexpected or duplicate receipt key")
            expected.remove(key)
            require(row["donor"] == (donors[p] if a in DONOR else None), "donor mismatch")
            require((row["margin"] is not None) == ((p, e) in panel.foils), "margin coverage mismatch")
            h = row["prediction"]
            require(validity.setdefault((p, h), row["valid"]) == row["valid"]
                    and overlaps.setdefault((p, e, h), row["iou"]) == row["iou"],
                    "same suffix has inconsistent outcomes")
            records[key] = row
            batch.append(row)
        if sidecars is not None:
            rank, code, reader = _sidecar(Path(sidecars[index]), batch, panel, pins)
            require(rank not in ranks and (sources is None or sources == code)
                    and readers.setdefault(rank[0], reader) == reader, "rank or reader drift")
            sources = code
            ranks.add(rank)
    require(not expected, "missing expected receipt rows")
    return records


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def _weights(values):
    """Return photo-level numerators and denominators for both estimands.

    Each metric has its own denominator. Missing margins never turn into zeros.
    """
    n = np.isfinite(values).sum(axis=1)
    total = np.nansum(values, axis=1)
    return {
        "expression_mean": (total, n),
        "photo_mean": (np.divide(total, np.maximum(n, 1)), (n > 0).astype(int)),
    }


def _means(values):
    result = {}
    for name, (total, n) in _weights(values).items():
        means = _ratio(total.sum(0), n.sum(0))
        result[name] = {k: None if np.isnan(v) else float(v) for k, v in zip(METRICS, means)}
    return result


def _pct(num, den):
    return 100 * num / den if den else None


def _arm(seed, arm, panel, records, *, matched_only=False):
    """A dense cube keeps expression positions identical across all interventions."""
    values = np.full((len(panel.sizes), max(panel.sizes), len(METRICS)), np.nan)
    frequencies = Counter()
    identical = comparisons = same_a = same_foil = valid = correct = 0
    donors = panel.donors
    for p, size in enumerate(panel.sizes):
        if (matched_only or arm in DONOR) and p not in donors:
            continue
        local = Counter()
        for e in range(size):
            row = records[seed, p, e, arm]
            valid += row["valid"]
            correct += row["correct"]
            values[p, e] = (100 * row["valid"], 100 * row["correct"], 100 * row["iou"],
                            row["margin"], row["latency_ms"])
            suffix = row["prediction"]
            same_a += suffix == records[seed, p, e, "A"]["prediction"]
            foil = panel.foils.get((p, e))
            if foil is not None:
                same_foil += suffix == records[seed, p, foil, arm]["prediction"]
            local[suffix] += 1
        frequencies.update(local)
        comparisons += math.comb(size, 2)
        identical += sum(math.comb(v, 2) for v in local.values())
    n = frequencies.total()
    if not n:
        return values, None
    latency = values[:, :, -1]
    margin = np.isfinite(values[:, :, 3])
    p50, p95 = np.quantile(latency[np.isfinite(latency)], [0.5, 0.95], method="linear")
    return values, dict(
        photos=int(np.isfinite(latency).any(1).sum()), expressions=n,
        valid=valid, invalid=n - valid, correct=correct,
        margin_expressions=int(margin.sum()), margin_photos=int(margin.any(1).sum()),
        **_means(values),
        latency_ms=dict(p50=float(p50), p95=float(p95)),
        repetition=dict(distinct_suffixes=len(frequencies),
                        duplicate_excess_pct=_pct(n - len(frequencies), n),
                        same_as_A_pct=_pct(same_a, n),
                        same_as_foil_pct=_pct(same_foil, int(margin.sum())),
                        within_photo_pairs=comparisons,
                        identical_within_photo_pct=_pct(identical, comparisons)),
    )


def _draws(rng, units):
    """Shared multiplicities, preserving both seeds, all arms and every expression."""
    if not units:
        return np.empty((DRAWS, 0), dtype=int)
    ids = rng.integers(units, size=(DRAWS, units))
    ids += np.arange(DRAWS)[:, None] * units
    return np.bincount(ids.ravel(), minlength=ids.size).reshape(ids.shape)


def _intervals(num, den, groups, draws):
    # Sum both members before the draw. Each eligible photo has equal weight in
    # photo_mean, even when only one member has an eligible disjoint foil.
    sums = num[groups].sum(axis=1)
    counts = den[groups].sum(axis=1)
    point = _ratio(sums.sum(0), counts.sum(0))
    samples = _ratio(draws @ sums, draws @ counts)
    result = {}
    for j, metric in enumerate(DIFFERENCES):
        units = int(np.count_nonzero(counts[:, j]))
        if not units:
            result[metric] = None
            continue
        defined = samples[:, j][np.isfinite(samples[:, j])]
        limits = None
        if units >= 2 and len(defined):
            limits = np.quantile(defined, [0.025, 0.975], method="linear").tolist()
        result[metric] = dict(estimate=float(point[j]), ci95=limits, contributing_units=units,
                              defined_draws=len(defined))
    return result


def _effect(cubes, plus, minus, groups, draws):
    delta = sum(cubes[a] for a in plus) - sum(cubes[a] for a in minus)
    included = np.isfinite(delta[:, :, 0])
    require(np.array_equal(np.flatnonzero(included.any(axis=1)), np.sort(groups.ravel())),
            "unpaired contrast denominator")
    return dict(
        unit="reciprocal_block" if groups.shape[1] == 2 else "photo",
        units=len(groups), photos=groups.size, expressions=int(included.sum()),
        margin_expressions=int(np.isfinite(delta[:, :, 3]).sum()),
        **{name: _intervals(num, den, groups, draws)
           for name, (num, den) in _weights(delta).items()},
    )


def summarize(panel, records):
    """Aggregate validated private rows. Never serialize the keyed receipts."""
    photos = np.arange(len(panel.sizes))[:, None]
    blocks = np.asarray(panel.blocks, dtype=int).reshape(-1, 2)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    samples = {False: (photos, _draws(rng, len(photos))), True: (blocks, _draws(rng, len(blocks)))}
    matched = sum(panel.sizes[p] for p in panel.donors)
    per_seed = 5 * sum(panel.sizes) + 3 * matched
    require(len(records) == len(SEEDS) * per_seed, "wrong total denominator")
    readers = {}
    for seed in SEEDS:
        cubes, arms = {}, {}
        for arm in ARMS:
            cubes[arm], arms[arm] = _arm(seed, arm, panel, records)
        _, matched_a = _arm(seed, "A", panel, records, matched_only=True)
        effects = {}
        for name, (plus, minus) in CONTRASTS.items():
            matched_only = any(a in DONOR for a in plus + minus)
            effects[name] = _effect(cubes, plus, minus, *samples[matched_only])
        readers[str(seed)] = dict(arms=arms, matched_A=matched_a, effects=effects)
    return dict(
        schema="reader-diagnostic-v1", scope="RefCOCO UNC engineering only",
        panel=dict(photos=len(panel.sizes), expressions=sum(panel.sizes),
                   donor_blocks=len(blocks), matched_photos=blocks.size,
                   unmatched_photos=len(panel.sizes) - blocks.size,
                   unmatched_expressions=sum(panel.sizes) - matched,
                   matched_expressions=matched, recorded_pairs=panel.recorded,
                   disjoint_pairs=panel.disjoint, margin_expressions=len(panel.foils),
                   multiple_foils=panel.multiple, expected_rows_per_seed=per_seed),
        bootstrap=dict(draws=DRAWS, seed=BOOT_SEED, generator="PCG64", confidence=0.95,
                       method="paired percentile, linear interpolation, descriptive only"),
        definitions=dict(
            arms="B, C, D and matched_A use identical matched photos. Empty arms are null.",
            interventions=dict(A="native K72", B="donor pixels", C="donor prefix",
                               D="donor pixels and prefix", E="K68 plus four random sites",
                               F="K68 plus four reference-assisted sites", G="upscaled preview",
                               H="both inserted residuals bypassed, marker retained"),
            primary_weighting="photo_mean",
            accuracy="IoU >= 0.50. Invalid outputs are misses with zero IoU.",
            units="Validity, accuracy and mean IoU are percentages. Differences use percentage points.",
            margin="Reference minus first recorded disjoint foil log likelihood, in nats.",
            latency="Synchronized batch-one decode only, milliseconds. Percentiles weight expressions.",
            repetition="All suffixes including invalids. Duplicate excess is (N - distinct) / N. "
                       "Within-photo comparisons use all unordered pairs of distinct expressions. "
                       "Foil matches compare each margin-eligible request with its disjoint partner.",
            weighting="Expression means weight each request equally. Photo means weight each "
                      "eligible photo equally. Averages and paired contrasts use the same rule.",
            resampling="Shared draws within each family. Ratios use resampled denominators. "
                       "Omit undefined draws only for that metric. No interval below two units.",
        ),
        readers=readers, training_updates=0, scientific_release=False,
    )


INK, MUTED, GRID = "#122D43", "#405D6C", "#D8E3E8"
COLORS = ("#116F87", "#B44726")
LIGHT = ("#A4D7DF", "#F3C1AB")


def _sheet(number, title, subtitle, note):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13.5, 7.4), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.05, .933, "REFCOCO UNC    /    READER DIAGNOSTICS", fontsize=10, weight="bold",
             color=COLORS[0])
    fig.text(.95, .933, f"ENGINEERING ONLY     {number:02} / 04", ha="right", color=MUTED, fontsize=10)
    fig.text(.05, .85, title, fontsize=23, weight="bold", color=INK)
    fig.text(.05, .795, subtitle, fontsize=12, color=MUTED)
    fig.text(.05, .047, note, color=MUTED, fontsize=10)
    return fig


def _axis(fig, left, width, labels, limits):
    from matplotlib.ticker import MaxNLocator

    ax = fig.add_axes((left, .165, width, .527))
    ax.set_xlim(*limits)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=11, weight="bold")
    ax.tick_params(axis="y", colors=INK, length=0, pad=12)
    ax.tick_params(axis="x", colors=MUTED, length=0, pad=8, labelsize=9)
    ticks = MaxNLocator(nbins=5, min_n_ticks=3).tick_values(*limits)
    ax.set_xticks([t for t in ticks if limits[0] <= t <= limits[1]])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    for i in range(0, len(labels), 2):
        ax.axhspan(i - .5, i + .5, color="#F3F7F9", zorder=-2)
    ax.grid(axis="x", color=GRID, lw=.7)
    ax.axvline(0, color="#879CA6", lw=1.1, zorder=1)
    return ax


def _arm_chart(report, kind):
    panel = report["panel"]
    counts = (f"Top five rows cover {panel['expressions']} expressions on {panel['photos']} photos. "
              f"The last four share {panel['matched_expressions']} expressions on "
              f"{panel['matched_photos']} matched photos.")
    readers = [dict(r["arms"], matched_A=r["matched_A"]) for r in
               (report["readers"][str(seed)] for seed in SEEDS)]
    if kind == "validity_accuracy":
        fig = _sheet(1, "Box validity and localization", counts,
                     "Light bars show valid boxes. Dark bars show IoU ≥ 0.50. "
                     "Equal photo weights. Invalid predictions count as misses.")
        header, limits = "Valid / correct (%)", (0, 100)
    elif kind == "margin":
        fig = _sheet(2, "Reference versus foil preference",
                     "Reference minus foil log likelihood in nats, averaged within each eligible photo first. Positive values favor the reference.",
                     f"{panel['disjoint_pairs']} recorded disjoint pairs, both directions. "
                     "The last four rows use matched photos. A dash indicates no eligible scores.")
        extent = max((abs(r["photo_mean"]["margin_nats"] or 0)
                      for seed in readers for r in seed.values() if r), default=0) or 1
        header, limits = "Nats   /   scores", (-1.1 * extent, 1.1 * extent)
    else:
        fig = _sheet(4, "Batch-one decode latency", counts,
                     "Filled dots mark the median and open circles the 95th percentile. "
                     "Synchronized decoding only. No end-to-end timing is implied.")
        maximum = max(r["latency_ms"]["p95"] for seed in readers for r in seed.values() if r)
        header, limits = "p50 / p95 (ms)", (0, 1.06 * maximum)
    for j, reader in enumerate(readers):
        color = COLORS[j]
        ax = _axis(fig, .168 + .428 * j, .283,
                   list(DISPLAY.values()) if j == 0 else [""] * len(DISPLAY), limits)
        ax.axhline(4.5, color="#98ABB4", lw=1.2)
        ax.text(0, 1.05, f"Reader B{SEEDS[j]}", transform=ax.transAxes, fontsize=13,
                weight="bold", color=color)
        ax.text(1.27, 1.05, header, transform=ax.transAxes, fontsize=10, ha="right", color=MUTED)
        for i, arm in enumerate(DISPLAY):
            r = reader[arm]
            label = "—"
            if r:
                means = r["photo_mean"]
                if kind == "validity_accuracy":
                    v, a = means["valid_pct"], means["accuracy_pct"]
                    ax.barh(i, v, height=.58, color=LIGHT[j])
                    ax.barh(i, a, height=.32, color=color)
                    label = f"{v:.1f} / {a:.1f}"
                elif kind == "margin":
                    v = means["margin_nats"]
                    if v is not None:
                        ax.plot([0, v], [i, i], color=color, lw=3)
                        ax.plot(v, i, "o", color=color, ms=7)
                        label = f"{v:+.2f} / {r['margin_expressions']}"
                else:
                    p, q = r["latency_ms"]["p50"], r["latency_ms"]["p95"]
                    ax.plot([p, q], [i, i], lw=2, color=color)
                    ax.plot(q, i, "o", ms=8, mfc="white", mec=color, mew=1.8)
                    ax.plot(p, i, "o", ms=6, color=color)
                    label = f"{p:.1f} / {q:.1f}"
            ax.text(1.27, i, label, transform=ax.get_yaxis_transform(), ha="right",
                    va="center", color=INK, fontsize=10)
    return fig


def _effect_chart(report):
    panel = report["panel"]
    fig = _sheet(3, "Paired effects across the two readers",
                 "Equal weight per eligible photo. Bars show descriptive 95% intervals from "
                 "10,000 paired draws. Rate differences are in percentage points.",
                 f"First three contrasts resample {panel['photos']} photos. Last three resample "
                 f"{panel['donor_blocks']} intact donor blocks. A dash indicates an empty comparison.")
    for j, seed in enumerate(SEEDS):
        fig.text(.05 + j * .12, .723, f"{'●' if j == 0 else '◆'}   B{seed}",
                 fontsize=11, color=COLORS[j], weight="bold")
    labels = [s.replace("-", " − ").replace("+", " + ") for s in CONTRASTS]
    for k, (metric, title) in enumerate((("valid_pp", "Validity (pp)"),
                                        ("accuracy_pp", "Accuracy (pp)"),
                                        ("margin_nats", "Margin (nats)"))):
        series = [[report["readers"][str(seed)]["effects"][name]["photo_mean"][metric]
                   for name in CONTRASTS] for seed in SEEDS]
        bound = max((abs(z) for row in series for r in row if r
                     for z in (r["ci95"] or []) + [r["estimate"]]), default=0) or 1
        ax = _axis(fig, .158 + k * .274, .245, labels if not k else [""] * len(labels),
                   (-1.1 * bound, 1.1 * bound))
        ax.text(.5, 1.055, title, ha="center", fontsize=11, weight="bold",
                color=INK, transform=ax.transAxes)
        ax.axhline(2.5, color="#A8B9C1", lw=1.2)
        for j, row in enumerate(series):
            for i, r in enumerate(row):
                y = i + (-.15 if j == 0 else .15)
                if not r:
                    ax.text(0, y, "—", ha="center", va="center", color=COLORS[j])
                    continue
                if r["ci95"] is not None:
                    ax.plot(r["ci95"], [y, y], color=COLORS[j], lw=1.8,
                            marker="|", ms=7, mew=1.4)
                ax.plot(r["estimate"], y, marker=("o", "D")[j], color=COLORS[j], ms=6)
    return fig


def export(report, output):
    """Only receive the de-identified aggregate. Publish all files together."""
    output = Path(output)
    require(not output.exists() and not output.is_symlink(), "need a fresh report directory")
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)
        (stage / "summary.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for kind in ("validity_accuracy", "margin", "effects", "latency"):
            fig = _effect_chart(report) if kind == "effects" else _arm_chart(report, kind)
            fig.savefig(stage / f"{kind}.png", dpi=180, metadata={"Software": "SoftWhere"})
            fig.clear()
        stage.rename(output)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--engineering", type=Path, required=True, help="pinned engineering directory")
    cli.add_argument("--inputs", type=Path, nargs="+", required=True, help="completed rank JSONL files")
    cli.add_argument("--sidecars", type=Path, nargs="+", required=True,
                     help="eight private completion JSONs in the same order as --inputs")
    cli.add_argument("--output", type=Path, required=True, help="fresh aggregate output directory")
    args = cli.parse_args(argv)
    panel = authenticated_panel(args.engineering)
    records = read_receipts(args.inputs, panel, args.sidecars, pins=_measurement_pins(panel))
    report = summarize(panel, records)
    report["sidecars_verified"] = True
    export(report, args.output)
    print("Verified both readers. Wrote summary.json and four aggregate figures.")


if __name__ == "__main__":
    main()
