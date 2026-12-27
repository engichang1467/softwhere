"""Exhaustive CPU-only hidden-bit audit for #78, independent of real data and fits.

Run from the repository root with lookwhere on PYTHONPATH:
    python -m tools.refcoco_hidden_detail --seed 42 --output personal/hidden/summary.json

The unit is a request and an assignment of all marker bits. Twins differ
only at the requested bit. Under an invariant observation on every miss,
each missed twin pair permits at most one correct answer. Thus accuracy is
at most (1 + hit rate) / 2. A blind extra slot can cover at most one of m
distinct markers for m uniform requests. These are finite enumerations.

Use the resize inside Selector.forward and Extractor.forward gather, with
a lossless synthetic patch embedding and a preview-only surrogate prefix.
Stop at the input of the transformer blocks. No learned model, pretrained
weights, readout fitting or claim about natural photographs is involved.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.transforms.functional import normalize, to_tensor

from lookwhere.modeling import Extractor, Selector
from textaware.refcoco import Frame, SIZE


PATCH, GRID, SMALL, K, WIDTH = 14, 37, 154, 72, 768
RGB = 3 * PATCH * PATCH
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
CUES = ((32, 32), (224, 32), (32, 224), (224, 224))
POLICIES = ("blind", "aware")
# Every control must trip its named invariant, not merely any error.
LEAKS = {"visible": "preview", "boundary": "outside", "padding": "padding",
         "normalization": "outside", "site_id": "ordered_ids", "prefix": "miss_input"}


@dataclass(frozen=True)
class Template:
    name: str
    frame: Frame
    # (row, column) in the letterboxed 37 x 37 lattice.
    positions: tuple[tuple[int, int], ...]


TEMPLATES = (
    Template("two-corners", Frame(518, 518), ((0, 36), (36, 0))),
    Template("two-landscape", Frame(518, 321), ((7, 0), (28, 36))),
    Template("two-portrait", Frame(319, 518), ((0, 8), (36, 28))),
    Template("four-corners", Frame(518, 518), ((0, 0), (36, 36), (11, 18), (28, 20))),
    Template("four-landscape", Frame(518, 321), ((8, 2), (26, 32), (16, 12), (20, 26))),
    Template("four-portrait", Frame(319, 518), ((2, 10), (31, 25), (14, 26), (24, 13))),
)
CONTROL = Template("leak-controls", Frame(518, 335), ((9, 8), (18, 22)))


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _json(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _hash(x):
    h = hashlib.sha256(_json([str(x.dtype), list(x.shape)]))
    h.update(x.detach().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def _equal(a, b):
    """Compare actual bytes, including signed zero, and check tensor identity metadata."""
    return (a.dtype == b.dtype and a.shape == b.shape and a.device == b.device
            and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def _slices(site):
    y, x = divmod(site, GRID)
    return slice(y*PATCH, (y+1)*PATCH), slice(x*PATCH, (x+1)*PATCH)


def _preview(image):
    """Tap the real FP32 selector input to patch_embed, before any learned operations."""
    _require(image.device.type == "cpu" and image.dtype == torch.float32
             and image.shape == (1, 3, SIZE, SIZE), "Expected a CPU FP32 518-square image")

    class Captured(Exception):
        pass

    def stop(value):
        raise Captured(value)

    selector = SimpleNamespace(img_size=SMALL, model=SimpleNamespace(patch_embed=stop))
    try:
        Selector.forward(selector, image, fp32_resize=True)
    except Captured as captured:
        result, = captured.args
        _require(result.shape == (1, 3, SMALL, SMALL) and result.dtype == torch.float32,
                 "Unexpected preview shape or type")
        return result
    raise RuntimeError("Missing selector boundary")


def _null_columns(site):
    # Source coordinate for output j is (j+1/2)*518/154-1/2 = (37*j+13)/11.
    # Avoid both taps, plus the previous tap at integer boundaries in case
    # floating-point rounding moves the interpolation center just to the left.
    touched = set()
    for j in range(SMALL):
        left, frac = divmod(37*j+13, 11)
        touched.update((left, left+1))
        if not frac:
            touched.add(left-1)
    start = (site % GRID)*PATCH
    keep = [i for i in range(start+1, start+PATCH-1) if i not in touched]
    _require(keep, "No interior null-space support")
    return keep


def _fixture(template, seed):
    frame = template.frame
    w, h, dx, dy = frame.layout
    _require((w, h) == (frame.width, frame.height), "Inject only at the 518 letterbox boundary")
    loc = template.positions
    _require(len(loc) in (2, 4) and all(type(y) is int and type(x) is int
             and dx <= PATCH*x and PATCH*(x+1) <= dx+w and dy <= PATCH*y and PATCH*(y+1) <= dy+h
             for y, x in loc), "Marker outside fully valid patch")
    _require(all(max(abs(y-v), abs(x-u)) >= 2 for i, (y, x) in enumerate(loc)
                 for v, u in loc[:i]), "Overlapping or adjacent markers")
    # Even/even sublattice for an independent, D2-compatible fixed core.
    pool = [GRID*y+x for y in range(0, GRID, 2) for x in range(0, GRID, 2)
            if dx <= PATCH*x and PATCH*(x+1) <= dx+w and dy <= PATCH*y and PATCH*(y+1) <= dy+h
            and all(max(abs(y-v), abs(x-u)) >= 2 for v, u in loc)]
    _require(len(pool) >= K, "Insufficient common core and control site")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    markers = [GRID*loc[j][0] + loc[j][1] for j in torch.randperm(len(loc), generator=rng).tolist()]
    chosen = [pool[j] for j in torch.randperm(len(pool), generator=rng)[:K].tolist()]
    core, spare = sorted(chosen[:-1]), chosen[-1]
    # Use real RGB letterboxing and normalization, with constant red on each cue.
    source = Image.new("RGB", (w, h), (128, 128, 128))
    draw = ImageDraw.Draw(source)
    for site, (green, blue) in zip(markers, CUES):
        y, x = _slices(site)
        draw.rectangle((x.start-dx, y.start-dy, x.stop-dx-1, y.stop-dy-1), (128, green, blue))
    canvas = Image.new("RGB", (SIZE, SIZE), (124, 116, 104))
    canvas.paste(source, (dx, dy))
    raw = to_tensor(canvas)
    _require(_equal(normalize(raw, MEAN, STD), frame.pixels(source)), "Frame normalization drift")
    padding = torch.ones((SIZE, SIZE), dtype=torch.bool)
    padding[dy:dy+h, dx:dx+w] = False
    return raw, padding, markers, core, spare


def _render(raw, markers, mask, fault=None):
    # Intervene in floating point after letterboxing. No codec or quantization.
    rgb = raw.clone()
    for j, site in enumerate(markers):
        y, x = _slices(site)
        delta = .125 if mask & (1 << j) else -.125
        cols = _null_columns(site)
        rgb[0, y.start+1:y.stop-1, cols] += delta
        if fault == "visible":
            rgb[0, y.start, x] += delta
            rgb[0, y.stop-1, x] += delta
            rgb[0, y.start+1:y.stop-1, x] += delta
        elif fault == "boundary":
            rgb[0, y.start, x.stop] += delta
        elif fault == "padding":
            rgb[0, 0, j] += delta
    _require(0 < rgb.min() and rgb.max() < 1, "Pixel clipping or invalid perturbation")
    image = normalize(rgb, MEAN, STD)
    if fault == "normalization":
        image[0] -= image[0].mean()
    return image.unsqueeze(0)


def _locate(preview, cue):
    """The query names a visible green/blue cue. Red carries the hidden bit."""
    color = torch.tensor(CUES[cue], dtype=torch.float32) / 255
    target = (color - torch.tensor(MEAN[1:])) / torch.tensor(STD[1:])
    coords = torch.nonzero((preview[0, 1:]-target[:, None, None]).abs().amax(0) < 1e-5)
    _require(len(coords), "Coarse cue not visible")
    sites = (37*coords+13) // (11*PATCH)
    _require(torch.equal(sites, sites[0].expand_as(sites)), "Ambiguous preview cue")
    return int(sites[0, 0]*GRID + sites[0, 1])


def _patches(image):
    """An injective fixed local projection. The last channels hold position."""
    pixels = F.pixel_unshuffle(image, PATCH).flatten(2).transpose(1, 2)
    return F.pad(pixels, (0, WIDTH-RGB))


class _Capture:
    """Run the actual dense embedding, gather, positional addition and prefix concat
    code in Extractor.forward. A pre-hook records the full [1,77,768] tensor
    before the identity block. No transformer or classifier is instantiated.
    """

    def __init__(self):
        positions = torch.zeros(1, GRID*GRID, WIDTH)
        positions[0, :, -1] = torch.arange(GRID*GRID)
        self.model = SimpleNamespace(patch_embed=_patches, pos_embed=positions,
                                     blocks=nn.Identity(), norm=nn.Identity())

    def __call__(self, image, prefix, ids):
        _require(ids.shape == (1, K) and ids.dtype == torch.long and 0 <= ids.min()
                 and ids.max() < GRID**2 and (ids[:, 1:] > ids[:, :-1]).all(), "Invalid ordered selection")
        seen = []
        with self.model.blocks.register_forward_pre_hook(lambda _m, x: seen.append(x[0])):
            Extractor.forward(self, image, prefix, ids, return_sparse=True)
        tokens, = seen
        _require(tokens.shape == (1, 5+K, WIDTH) and torch.isfinite(tokens).all()
                 and _equal(tokens[:, :5], prefix)
                 and torch.equal(tokens[:, 5:, -1], ids.float()), "Broken sparse input boundary")
        return tokens


def _oracle(tokens, target):
    """Recover the sign from the gathered red patch only. Guess zero on a miss."""
    slot = torch.nonzero(tokens[0, 5:, -1] == target).flatten()
    if not len(slot):
        return 0
    red = tokens[0, 5+int(slot.item()), :PATCH*PATCH]
    diff = float(red.mean()) - (128/255-MEAN[0])/STD[0]
    _require(abs(diff) > 1e-4, "Unreadable marker")
    return int(diff > 0)


def _layout(core, locations, query=None):
    """Only the aware selector gets a query. Neither selector can read an answer or pixels."""
    extra = locations[0 if query is None else query]
    return torch.tensor([sorted([*core, extra])], dtype=torch.long)


def _observe(image, target, request, locations, core, prefix, capture, policy):
    ids = _layout(core, locations, request if policy == "aware" else None)
    tokens = capture(image, prefix, ids)
    hit = target in ids[0].tolist()
    return ids, tokens, hit, _oracle(tokens, locations[request])


def _twins(template, fixture, request, mask, mode, capture):
    raw, padding, markers, core, spare = fixture
    source = normalize(raw, MEAN, STD).unsqueeze(0)
    target = markers[request]
    y, x = _slices(target)
    isolation = mode == "isolated"
    shared = _preview(source) if isolation else None
    views = []
    for bit in (0, 1):
        image = _render(raw, markers, mask | (bit << request), mode)
        if isolation:
            # A separate harness. Keep a common preview and inject only the
            # marker patches downstream. Never count these as resize passes.
            clean = source.clone()
            for site in markers:
                a, b = _slices(site)
                clean[:, :, a, b] = image[:, :, a, b]
            image = clean
        preview = shared if isolation else _preview(image)
        prefix = F.adaptive_avg_pool1d(preview.flatten(2), 5*WIDTH//3).reshape(1, 5, WIDTH)
        if mode == "prefix":
            prefix[0, 0, 0] += bit
        outside = image.clone()
        outside[:, :, y, x] = 0
        locations = [_locate(preview, cue) for cue in range(len(markers))]
        views.append((image, preview, prefix, outside, locations))
    (a, pa, fa, oa, la), (b, pb, fb, ob, lb) = views
    checks = dict(marker_varied=not _equal(a[:, :, y, x], b[:, :, y, x]),
                  outside=_equal(oa, ob), preview=_equal(pa, pb), prefix=_equal(fa, fb),
                  cue=la == lb == markers)
    if padding.any():
        checks["padding"] = all(_equal(im[:, :, padding], source[:, :, padding]) for im in (a, b))
    hashes = {k: [_hash(v) for v in vs] for k, vs in (
        ("preview", (pa, pb)), ("outside", (oa, ob)), ("prefix", (fa, fb)))}
    for policy in POLICIES:
        acts = []
        for bit, (im, _, prefix, _, loc) in enumerate(views):
            fixed_core = core[:-1]+[spare] if mode == "site_id" and bit else core
            acts.append(_observe(im, target, request, loc, fixed_core, prefix, capture, policy))
        (left, u, h0, ans0), (right, v, h1, ans1) = acts
        ok = dict(checks, ordered_ids=_equal(left, right), same_hit=h0 == h1)
        if h0 and h1:
            ok.update(readable=(ans0, ans1) == (0, 1), hit_input_changed=not _equal(u, v))
        elif not (h0 or h1):
            ok.update(miss_input=_equal(u, v), miss_answer=ans0 == ans1)
        yield dict(template=template.name, objects=len(markers), mode=mode, policy=policy,
                   request=request, other_bits=mask, hit=[h0, h1], answer=[ans0, ans1],
                   checks=ok, sha256=dict(hashes, ordered_ids=[_hash(left), _hash(right)],
                                          transformer_input=[_hash(u), _hash(v)]))


def _enumerate(template, seed, mode, capture):
    _require(mode in ("resize", "isolated", *LEAKS), "Unknown fixture mode")
    layout_seed = int.from_bytes(hashlib.sha256(_json([seed, template.name])).digest()[:8], "big")
    fixture = _fixture(template, layout_seed)
    raw, _, markers, core, spare = fixture
    m = len(markers)
    manifest = dict(name=template.name, frame=[template.frame.width, template.frame.height],
                    layout_seed=str(layout_seed), base_sha256=_hash(raw), markers=markers,
                    null_columns=[_null_columns(i) for i in markers], common_sites=core,
                    spare=spare, bit_patterns=1 << m, requests=m)
    observations = []
    for q in range(m):
        for mask in range(1 << m):
            if mask & (1 << q) == 0:
                observations.extend(_twins(template, fixture, q, mask, mode, capture))
    return manifest, observations


def _rates(rows, m, policy, templates):
    """Keep integer denominators for exact tests. Empty strata have no accuracy."""
    selected = [r for r in rows if r["objects"] == m and r["policy"] == policy]
    expected = {(t.name, q, bits) for t in templates if len(t.positions) == m
                for q in range(m) for bits in range(1 << m)}
    seen = set()
    by_template = {}
    hits = correct_hit = correct_miss = 0
    for r in selected:
        q = r["request"]
        for bit, (hit, answer) in enumerate(zip(r["hit"], r["answer"], strict=True)):
            seen.add((r["template"], q, r["other_bits"] | (bit << q)))
            hits += hit
            correct_hit += hit and answer == bit
            correct_miss += not hit and answer == bit
            # A policy must not depend on unqueried bits either. A blind
            # policy must also use exactly one ordered layout across queries.
            key = r["template"], q if policy == "aware" else None
            by_template.setdefault(key, set()).add(r["sha256"]["ordered_ids"][bit])
    n = len(expected)
    _require(n and n == 2*len(selected) and seen == expected, "Unbalanced twin census")
    misses = n-hits
    correct = correct_hit + correct_miss
    return dict(requests=n, hits=hits, misses=misses, correct=correct, hit_correct=correct_hit,
                miss_correct=correct_miss, hit_rate=hits/n, accuracy=correct/n,
                hit_accuracy=correct_hit/hits if hits else None,
                miss_accuracy=correct_miss/misses if misses else None,
                bound=(n+hits)/(2*n), blind_ceiling=(m+1)/(2*m),
                layouts_stable=all(len(v) == 1 for v in by_template.values()),
                expected_hits=hits == (n if policy == "aware" else n//m),
                oracle_readable=correct_hit == hits, balanced_misses=2*correct_miss == misses,
                within_bound=2*correct <= n+hits)


def _summary(rows, templates):
    _require(len(rows) == sum(len(t.positions)*(1 << len(t.positions)) for t in templates),
             "Incomplete policy census")
    checked, failures = Counter(), Counter()
    for row in rows:
        checked.update(row["checks"].keys())
        failures.update(k for k, v in row["checks"].items() if not v)
    rates = {str(m): {p: _rates(rows, m, p, templates) for p in POLICIES}
             for m in sorted({len(t.positions) for t in templates})}
    required = ("layouts_stable", "expected_hits", "oracle_readable", "balanced_misses", "within_bound")
    ok = not failures and all(item[k] for v in rates.values() for item in v.values() for k in required)
    return dict(passed=ok, twin_comparisons=len(rows), checks=dict(checked), failures=dict(failures), rates=rates)


@torch.inference_mode()
def _run(seed, templates, capture):
    _require(type(seed) is int and 0 <= seed < 2**63, "Invalid seed")
    _require(templates and len({t.name for t in (*templates, CONTROL)}) == len(templates)+1
             and len({(t.frame, t.positions) for t in (*templates, CONTROL)}) == len(templates)+1,
             "Repeated or missing template")
    manifest, rows = [], []
    for template in templates:
        recipe, block = _enumerate(template, seed, "resize", capture)
        manifest.append(recipe)
        rows.extend(block)
    result = _summary(rows, templates)
    isolated = None
    if not result["passed"]:
        fallback = []
        for t in templates:
            _, block = _enumerate(t, seed, "isolated", capture)
            fallback.extend(block)
        isolated = _summary(fallback, templates)
        rows.extend(fallback)
    # Check the negative-control geometry without an intervention first.
    control, baseline = _enumerate(CONTROL, seed, "resize", capture)
    clean = _summary(baseline, (CONTROL,))
    for row in baseline:
        row["mode"] = "control_baseline"
    rows.extend(baseline)
    controls = {}
    for mode, expected in LEAKS.items():
        _, block = _enumerate(CONTROL, seed, mode, capture)
        counts = _summary(block, (CONTROL,))
        controls[mode] = dict(required_failure=expected, detected=counts["failures"].get(expected, 0) > 0,
                              failures=counts["failures"], twin_comparisons=len(block))
        rows.extend(block)
    fixture = dict(schema="hidden-detail-fixtures-v1", seed=seed, templates=manifest, control=control,
                   cue_green_blue=CUES, red_delta=.125, mean=MEAN, std=STD, layout="71 common + 1 free",
                   resize="FP32 bilinear 518 to 154, align_corners=False", patch_size=PATCH,
                   row_unit="one twin pair per request and policy, bit order 0 then 1",
                   pixel_convention="Inject into letterboxed float RGB before channel normalization",
                   projection="14x14 RGB in CHW order, zero fill, last channel is the flat site ID",
                   selector="Visible green/blue cue zero for blind, requested cue for aware",
                   readout="Selected red mean relative to neutral red, zero on misses",
                   torch_version=str(torch.__version__))
    summary = dict(schema="hidden-detail-v1", seed=seed, templates=len(templates), resize=result,
                   isolated=isolated, negative_controls=controls, transformer_input_shape=[1, 5+K, WIDTH],
                   clean_control=clean,
                   passed=(result["passed"] and clean["passed"]
                           and all(c["detected"] for c in controls.values())),
                   manifest_sha256=hashlib.sha256(_json(fixture)).hexdigest(),
                   raw_sha256=hashlib.sha256(b"".join(map(_json, rows))).hexdigest(),
                   scope="Exhaustive synthetic CPU twins at the letterboxed FP32 boundary. "
                         "Requests count both bit values. Each twin comparison is for one policy. "
                         "Only the blind selector is subject to the blind ceiling. "
                         "Lossless patch embedding, preview-derived synthetic prefix, actual extractor gather. "
                         "No trained reader or selector. Isolated results cannot establish resize invariance.")
    return fixture, rows, summary


def audit(seed=42):
    """Return the public-safe aggregate without writing any files."""
    return _run(seed, TEMPLATES, _Capture())[2]


def _save(output, bundle):
    """Create a new private directory and write the summary last."""
    folder = output.parent
    _require(output.suffix == ".json" and output.name != "manifest.json" and folder.name not in ("", "..")
             and not any(p.is_symlink() for p in (folder, *folder.parents)), "Unsafe report destination")
    fixture, rows, summary = bundle
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    for path, content in ((folder/"manifest.json", _json(fixture)),
                          (folder/"raw.jsonl", b"".join(map(_json, rows))), (output, _json(summary))):
        with path.open("xb") as stream:
            stream.write(content)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, required=True, help="Summary JSON in a new private directory")
    args = cli.parse_args(argv)
    bundle = _run(args.seed, TEMPLATES, _Capture())
    _save(args.output, bundle)
    summary = bundle[2]
    print(json.dumps(summary, allow_nan=False, sort_keys=True))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
