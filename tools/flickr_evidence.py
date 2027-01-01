"""Issue #129. Training metadata only. No photos, roster exports, sampling or enrollment."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import file_digest, sha256
from math import comb
from pathlib import Path
from zipfile import ZipFile

from textaware.refcoco import Frame
from tools import flickr_qualification as q
from tools import flickr_supply as supply
from tools import grounding_source_screen as prior
from tools import supply_provenance as identity
from tools.grounding_source_screen import require

VERSION = "sw-flickr-evidence-139-v1"
BASELINE = "79f1a8d01698e67fb6221aff0a0adf65cbce6d3e2c88c033e3d90d2e4df3495f"
CONDITIONS = "7da82d5308de0e31f1c8e313a63b138a39bc47153f00a59f8ac2655b04c2cc21"
# PR #111 public training annotation index. Never follow any MaskPath.
TRAIN_LABELS = "d0c3c35d7209ad792d1d5acaafd490f234778010c7ecbad829d3455fceb4ae34"
RATES = (0, 10, 20)
POLICIES = ("fixed", "same_entities", "any_pair")
FILTERS = ("lexical", "four_sites")


@dataclass(frozen=True)
class MapSpec:
    filename: str
    column: str
    rows: int
    digest: str
    unresolved_lengths: tuple[int, ...] = ()


FLICKR = MapSpec(
    "OID_Flickr30k_overlaps.csv", "flickr30k_id", 1357,
    "8c94d5b639b89016ebb970e192eb5a65d301916ece2c731eb5a211f14b4cf8a2",
)
COCO = MapSpec(
    "OID_COCO_overlaps.csv", "coco_id", 9876,
    "9319e354b62c3ba62c98eec33cec7104fd7fc71bc8654fd906c466c4cf6d64f5",
    (8, 11),
)


def pinned_bytes(path: Path, expected: str) -> bytes:
    require(path.is_file() and not path.is_symlink(), "missing or linked audit input")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "audit input digest drift")
    return raw


def read_map(directory: Path, spec: MapSpec):
    """Keep OIDs as strings. Scientific-notation cells are unresolved, never repaired."""
    raw = pinned_bytes(directory / spec.filename, spec.digest)
    reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    require(next(reader, None) == [spec.column, "open_images_id"], "wrong map columns")
    links = defaultdict(set)
    unresolved = []
    rows = 0
    for row in reader:
        require(len(row) == 2, "wrong map width")
        source, oid = row
        source = q.original(source)
        rows += 1
        if re.fullmatch(r"[0-9a-f]{16}", oid):
            links[source].add(oid)
        else:
            require(re.fullmatch(r"[0-9.]+[Ee][+-]?[0-9]+", oid), "invalid Open Images ID")
            unresolved.append(len(oid))
    require(rows == spec.rows, "wrong map row count")
    require(tuple(sorted(unresolved)) == spec.unresolved_lengths, "unexpected unresolved IDs")
    unique = sum(map(len, links.values()))
    return dict(links), dict(
        sha256=spec.digest, rows=rows, usable_edges=unique,
        duplicate_edges=rows - len(unresolved) - unique,
        unresolved_oid_rows=len(unresolved), unresolved_lengths=dict(Counter(unresolved)),
        linked_source_ids=len(links), linked_oids=len(set().union(*links.values())),
    )


def coco_originals(history: Path, mapped: set[str]) -> dict[str, str]:
    """Bridge only through an explicit public COCO ID -> Flickr original, never by number alone."""
    result = {}
    for source in ("coco", "unlabeled"):
        for row in identity.archive(history, source)["images"]:
            key = q.original(str(row["id"]))
            if key in mapped:
                original = q.original(identity.original(row["flickr_url"]))
                require(result.setdefault(key, original) == original, "ambiguous COCO original")
    return result


def connected_exclusions(train_ids, flickr, coco, originals):
    """Audit many-to-many links across typed IDs, including non-candidate intermediates."""
    graph = defaultdict(set)

    def link(a, b):
        graph[a].add(b)
        graph[b].add(a)

    for kind, mapping in (("flickr", flickr), ("coco", coco)):
        for key, oids in mapping.items():
            for oid in oids:
                link((kind, key), ("oid", oid))
    for c, f in originals.items():
        require(c in coco, "unmapped COCO bridge")
        link(("coco", c), ("flickr", f))

    reached, via_coco = set(), set()
    components = shared = multi_train = 0
    seen = set()
    for node in graph:
        if node in seen:
            continue
        stack, members = [node], set()
        while stack:
            current = stack.pop()
            if current in members:
                continue
            members.add(current)
            stack.extend(graph[current] - members)
        seen.update(members)
        targets = {key for kind, key in members if kind == "flickr" and key in train_ids}
        if targets:
            components += 1
            multi_train += len(targets) > 1
            reached.update(targets)
            if any(kind == "coco" for kind, _ in members):
                shared += 1
                via_coco.update(targets)

    direct = train_ids.intersection(flickr)
    shared_oids = set().union(*flickr.values()) & set().union(*coco.values())
    require(direct <= reached, "lost mapped Flickr ID")
    return reached, dict(
        direct_train_ids=len(direct), connected_train_ids=len(reached),
        indirect_train_ids=len(reached - direct), train_components=components,
        multi_train_components=multi_train, train_components_with_coco=shared,
        connected_train_ids_with_coco=len(via_coco),
        shared_oids=len(shared_oids),
        direct_train_ids_with_shared_oid=sum(bool(flickr[k] & shared_oids) for k in direct),
        coco_to_original_links=len(originals), coco_ids_outside_indexes=len(coco) - len(originals),
    )


def mask_counts(stream, train_ids, flickr):
    """Count a training original once, taking the maximum within any one linked OID."""
    mapped = train_ids.intersection(flickr)
    wanted = set().union(*(flickr[k] for k in mapped))
    masks = defaultdict(set)
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    require(
        len(header) == len(set(header)) and {"ImageID", "MaskPath"} <= set(header),
        "wrong training index columns",
    )
    image, path = header.index("ImageID"), header.index("MaskPath")
    rows = 0
    for row in reader:
        require(len(row) == len(header), "wrong training index width")
        rows += 1
        if row[image] in wanted:
            require(row[path].strip(), "empty mask reference")
            masks[row[image]].add(row[path])
    require(rows > 0, "empty training mask index")
    maxima = [max(len(masks.get(oid, ())) for oid in flickr[k]) for k in mapped]
    any_mask = sum(n >= 1 for n in maxima)
    two = sum(n >= 2 for n in maxima)
    return dict(
        train_ids=len(train_ids), mapped_train_ids=len(mapped), mapped_oids=len(wanted),
        index_rows=rows, train_with_any_mask=any_mask, train_with_two_masks=two,
        optimistic_blocks=two // 2, masks_opened=0,
    )


def mask_support(path, train_ids, flickr):
    require(path.is_file() and not path.is_symlink(), "missing or linked training index")
    with path.open("rb") as raw:
        require(file_digest(raw, "sha256").hexdigest() == TRAIN_LABELS, "training index digest drift")
        raw.seek(0)
        with io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
            return dict(sha256=TRAIN_LABELS, **mask_counts(stream, train_ids, flickr))


def lexical(text):
    words = re.findall(r"[^\W\d_]+", prior.normalized(text))
    return sum(word not in supply.OMIT for word in words) >= 2


def same_entities(photo: q.Photo, caption: str) -> q.Photo | None:
    """Preserve qualifying verbatim text. Resolve only the failing slot on its original entity."""
    owners = defaultdict(set)
    spans = re.findall(r"\[/EN#(\d+)/[^\s\]]+\s+([^\]]+)\]", caption)
    for entity, text in spans:
        owners[prior.normalized(text)].add(entity)
    variants = defaultdict(set)
    for entity, text in spans:
        if owners[prior.normalized(text)] == {entity} and lexical(text):
            variants[entity].add(text)

    pair = []
    for entity, text, box in photo.pair:
        if not variants[entity]:
            return None
        if not lexical(text):
            text = min(
                variants[entity], key=lambda t: (q.stamp(VERSION, "alias", photo.key, entity, t), t)
            )
        require(text in variants[entity], "ineligible original wording")
        pair.append((entity, text, box))
    return replace(photo, pair=tuple(pair), lexical=True)


@dataclass(frozen=True)
class Options:
    fixed: q.Photo
    alternate: q.Photo | None
    any_pair: tuple[bool, bool]

    def flags(self, index):
        support = index == 0 or self.fixed.supported
        return (
            self.fixed.lexical and support,
            self.alternate is not None and support,
            self.any_pair[index],
        )


def options(xml, caption, frame, photo):
    # The any-pair sensitivity tests existence only. It never supplies an operational pair.
    any_pair = supply.language_filter(xml, caption, (frame.width, frame.height), thresholds=(0, 4))
    item = Options(photo, same_entities(photo, caption), any_pair)
    for i in range(len(FILTERS)):
        a, b, c = item.flags(i)
        require(a <= b <= c, "non-nested wording")
    require(
        all(a >= b for a, b in zip(item.flags(0), item.flags(1), strict=True)), "site drift"
    )
    return item


@lru_cache(maxsize=128)
def exact_cut(n):
    """Check both #132 tails at every outcome without drawing a sample."""
    m, d = supply.RETIRED_PILOT, supply.REQUIRED
    require(type(n) is int and n >= 0, "bad population")
    if n <= m:
        # Below m the pilot cannot be drawn. At m it exhausts the population.
        return dict(
            total=n, structurally_possible=False, minimum_successes=None,
            maximum_for_stop=m if n == m else None,
        )
    test = supply.cutoff(n)
    require(test["structurally_possible"] == (n - m >= d), "incorrect structural limit")
    if not test["structurally_possible"]:
        return test

    # In a uniformly marked population let Y count sampled positions before the
    # d-th unsampled position. P(Y>=x) and P(Y<=x) are exactly the two null
    # tails with d+x-1 and d+x successes, respectively. Count every placement.
    total = comb(n, m)
    below = 0
    for x in range(m + 1):
        ways = comb(d + x - 1, x) * comb(n - d - x, m - x)
        passed = test["minimum_successes"] is not None and x >= test["minimum_successes"]
        stopped = x <= test["maximum_for_stop"]
        require((20 * (total - below) <= total) == passed, "pass boundary drift")
        below += ways
        require((20 * below <= total) == stopped, "stop boundary drift")
    require(below == total, "incomplete outcome enumeration")
    return test


def read_training(root, history):
    """Retain signatures across the entire training split, including blocked intermediates."""
    for name in ("annotations.zip", "train.txt", "val.txt", "test.txt", "UNRELATED_CAPTIONS"):
        supply.pinned(root / name)
    split = prior.split_ids(root)
    edges = q.split_edges(split)
    blocked = {
        q.original(line.split()[0])
        for line in (root / "UNRELATED_CAPTIONS").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    previous, source_counts = supply.prior_ids(root, history)
    blocked.update(set.union(*previous.values()))
    prints, excluded, choices = {}, set(), {}
    with ZipFile(root / "annotations.zip") as archive:
        require(len(archive.namelist()) == len(archive.NameToInfo), "duplicate member")
        for key in sorted(split["train"]):
            caption = archive.read(f"Sentences/{key}.txt").decode()
            prints[key], _, valid = q.bundle(caption)
            if not valid or q.original(key) in blocked:
                excluded.add(key)
                continue
            xml = archive.read(f"Annotations/{key}.xml")
            width, height, pair = prior.entity_record(xml, caption, key)
            frame = Frame(width, height)
            if not pair or not pair[1] or prior.support(frame.layout) < 84:
                continue
            pair = q.phrases(xml, caption, (width, height), key)
            photo = q.Photo(key, frame.layout, prints[key], *pair)
            choices[key] = options(xml, caption, frame, photo)
    return prints, excluded, edges, choices, source_counts


def representatives(prints, excluded, edges, candidates, mapped=()):
    """A mapped endpoint disqualifies its whole component, even if it was never a candidate."""
    blocked = excluded | {key for key in prints if q.original(key) in mapped}
    keep, _ = q.unique_components(prints, blocked, edges, candidates=set(candidates))
    require(not keep.intersection(blocked), "excluded representative")
    return keep


def summarize(photos):
    matches, odd = q.blocks(photos)
    layout_counts = Counter(p.layout for p in photos)
    count = sum(size // 2 for size in layout_counts.values())
    require(count == len(matches) and len(photos) == 2 * count + odd, "matching parity drift")
    return dict(photos=len(photos), odd=odd, blocks=count, test=exact_cut(count))


def grid(pool, choices):
    """Hold the reservation fixed. Rebuild matches independently in each nested cell."""
    rows = {}
    for i, group in enumerate(FILTERS):
        cells = {}
        for j, label in enumerate(POLICIES):
            selected = [p for p in pool if choices[p.key].flags(i)[j]]
            cells[label] = summarize(selected)
        rows[group] = cells
    return rows


def operational(pool, choices):
    """Commit to the actual four-site rule without exposing individual descriptions."""
    selected = []
    changed = replacements = 0
    for p in pool:
        alt = choices[p.key].alternate
        if alt is None or not p.supported:
            continue
        require(alt.key == p.key and alt.layout == p.layout, "photo drift")
        for (i, old, box), (j, new, rect) in zip(p.pair, alt.pair, strict=True):
            require(i == j and box == rect and lexical(new), "target drift")
            require(not lexical(old) or old == new, "replaced qualifying original")
            replacements += int(old != new)
        changed += int(p.pair != alt.pair)
        selected.append(alt)
    return dict(
        photos=len(selected), original_photos=len(selected) - changed,
        changed_photos=changed, replaced_phrases=replacements,
        commitment=q.stamp(VERSION, "same_entities", [(p.key, p.layout, p.pair) for p in selected]),
    )


def scenarios(ordered, choices, keep, planning):
    """Compare identical reservation prefixes. Never backfill a lost representative."""
    require(keep <= {p.key for p in ordered}, "new post-exclusion representative")
    require(len({q.original(p.key) for p in ordered}) == len(ordered), "original alias")
    require(len({p.bundle for p in ordered}) == len(ordered), "bundle alias")
    rows, reservations, wording = {}, {}, {}
    for rate in RATES:
        key = str(rate)
        plan = q.scenario(ordered, rate)
        require(plan == planning[key], "historical commitment drift")
        cut = plan["reserved"]
        pool = [p for p in ordered[cut:] if p.key in keep]
        held = sum(p.key in keep for p in ordered[:cut])
        require(held + len(pool) == len(keep), "reservation drift")
        reservations[key] = dict(
            prefix=cut, reserved=held, remaining=len(pool), prefix_digest=plan["reserve_digest"],
            geometry=summarize(pool),
        )
        for name, cells in grid(pool, choices).items():
            rows[f"{name}_{rate}"] = cells
        wording[key] = operational(pool, choices)
        four = rows[f"four_sites_{rate}"]
        require(
            wording[key]["photos"] == four["same_entities"]["photos"]
            and wording[key]["original_photos"] == four["fixed"]["photos"],
            "operational denominator drift",
        )
    return rows, reservations, wording


def run(
    metadata: Path, history: Path, maps: Path, baseline: Path, conditions: Path, train_labels: Path
):
    reference = json.loads(pinned_bytes(baseline, BASELINE))
    published = json.loads(pinned_bytes(conditions, CONDITIONS))
    prints, excluded, edges, choices, sources = read_training(metadata, history)
    keep = representatives(prints, excluded, edges, choices)
    ordered = sorted((choices[k].fixed for k in keep), key=lambda p: q.stamp("reserve", p.key))
    require(
        len(prints) == reference["train_ids"] and len(keep) == reference["candidates"]
        and sources == reference["indexed_source_counts"],
        "historical census drift",
    )
    planning = reference["planning"]
    before, base_reserves, base_words = scenarios(ordered, choices, keep, planning)
    require(before == published["rows"], "published 18-cell audit failed")

    flickr, fm = read_map(maps, FLICKR)
    coco, cm = read_map(maps, COCO)
    bridge = coco_originals(history, set(coco))
    train_ids = {q.original(k) for k in prints}
    mapped, connections = connected_exclusions(train_ids, flickr, coco, bridge)
    masks = mask_support(train_labels, train_ids, flickr)
    require(masks["mapped_train_ids"] == connections["direct_train_ids"], "crosswalk drift")
    retained = representatives(prints, excluded, edges, choices, mapped)
    after, new_reserves, new_words = scenarios(ordered, choices, retained, planning)
    for key, columns in before.items():
        for label, cell in columns.items():
            require(
                all(after[key][label][metric] <= cell[metric] for metric in ("photos", "blocks")),
                "exclusion increased capacity",
            )
    direct = sum(q.original(k) in flickr for k in keep)
    return dict(
        version=VERSION, baseline_sha256=BASELINE, conditions_sha256=CONDITIONS,
        metadata_revision=prior.FLICKR_REV, primary="four_sites/same_entities",
        baseline=before, conservative=after,
        reservations=dict(baseline=base_reserves, conservative=new_reserves),
        operational=dict(baseline=base_words, conservative=new_words),
        maps=dict(flickr=fm, coco=cm, connections=connections), mask_support=masks,
        exclusions=dict(before=len(keep), after=len(retained), removed=len(keep - retained),
                        direct=direct, additional_connected=len(keep - retained) - direct),
        indexed_source_counts=sources, confirmed_exposure=None, source_coverage_complete=False,
        other_role_clearance=False, semantic_clearance=False, mask_audit=False,
        near_duplicate_audit=False, photos_opened=0, role_assignments=0, pilot_drawn=False,
        retired_blocks=0, enrolled_blocks=0, cleared_blocks=0, training=False, release=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name, description in (
        ("metadata", "Pinned Flickr30k Entities files and Visual Genome metadata"),
        ("history", "Pinned COCO training and unlabeled metadata"),
        ("maps", "Directory containing the two public Google overlap CSVs"),
        ("baseline", "Published PR #137 qualification.json"),
        ("conditions", "Published 18-cell conditions.json"),
        ("train-labels", "PR #111 Open Images train-labels.csv (metadata only)"),
    ):
        parser.add_argument("--" + name, type=Path, required=True, help=description)
    args = parser.parse_args(argv)
    print(json.dumps(run(**vars(args)), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
