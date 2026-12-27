"""Independent lexical review B. No image, geometry, sibling text or role input.

Run once from a private directory with --queue QUEUE. Repeat with --verify
to compare both products byte for byte. Only the aggregate is shareable with
the study coordinator. The ticket file is private, in original zero-based
expression order. No text, hashes of text, snippets or boxes are written.

Cue flags record lexical evidence anywhere in an expression, including a
landmark or a negated cue. A cue does not demonstrate visual necessity.
Coarse location covers direction, depth, order and explicit relations.
Fine attribute covers appearance words or explicit details and accessories.
Size alone, bare 'in'/'on', and an unmodified article of clothing do not
qualify. Ambiguity flags identify review priorities, never exclusions.
No fitting, language model, image inspection or reviewer votes are used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import unicodedata

QUEUE_SHA256 = "82cedcc5471bcf4bde4db39d63165b7f69b44f0433b4bbf0a50b4bd7bcfc9035"
EXPECTED = 3888
VERSION = "refclef-lexical-review-b-v1"
PRIVATE = "flags-b.jsonl"
SUMMARY = "aggregate-b.json"
LEVELS = ("unflagged", "review", "priority")
BINS = ("neither", "location_only", "attribute_only", "both")
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)

# Whole-token dictionaries. In particular, 'bright' is not 'right'.
LOCATION = {
    "horizontal": "left right leftmost rightmost lefthand righthand lhs rhs sideways".split(),
    "vertical": "upper lower bottom top up down uppermost lowermost topmost bottommost highest lowest".split(),
    "frame": ("middle mid center centre centered centred central corner corners edge edges border "
              "outskirts midpoint middlemost farleft farright topleft topright bottomleft bottomright").split(),
    "depth": ("front back background foreground distance distant far farther farthest furthest "
              "nearest closest nearby behind beyond rear horizon forefront closeup").split(),
    "relation": ("under underneath below above atop over beneath beside near between "
                 "alongside among against adjacent opposite across along past inside outside surrounding "
                 "surrounded around towards toward").split(),
    "ordinal": ("first second third fourth fifth sixth seventh eighth ninth tenth last penultimate "
                "secondlast").split(),
}
SPATIAL_PHRASES = (
    "next to", "on top of", "in front", "in back", "off to", "close to", "in the center",
    "in the centre", "by the", "side of", "on either side", "on this side", "at the end",
    "on the side", "on both sides", "on other side", "on far side", "in line with", "at end of",
    "to the side", "in the photo", "in the picture", "in the image", "in the frame",
)
ATTRIBUTE = {
    "color": ("black white grey gray red green blue yellow purple violet orange brown pink tan "
              "beige maroon burgundy navy teal turquoise cyan magenta gold golden silver silvery "
              "bronze cream ivory khaki olive lavender reddish bluish greenish brownish "
              "yellowish grayish greyish pinkish whitish blackish purplish multicolor multicolored "
              "multicoloured colorful colourful coloured colored").split(),
    "tone": ("dark darker darkest lightest lighter bright brighter brightest pale faded shiny "
             "glowing shadowed shaded transparent translucent reflective").split(),
    "pattern": ("stripe stripes striped stripy spotted dotted dots polka checkered chequered checked "
                "plaid patterned pattern print floral speckled smooth rough furry fluffy fuzzy "
                "wrinkled wavy curly textured camouflage camo").split(),
    "material": ("wood wooden metal metallic iron steel concrete brick stone glass plastic rubber "
                 "leather cloth fabric denim cotton silk wool woolen woollen straw chrome wire mesh "
                 "marble ceramic cardboard tiled tiles").split(),
    "form": ("round rounded circular square rectangular triangular oval curved straight pointed "
             "flat bent jagged zigzag cylindrical arched spiral open closed broken").split(),
    "marking": ("logo logos letters lettering symbol symbols text printed writing written "
                "numbered numbers label labels reads says painted design markings").split(),
    "feature": ("bald blonde blond brunette bearded beard mustache moustache ponytail braids "
                "braided bangs barefoot shirtless sleeveless longhaired shorthaired").split(),
}
WEAR = frozenset(("hat cap helmet bonnet headband jacket shirt tshirt coat suit sweater dress jeans "
                  "pants trousers shorts skirt uniform tie backpack bag purse glasses sunglasses "
                  "scarf shoes boots sandals socks vest necklace earrings hair beard mustache moustache "
                  "sleeves hood stripes").split())
WEAR_LINK = {"wear", "wears", "wearing", "dressed", "with", "has", "in", "sporting", "whose"}
ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)\Z")
FILLER = {"a", "an", "the", "please"}
VAGUE = frozenset(("this that it here there something anything everything thing things object objects "
                   "one ones he she him her they them these those its theirs stuff someone somebody").split())
UNSURE = {"maybe", "probably", "possibly", "perhaps", "guess", "unsure", "unclear", "unknown", "either"}
NONANSWER = {"idk", "idontknow", "no idea", "no clue", "skip", "nothing", "none", "nil",
             "null", "na", "n a", "yes", "no", "what", "where", "test", "no object"}
NONANSWER_PHRASES = ("dont know", "do not know", "cant tell", "cannot tell", "can not tell",
                     "cant see", "cannot see", "can not see", "no idea", "not sure", "hard to tell")
DANGLING = set("with at of to from and or in by on than wearing holding which whose between".split())
POSSIBLE_HEADLESS = (VAGUE | FILLER | DANGLING | {"is", "are", "very", "just", "only", "next",
                     "side", "hand", "other", "most", "more", "less", "bit", "all", "big", "small",
                     "large", "little", "bigger", "larger", "smaller", "tall", "short"}
                     | {w for values in LOCATION.values() for w in values}
                     | {w for values in ATTRIBUTE.values() for w in values})


class Invalid(ValueError):
    """Only constant messages without private values."""


def require(ok, msg):
    if not ok:
        raise Invalid(msg)


def contains(tokens, phrases):
    sentence = " " + " ".join(tokens) + " "
    return any(" " + p + " " in sentence for p in phrases)


def classify(text):
    """Return cues for one expression. No comparison with its companion."""
    require(type(text) is str and text.strip(), "Empty or non-string description")
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "").replace("'", "")
    tokens = TOKEN.findall(normalized)
    words = set(tokens)
    location = {name for name, lexicon in LOCATION.items() if words.intersection(lexicon)}
    if any(map(ORDINAL.fullmatch, words)):
        location.add("ordinal")
    if contains(tokens, SPATIAL_PHRASES):
        location.add("relation")
    attribute = {name for name, lexicon in ATTRIBUTE.items() if words.intersection(lexicon)}
    if any(t in WEAR_LINK and WEAR.intersection(tokens[i+1:i+6]) for i,t in enumerate(tokens)):
        attribute.add("attire_detail")
    if contains(tokens, ("long hair", "short hair", "head scarf", "face paint", "bald head",
                         "t shirt with", "hair color", "hair colour")):
        attribute.add("feature")
    if "light" in words and "color" in attribute:
        attribute.add("tone")

    priority, review = set(), set()
    meaningful = words - FILLER
    if (not meaningful or not any(c.isalpha() for c in normalized)
            or " ".join(tokens) in NONANSWER or contains(tokens, NONANSWER_PHRASES)):
        priority.add("nonanswer")
    if meaningful and meaningful <= VAGUE:
        priority.add("deictic_only")
    if words & UNSURE or "?" in normalized or "or" in words:
        priority.add("uncertain_or_alternatives")
    if tokens and tokens[-1] in DANGLING:
        priority.add("unfinished_relation")
    if any(ord(x) < 32 for x in text) or re.search(r"(.)\1{3,}", normalized):
        priority.add("noisy_form")
    if len(meaningful) == 1:
        review.add("single_content_word")
    if tokens and not any(w not in POSSIBLE_HEADLESS and w.isalpha() for w in tokens):
        review.add("possible_missing_head")
    if words & {"other", "another", "it", "this", "that", "these", "those", "them", "one", "ones"}:
        review.add("reference_dependent")
    if words & {"not", "except", "neither", "without", "isnt", "arent", "excluding"}:
        review.add("negative_reference")
    if words & {"all", "both", "two", "three", "several", "many", "group", "pair", "crowd"}:
        review.add("possible_set")
    if words & {"bigger", "larger", "smaller", "shorter", "taller", "smallest", "biggest", "largest"}:
        review.add("relative_size")
    if {"left", "right"} <= words:
        review.add("multiple_directions")
    return dict(coarse_location=bool(location), fine_attribute=bool(attribute),
                location_cues=sorted(location), attribute_cues=sorted(attribute),
                ambiguity_triage=LEVELS[2 if priority else 1 if review else 0],
                ambiguity_reasons=sorted(priority | review))


def _project(items):
    # Discard all but the three allowed JSON keys in the parser itself.
    kept = {}
    for name, value in items:
        if name in {"ticket", "expressions", "text"}:
            require(name not in kept, "Duplicate review key")
            kept[name] = value
    return kept


def project(blob):
    """Authenticate bytes before parsing. No filenames or boxes enter classification."""
    require(hashlib.sha256(blob).hexdigest() == QUEUE_SHA256, "Queue digest mismatch")
    previous = ""
    records = []
    for line in blob.splitlines():
        obj = json.loads(line, object_pairs_hook=_project)
        require(type(obj) is dict and set(obj) == {"ticket", "expressions"}, "Bad ticket shape")
        key = obj["ticket"]
        require(type(key) is str and re.fullmatch("[a-f0-9]{64}", key) and previous < key,
                "Invalid ticket, repetition or order")
        previous = key
        pair = obj["expressions"]
        require(type(pair) is list and len(pair) == 2 and all(
            type(e) is dict and set(e) == {"text"} and type(e["text"]) is str
            and e["text"].strip() for e in pair), "Missing description or wrong arity")
        records.extend((key, i, item["text"]) for i, item in enumerate(pair))
    require(len(records) == 2 * EXPECTED, "Incomplete mixed queue")
    return records


def encode(item):
    return (json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def counts(counter, keys):
    return {k: counter[k] for k in keys}


def products(blob):
    records = project(blob)
    patterns, triage, pairs, reasons, cues = (Counter() for _ in range(5))
    private = bytearray()
    for pos in range(0, len(records), 2):
        top = 0
        for key, ordinal, text in records[pos:pos+2]:
            flags = classify(text)
            kind = int(flags["coarse_location"]) + 2*int(flags["fine_attribute"])
            patterns[BINS[kind]] += 1
            level = flags["ambiguity_triage"]
            triage[level] += 1
            top = max(top, LEVELS.index(level))
            reasons.update(flags["ambiguity_reasons"])
            cues.update(flags["location_cues"] + flags["attribute_cues"])
            private.extend(encode(dict(ticket=key, ordinal=ordinal, **flags)))
        pairs[LEVELS[top]] += 1
    require(sum(patterns.values()) == sum(triage.values()) == EXPECTED*2 and sum(pairs.values()) == EXPECTED,
            "Summary count mismatch")
    summary = dict(schema=VERSION, queue_sha256=QUEUE_SHA256,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   flags_sha256=hashlib.sha256(private).hexdigest(),
                   python=".".join(map(str, sys.version_info[:3])), unicode=unicodedata.unidata_version,
                   tickets=EXPECTED, descriptions=EXPECTED*2, ordinal_base=0,
                   combination=counts(patterns, BINS),
                   coarse_location=patterns["location_only"] + patterns["both"],
                   fine_attribute=patterns["attribute_only"] + patterns["both"],
                   triage_descriptions=counts(triage, LEVELS), triage_tickets_highest=counts(pairs, LEVELS),
                   reason_counts_overlapping=dict(reasons), cue_counts_overlapping=dict(cues),
                   human_review=False, excludes_tickets=False, scoring_cleared=False, training_cleared=False)
    return bytes(private), encode(summary)


def run(queue, *, verify=False):
    require(not queue.is_symlink() and queue.is_file(), "Expected regular queue")
    require(stat.S_IMODE(Path.cwd().stat().st_mode) & 0o077 == 0, "Use a private directory")
    private, summary = products(queue.read_bytes())
    files = [(Path(PRIVATE), private), (Path(SUMMARY), summary)]
    if not verify:
        require(all(not p.exists() and not p.is_symlink() for p,_ in files), "Output exists")
        for path, raw in files:
            with path.open("xb") as dest:
                os.fchmod(dest.fileno(), 0o600)
                dest.write(raw)
                dest.flush()
                os.fsync(dest.fileno())
    for path, raw in files:
        require(not path.is_symlink() and path.is_file() and path.stat().st_nlink == 1
                and path.stat().st_uid == os.geteuid() and stat.S_IMODE(path.stat().st_mode) == 0o600
                and path.read_bytes() == raw, "Product readback failed")
    return json.loads(summary), hashlib.sha256(summary).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        summary, receipt = run(args.queue, verify=args.verify)
    except Invalid as exc:
        parser.exit(1, f"Lexical check failed: {exc}\n")
    except Exception:
        parser.exit(1, "Lexical check failed. Private inputs suppressed.\n")
    print(json.dumps(dict(aggregate_sha256=receipt, **summary), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
