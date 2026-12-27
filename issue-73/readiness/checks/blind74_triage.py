"""Private, deterministic, text-only lexical triage. No semantic approval.

Python 3.12 standard library. Run in a new private directory with --queue and
--sha256. Use --check with the same inputs to verify every output byte.
The classifier receives only two strings. An opaque ticket is attached after
classification. No text, geometry, assignment or outcome is copied into the
private flags. The public-facing summary contains only aggregate statistics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import unicodedata


VERSION = "blind-lexical-v1"
CLASSES = ("fine_only", "coarse_only", "both", "neither")
PREVIOUS = {"broad": 778, "focused": 39, "location_any": 3094,
            "generic_or_elliptic": 540, "context_any": 238, "text_end_prep": 19,
            "strict_core_containment": 17, "one_token_edit": 12, "one_token_edit_opposed": 9,
            "pair_similarity": 29, "eq_core": 0, "eq_fold_space": 0}


def vocab(s):
    return frozenset(s.split())


# Frozen terms and rules from the earlier role-blind pass.
ARTICLES = vocab("the a an")
PLACEHOLDERS = vocab(
    "it its he him his she her hers they their them theirs this that those these one ones "
    "thing things object objects something someone somebody other others another same latter "
    "former none there here both all either neither everything anything nothing")
PEOPLE = vocab(
    "man men woman women boy boys girl girls child children kid kids people person persons "
    "male males female females guy guys lady ladies gentleman gentlemen human humans baby babies adult adults")
LOCATIONS = vocab(
    "left right top bottom center centre middle mid back front rear background foreground side far "
    "near behind above below under underneath between beside closest nearest lower upper higher last "
    "first second third fourth fifth next bottommost topmost leftmost rightmost farthest outer inner "
    "corner corners rightside leftside inside outside edge end beginning along")
COLORS = vocab(
    "red yellow orange blue purple violet green pink white grey gray brown black tan beige gold silver "
    "light dark pale bright lighter darker brightest darkest")
FILLERS = vocab("a an the of to on from in at by all way and or near one ones very just directly most with facing")
DEICTIC = vocab(
    "other others another remaining previous previously former latter same this these those here there "
    "both either neither it he she him her they them")
COMPARATIVE = vocab(
    "closer farther further farthermost furthest smallest biggest largest shorter taller tallest shortest "
    "bigger smaller higher lower brighter darker lighter more less most least")
ENDINGS = vocab("the of to at with on in between beside by and from or")
OPPOSITES = (("left", "right"), ("top", "bottom"), ("front", "back"), ("above", "below"))

# Additional indicative lexical cues only. No dependence on the other target.
# Broad color/brightness terms can be nouns. Coarse includes relative and
# ordinal cues. Neither flag determines what the reader needs to see.
FINE = {
    "color_brightness": COLORS | vocab(
        "maroon navy burgundy teal cyan crimson turquoise magenta olive golden silvery reddish pinkish "
        "bluish yellowish greenish brownish whitish blackish multicolored multicoloured colorful colourful"),
    "pattern_texture": vocab(
        "striped stripes stripe spotted spots dotted dots polka patterned pattern plaid checked checkered "
        "chequered floral speckled multicolor multicolour texture textured shiny glossy matte furry fuzzy "
        "smooth rough embroidered printed lace lacy"),
    "material": vocab(
        "wood wooden metal metallic plastic stone concrete brick leather denim wool woolen woollen "
        "fabric cotton velvet silk silky wicker straw marble translucent transparent reflective"),
    "marking": vocab(
        "lettering letters writing logo logos inscription markings symbol symbols emblem "
        "text words numbered labelled labeled painted tattoo tattoos"),
    "appearance": vocab(
        "beard bearded moustache mustache bald balding blonde blond brunette curly braided braids "
        "ponytail pigtails bangs sideburns freckles glasses sunglasses spectacles earrings necklace "
        "facial smiling frowning barefoot sleeveless shortsleeved longsleeved"),
}


class Invalid(ValueError):
    """Use only fixed messages, never source material."""


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def space(s):
    return " ".join(s.casefold().split())


def words(s):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold(), re.UNICODE))


def core(t):
    return t[1:] if t and t[0] in ARTICLES else t


def cue_class(fine, coarse):
    if fine and coarse:
        return "both"
    if fine:
        return "fine_only"
    return "coarse_only" if coarse else "neither"


def target(s):
    """Classify one expression without seeing its partner or any metadata."""
    require(type(s) is str, "Expected an expression")
    tokens = words(s)
    u = core(tokens)
    v = set(u)
    flags = {
        "empty_or_marker": not s.strip() or "<image>" in s.casefold() or "\0" in s,
        "no_lexical_tokens": not tokens,
        "strip_change": s != s.strip(),
        "internal_space_change": s.strip() != " ".join(s.split()),
        "case_change": s != s.casefold(),
        "fold_space_change": s != space(s),
        "nfkc_change": unicodedata.normalize("NFKC", s) != s,
        "control": any(unicodedata.category(c) in {"Cc", "Cf"} for c in s),
        "punctuation": any(unicodedata.category(c).startswith("P") for c in s),
        "token_rejoin_change": " ".join(tokens) != space(s),
        "singleton": len(u) == 1,
        "generic_placeholder": len(u) == 1 and u[0] in PLACEHOLDERS,
        "person_only": len(u) == 1 and u[0] in PEOPLE,
        "location_only": bool(v & LOCATIONS) and v <= LOCATIONS | FILLERS,
        "color_only": bool(v & COLORS) and v <= COLORS | FILLERS,
        "deictic": bool(v & DEICTIC) or u[:1] == ("that",),
        "comparative": bool(v & COMPARATIVE),
        "location_any": bool(v & LOCATIONS),
        "text_end_prep": bool(u) and u[-1] in ENDINGS,
    }
    flags["context_any"] = flags["deictic"] or flags["comparative"]
    flags["generic_or_elliptic"] = any(flags[k] for k in
                                       ("generic_placeholder", "person_only", "location_only", "color_only"))
    groups = sorted(name for name, terms in FINE.items() if v & terms)
    fine, coarse = bool(groups), flags["location_any"]
    return dict(fine_attribute=fine, coarse_location=coarse, cue_class=cue_class(fine, coarse),
                fine_families=groups, flags=sorted(k for k, value in flags.items() if value))


def contains(a, b):
    a, b = sorted((a, b), key=len)
    return 0 < len(a) < len(b) and any(b[j:j+len(a)] == a for j in range(len(b)-len(a)+1))


def edit1(a, b):
    """Exactly one insertion, deletion or substitution. No transpositions."""
    a, b = sorted((a, b), key=len)
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a)+1 != len(b):
        return False
    k = next((j for j in range(len(a)) if a[j] != b[j]), len(a))
    return a[k:] == b[k+1:]


def classify(a, b):
    """Original pair triage. The fine/coarse extensions cannot affect priority."""
    left, right = target(a), target(b)
    ta, tb = words(a), words(b)
    x, y = core(ta), core(tb)
    overlap = set(x) & set(y)
    one = min(len(x), len(y)) >= 2 and edit1(x, y)
    sx, sy = " ".join(x), " ".join(y)
    paired = {
        "literal_equal": a == b,
        "eq_fold_space": space(a) == space(b),
        "eq_words": ta == tb,
        "eq_core": bool(x) and x == y,
        "eq_bag_distinct_order": x != y and Counter(x) == Counter(y),
        "strict_contiguous_tokens": contains(ta, tb),
        "strict_core_containment": contains(x, y),
        "strict_core_subset": bool(x and y) and (set(x) < set(y) or set(y) < set(x)),
        "one_token_edit": one,
        "one_token_edit_two_retained": one and len(overlap) >= 2,
        "same_length_one_word_change": one and len(x) == len(y),
        "nonidentical_jaccard_08": x != y and bool(overlap) and 5*len(overlap) >= 4*len(set(x) | set(y)),
        "one_char_edit_min4": min(len(sx), len(sy)) >= 4 and edit1(sx, sy),
        "opposed_direction": any((u in x and v in y) or (u in y and v in x) for u, v in OPPOSITES),
    }
    keys = set(left["flags"]) | set(right["flags"]) | {k for k, hit in paired.items() if hit}
    if keys & {"one_token_edit", "strict_core_containment", "eq_core", "eq_bag_distinct_order",
               "one_char_edit_min4"}:
        keys.add("pair_similarity")
    if keys & {"generic_or_elliptic", "context_any", "pair_similarity", "empty_or_marker",
               "no_lexical_tokens", "text_end_prep"}:
        keys.add("broad")
    if one:
        keys.add("one_token_edit_opposed" if "opposed_direction" in keys else "one_token_nonopposed")
    if keys & {"strict_core_containment", "one_token_nonopposed", "text_end_prep"}:
        keys.add("focused")
    if {"strict_core_containment", "singleton"} <= keys:
        keys.add("one_word_contained")
    if {"one_token_edit", "strict_core_containment"} <= keys:
        keys.add("overlap_edit_containment")
    for name in ("fine_attribute", "coarse_location"):
        if left[name] or right[name]:
            keys.add("any_" + name)
        if left[name] and right[name]:
            keys.add("both_" + name)
    return dict(targets=[dict(ordinal=i, **x) for i, x in enumerate((left, right))],
                flags=sorted(keys), broad="broad" in keys, focused="focused" in keys,
                human_reviewed=False)


def _unique(items):
    data = dict(items)
    require(len(items) == len(data), "Duplicate key")
    return data


def _reject(_):
    raise Invalid("Invalid JSON number")


def _project(raw, expected_sha256):
    require(re.fullmatch(r"[a-f0-9]{64}", expected_sha256 or "")
            and sha256(raw).hexdigest() == expected_sha256, "Queue seal mismatch")
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line, object_pairs_hook=_unique, parse_constant=_reject)
        require(type(row) is dict, "Expected a queue object")
        pair = row.get("expressions")
        require(type(pair) is list and len(pair) == 2 and all(
            type(x) is dict and type(x.get("text")) is str for x in pair), "Expected two expressions")
        ticket = row.get("ticket")
        require(type(ticket) is str and ticket.strip() and ticket not in seen, "Invalid or repeated ticket")
        seen.add(ticket)
        texts = tuple(x["text"] for x in pair)
        del row, pair
        yield ticket, texts
    require(seen, "Empty queue")


def _json(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode()


def _counts(c, keys=()):
    return {k: c[k] for k in sorted(set(keys) | set(c))}


def reduce_queue(raw, pin):
    """Only opaque tickets survive reattachment. Summaries have no unit-level data."""
    pairs, targets, both = Counter(), Counter(), Counter()
    classes, families, pair_classes = Counter(), Counter(), Counter()
    wordings = Counter()
    decisions = []
    for ticket, texts in _project(raw, pin):
        result = classify(*texts)
        wordings.update(map(space, texts))
        pairs.update(result["flags"])
        a, b = result["targets"]
        both.update(set(a["flags"]) & set(b["flags"]))
        for x in (a, b):
            classes[x["cue_class"]] += 1
            targets.update(x["flags"])
            families.update(x["fine_families"])
        pair_classes[cue_class(a["fine_attribute"] or b["fine_attribute"],
                               a["coarse_location"] or b["coarse_location"])] += 1
        decisions.append(_json(dict(ticket=ticket, **result)))
    n = len(decisions)
    require(sum(classes.values()) == 2*n and sum(pair_classes.values()) == n
            and pairs["any_coarse_location"] == pairs["location_any"]
            and pairs["both_coarse_location"] == both["location_any"]
            and pairs["focused"] <= pairs["broad"], "Inconsistent text-only census")
    m = sum(classes[k] for k in ("both", "fine_only"))
    require(m == pairs["any_fine_attribute"] + pairs["both_fine_attribute"], "Fine cue census mismatch")
    data = b"".join(decisions)
    summary = dict(schema=VERSION, queue_sha256=pin, triage_sha256=sha256(data).hexdigest(),
                   pairs=n, targets=2*n, pair_flags=_counts(pairs, PREVIOUS),
                   both_target_flags=_counts(both), target_flags=_counts(targets),
                   target_classes=_counts(classes, CLASSES), pair_cue_union=_counts(pair_classes, CLASSES),
                   fine_families=_counts(families, FINE), targets_with_fine=m,
                   targets_with_coarse=targets["location_any"],
                   distinct_folded_wordings=len(wordings),
                   repeated_folded_wordings=sum(n > 1 for n in wordings.values()),
                   occurrences_of_repeated_wordings=sum(n for n in wordings.values() if n > 1),
                   human_reviewed=False, scope="Lexical triage only. No approval, rejection or allocation.")
    return data, summary


def recipe():
    terms = dict(articles=ARTICLES, placeholders=PLACEHOLDERS, people=PEOPLE, locations=LOCATIONS,
                 colors=COLORS, fillers=FILLERS, deictic=DEICTIC, comparative=COMPARATIVE, endings=ENDINGS)
    return dict(schema=VERSION, unicode=unicodedata.unidata_version, opposites=OPPOSITES,
                vocabulary={k: sorted(v) for k, v in terms.items()},
                fine_vocabulary={k: sorted(v) for k, v in FINE.items()},
                rules=[
                    "Only two texts enter classification, in supplied order. Ordinals are zero-based.",
                    "NFKC, casefold, Unicode alphanumeric runs excluding underscore. Remove one initial article.",
                    "Space-fold comparisons use casefold and collapsed whitespace only.",
                    "Generic includes standalone placeholders, people, locations and colors with permitted fillers.",
                    "Context means deictic terms, an initial demonstrative or comparator terms.",
                    "Similarity means proper contiguous containment, a single word edit on multiword targets, "
                    "equal nonempty core sequences, reordered word bags or one character edit on strings of length >=4.",
                    "Broad is the union of generic, context, similarity, dangling ending, marker or empty-token flags.",
                    "Focused is containment, a single word edit without an opposing direction, or a dangling ending.",
                    "Fine is any registered appearance, color, marking, material or pattern cue. Coarse is location_any.",
                    "Both and neither are explicit. Pair cue union permits the two cues to occur on different targets.",
                    "Polysemy and referred-object ambiguity require independent human inspection. No semantic approval.",
                ])


def build(raw, pin):
    data, summary = reduce_queue(raw, pin)
    require(summary["pairs"] == 3888 and all(summary["pair_flags"][k] == v for k, v in PREVIOUS.items()),
            "Earlier aggregate counts did not reproduce")
    spec = _json(recipe())
    summary.update(recipe_sha256=sha256(spec).hexdigest(), source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                   previous_counts_reproduced=True)
    return {"triage.jsonl": data, "recipe.json": spec, "summary.json": _json(summary)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--check", action="store_true", help="Recompute and compare existing outputs without modifying them")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        path = args.queue.absolute()
        require(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "Unsafe queue")
        outputs = build(path.read_bytes(), args.sha256)
        for name in outputs:
            target_path = Path(name)
            require(not target_path.is_symlink(), "Linked output")
            if args.check:
                require(target_path.is_file() and not target_path.stat().st_mode & 0o077
                        and target_path.read_bytes() == outputs[name], "Private output mismatch")
            else:
                require(not target_path.exists(), "Existing output")
        require(sha256(path.read_bytes()).hexdigest() == args.sha256, "Queue changed during review")
        if not args.check:
            for name, data in outputs.items():
                with Path(name).open("xb") as stream:
                    stream.write(data)
        print(json.dumps({name: sha256(content).hexdigest() for name, content in outputs.items()}, sort_keys=True))
    except Invalid as err:
        parser.exit(2, str(err)+"\n")
    except (OSError, ValueError, TypeError, KeyError, RecursionError, ArithmeticError):
        parser.exit(2, "Unexpected or inaccessible input or output.\n")


if __name__ == "__main__":
    main()
