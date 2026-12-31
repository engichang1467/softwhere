"""Reprice machine receipts and reconstruct the routing union independently."""

from collections import Counter
import hashlib
import json
import sqlite3
from pathlib import Path

# Integer nanodollars per token:
# ordinary input, cached input, cache write, output
RATES = {
    "luna":  (100, 10, 125, 500),
    "astra": (8000, 400, 10000, 40000),
}
CAP = 200_000_000_000


def reprice(role: str, stage: str, *, inputs: int,
            cached: int, cache_writes: int, outputs: int,
            reasoning: int = 0) -> int:
    """Price one normalized receipt, returning integer nanodollars."""
    if role not in RATES or stage not in ("describe", "locate", "verify"):
        raise ValueError("unknown role or stage")

    counts = (inputs, cached, cache_writes, outputs, reasoning)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("invalid token count")
    if inputs == 0 or cached + cache_writes > inputs or reasoning > outputs:
        raise ValueError("inconsistent usage")

    ordinary = inputs - cached - cache_writes
    fresh, read, write, out = RATES[role]
    decisions = role == "luna" and stage != "locate"

    return (ordinary * fresh + cached * read
            + cache_writes * write
            + (0 if decisions else outputs * out))


def check_exposure(settled: int, permanent: int, pending: int) -> int:
    amounts = (settled, permanent, pending)
    if any(type(n) is not int or n < 0 for n in amounts):
        raise ValueError("invalid debit")
    exposure = sum(amounts)
    if exposure > CAP:
        raise ValueError("study cap exceeded")
    return exposure


def replay_routes(pairs):
    from fractions import Fraction

    names = ("nonunique", "low_confidence", "low_margin", "near", "route")
    counts = dict.fromkeys(names, 0)
    flags = []

    def screen(row, w, h):
        d, loc = row["describe"], row["locate"]
        unique = loc["choice"] == "unique"
        x, y = loc["x"], loc["y"]

        if unique:
            if (type(x) is not int or type(y) is not int
                    or x not in range(w) or y not in range(h)):
                raise ValueError("Invalid point")
        elif (loc["choice"] not in ("multiple", "unidentifiable", "invalid")
              or x is not None or y is not None):
            raise ValueError("Invalid abstention")

        if d["choice"] == "tie":
            low_confidence, low_margin = d["confidence"] < .80, True
        else:
            p = d["probabilities"]
            if set(p) != {"neither", "fine", "location", "both"}:
                raise ValueError("Invalid Describe distribution")
            values = sorted(Fraction(str(v)) for v in p.values())
            confidence = Fraction(str(d["confidence"]))
            if not (0 <= confidence <= 1 and 0 <= values[0]
                    and values[-1] <= 1 and d["choice"] in p
                    and Fraction(str(p[d["choice"]])) == values[-1]
                    and values[-1] > values[-2]):
                raise ValueError("Invalid Describe result")
            low_confidence = confidence < Fraction(4, 5)
            low_margin = values[-1] - values[-2] < Fraction(1, 4)

        return (not unique, low_confidence, low_margin), (
            (x, y) if unique else None
        )

    for a, b in pairs:
        w, h = a["width"], a["height"]
        if any(type(v) is not int or v <= 0
               for v in (w, h, b["width"], b["height"])):
            raise ValueError("Invalid dimensions")
        if (w, h) != (b["width"], b["height"]):
            raise ValueError("Inconsistent photo dimensions")

        fa, pa = screen(a, w, h)
        fb, pb = screen(b, w, h)
        near = False
        if pa is not None and pb is not None:
            dx, dy = pa[0] - pb[0], pa[1] - pb[1]
            near = 10000 * (dx * dx + dy * dy) <= 9 * (w * w + h * h)

        pair_flags = []
        for base in (fa, fb):
            values = (*base, near, any(base) or near)
            result = dict(zip(names, values))
            pair_flags.append(result)
            for name, value in result.items():
                counts[name] += value
        flags.append(tuple(pair_flags))

    return flags, counts


def verify_log(filename, expected, total_prompts=7776):
    conn = sqlite3.connect(filename.resolve().as_uri() + "?mode=ro", uri=True)
    pending, paid, peak, chain = {}, 0, 0, ""
    losses, reserve_pins, permanent = {}, {}, 0
    refusal_counts = Counter()
    actions, expense, inputs, outputs, revisions = Counter(), Counter(), Counter(), Counter(), {}
    timeline, blind, finish, seen, serial = [], 0, 0, set(), 0
    for n, data, head in conn.execute("SELECT n,data,chain FROM events ORDER BY n"):
        v = json.loads(data)
        serial += 1
        packet = json.dumps([n, chain, v], allow_nan=False, sort_keys=True, separators=(",", ":"))
        if n != serial or head != hashlib.sha256(packet.encode()).hexdigest() or finish:
            raise ValueError("history mismatch")
        previous, chain = chain, head
        event = v["event"]
        if event == "init":
            if n != 1 or not v["study"]:
                raise ValueError("bad genesis")
            continue
        if event in ("blind", "done"):
            if pending or (event == "blind") != (blind == 0):
                raise ValueError("invalid lock")
            if event == "blind":
                blind = len(seen)
                if actions["luna_describe"] != total_prompts or actions["luna_locate"] != total_prompts:
                    raise ValueError("missing Luna")
                if actions["astra_describe"] != actions["astra_locate"]:
                    raise ValueError("missing recheck")
            else:
                finish = len(seen)
            continue
        key = v["key"]
        if event == "verify_refusal":
            if (set(pending) != {key} or not blind or key in losses or key in seen
                    or v["reservation"] != reserve_pins[key] or v["previous"] != previous
                    or v["authorization"] != 8226154198 or v["cause"] != "RefusalError"):
                raise ValueError("invalid Verify refusal")
            r, s, _, hold, _ = pending.pop(key)
            if s != "verify":
                raise ValueError("blind exception")
            permanent += hold
            seen.add(key)
            actions[r+"_verify"] += 1
            refusal_counts[r+"_verify"] += 1
        elif event == "transport_loss":
            if (set(pending) != {key} or v["previous"] != previous or key in losses
                    or v["reservation"] != reserve_pins[key] or len(losses) >= 10
                    or v["authorization"] != 8224683877):
                raise ValueError("invalid loss")
            losses[key] = (reserve_pins[key], pending.pop(key))
            permanent += losses[key][1][3]
        elif event == "reserve":
            if key in losses:
                prior, (role, stage, req, hold, url) = losses[key]
                if (v.get("replaces"), v["role"], v["stage"], v["request"], v["endpoint"]) != (
                        prior, role, stage, req, url):
                    raise ValueError("misbound replacement")
            elif set(losses) - seen:
                raise ValueError("outstanding replacement")
            reserve_pins[key] = hashlib.sha256(data).hexdigest()
            r, s = v["role"], v["stage"]
            if key in seen or key in pending or (s == "verify") != bool(blind):
                raise ValueError("duplicate or early dispatch")
            hold = 8192000 if r == "luna" and s != "locate" else (
                1536000 if r == "luna" else 122880000)
            pending[key] = (r, s, v["request"], hold, v["endpoint"])
        elif event == "receipt":
            r, s, payload, hold, endpoint = pending.pop(key)
            if v["request"] != payload or revisions.setdefault(r+endpoint, v["model"]) != v["model"]:
                raise ValueError("request or revision drift")
            seen.add(key)
            validate_normalized(r, s, v["answer"])
            u = v["usage"]
            a = u["input_tokens"]
            extra = u["input_tokens_details"]
            read, write = ((extra["cached_tokens"], extra["cache_write_tokens"]) if
                           len(extra) == 2 else (0, a))
            b = u["output_tokens"]
            actual = reprice(r, s, inputs=a, cached=read, cache_writes=write, outputs=b,
                             reasoning=u.get("output_tokens_details", {}).get("reasoning_tokens", 0))
            if not 0 < actual == v["nano"] <= hold:
                raise ValueError("billing mismatch")
            paid += actual
            group = r + "_" + s
            actions[group] += 1
            expense[group] += actual
            inputs[group] += a
            outputs[group] += b
        else:
            raise ValueError("unrecognized event")
        exposure = check_exposure(paid, permanent, sum(t[3] for t in pending.values()))
        peak = max(peak, exposure)
        if event == "receipt" and len(seen) % 200 == 0:
            timeline.append([len(seen), paid, peak])
    conn.close()
    if pending or chain != expected or not serial:
        raise ValueError("ledger shortfall")
    timeline.append([len(seen), paid, peak])
    return dict(refusals=dict(refusal_counts), permanent_nano=permanent, lost=len(losses), replaced=len(set(losses)&seen), counts=actions, costs=expense, inputs=inputs, outputs=outputs, models=revisions,
                settled_nano=paid, peak_nano=peak, curve=timeline, locked=blind, finished=finish)



def audit(panel, review, ledger):
    """Second aggregation using direct COCO indexing and exact routing boundaries."""
    from collections import defaultdict
    from pycocotools import mask as coco
    from textaware.review_panel import routing
    from textaware.review_provider import _require

    answers = review.answers
    book = review.book
    n = len(panel.ids)
    report = verify_log(ledger, book.chain, n)
    _require((book.prices, book.peak) == (report["settled_nano"], report["peak_nano"]),
             "inconsistent ledger totals")
    _require(report["permanent_nano"] == getattr(book, "permanent", 0)
             and sum(report["refusals"].values()) == len(getattr(book, "refusals", [])),
             "uncertain debit mismatch")
    if report["counts"]["luna_locate"] != n:
        return report
    pairs = []
    for j, row in enumerate(panel.rows):
        w, h = row["size"]
        pairs.append([dict(width=w, height=h, describe=answers[i, "luna", "describe"],
                           locate=answers[i, "luna", "locate"]) for i in (2*j, 2*j+1)])
    independent, counts = replay_routes(pairs)
    auto = routing(panel, answers)
    routes = set()
    for i, flags in enumerate(f for pair in independent for f in pair):
        _require(auto[i] == {("close_pair" if k == "near" else k): v
                              for k, v in flags.items() if k != "route"}, "flag mismatch")
        if flags["route"]:
            routes.add(i)
    _require(review.routes == routes, "routed set changed")
    report["routing"] = counts
    if book.seal:
        _require(report["locked"] == 2*(n + len(routes)), "incomplete seal")
    if not book.done:
        return report

    _require(report["finished"] == 3*(n + len(routes)), "incomplete final history")
    totals = defaultdict(Counter)
    transitions = defaultdict(Counter)
    agreements, patterns, errors, breakdown = (Counter() for _ in range(4))
    kept = []
    wording, size = defaultdict(Counter), defaultdict(Counter)
    for i, recorded in enumerate(review.decisions()):
        side = i % 2
        row = panel.rows[i // 2]
        assigned = ("luna", "astra") if i in routes else ("luna",)
        masks = [coco.decode(rle) for rle in row["masks"]]
        reasons = []
        eligibility = {}
        for role in assigned:
            d, loc, v = (answers[i, role, s] for s in ("describe", "locate", "verify"))
            hit = "no_point"
            if loc["choice"] == "unique":
                x, y = loc["x"], loc["y"]
                _require(0 <= x < row["size"][0] and 0 <= y < row["size"][1],
                         "invalid native pixel")
                hits = [bool(m[y, x]) for m in masks]
                _require(sum(hits) <= 1, "multiple mask hits")
                hit = "neither" if not any(hits) else ("own" if hits[side] else "companion")
            take = d["choice"] != "tie" and hit == "own" and v["choice"] == "accept"
            _require(recorded[role] == (d["choice"], loc["choice"], v["choice"], hit, take),
                     "outcome discrepancy")
            eligibility[role] = take
            for stage, value in (("describe", d["choice"]), ("locate", loc["choice"]),
                                 ("verify", v["choice"]), ("placement", hit)):
                totals[role + "_" + stage][value] += 1
            transitions[role][hit + "/" + v["choice"]] += 1
            if hit != "own":
                reasons.append(role + "_" + hit)
            if v["choice"] != "accept":
                reasons.append(role + "_verify_" + v["choice"])
            if d["choice"] == "tie":
                reasons.append(role + "_describe_tie")
            if v["choice"] == "accept" and hit != "own":
                errors[role + "_marked_without_hit"] += 1
        if i in routes:
            for s in ("describe", "locate", "verify"):
                agreements[s] += (answers[i, "luna", s]["choice"] == answers[i, "astra", s]["choice"]
                                  and answers[i, "luna", s]["choice"] != "withheld_refusal")
            agreements["eligibility"] += eligibility["luna"] == eligibility["astra"]
            patterns["/".join("pass" if eligibility[k] else "hold" for k in assigned)] += 1
        take = all(eligibility.values())
        _require(take == (not reasons), "inconsistent disposition")
        kept.append(take)
        errors.update(reasons)
        breakdown["routed" if i in routes else "unrouted"] += take
        label = "pass" if take else "hold"
        wording[answers[i, "luna", "describe"]["choice"]][label] += 1
        area = masks[side].mean()
        group = "under_1" if area < .01 else ("1_to_10" if area < .1 else "10_plus")
        size[group][label] += 1
    photos = Counter(str(int(a) + int(b)) for a, b in zip(kept[::2], kept[1::2], strict=True))
    _require(sum(photos.values()) == len(panel.rows) and
             sum(kept) == photos["1"] + 2 * photos["2"], "pair shortfall")
    report.update(stages=totals, transitions=transitions, agreement=agreements,
                  paired=patterns, flags=errors, qualified=breakdown, words=wording,
                  sizes=size, accepted=sum(kept), withheld=n-sum(kept), photo_passes=photos)
    return report



def validate_normalized(role, stage, answer):
    """Check the stored fields independently of the live parser."""
    from fractions import Fraction

    labels = {
        "describe": ("neither", "fine", "location", "both"),
        "locate": ("unique", "multiple", "unidentifiable", "invalid"),
        "verify": ("accept", "multiple", "unidentifiable", "mismatch", "invalid"),
    }[stage]
    if set(answer) != {"choice", "probabilities", "confidence", "x", "y"}:
        raise ValueError("unknown fields")
    choice = answer["choice"]
    if role == "luna" and stage != "locate":
        values = answer["probabilities"]
        if set(values) != set(labels):
            raise ValueError("wrong choices")
        confidence = answer["confidence"]
        if any(type(v) not in (int, float) or not 0 <= v <= 1
               for v in [confidence, *values.values()]):
            raise ValueError("invalid distribution")
        if abs(sum(Fraction(str(v)) for v in values.values()) - 1) > Fraction(1, 100000):
            raise ValueError("bad probability mass")
        top = [k for k in values if values[k] == max(values.values())]
        if choice != (top[0] if len(top) == 1 else "tie"):
            raise ValueError("non-maximal choice")
    elif choice not in labels or answer["confidence"] is not None or answer["probabilities"] is not None:
        raise ValueError("unknown response")
    if choice == "unique":
        if any(type(answer[t]) is not int or answer[t] < 0 for t in ("x", "y")):
            raise ValueError("missing click")
    elif answer["x"] is not None or answer["y"] is not None:
        raise ValueError("unexpected click")


def exposure_only(ledger):
    """Read a consistent snapshot even after interruption. No recovery authority."""
    conn = sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)
    holds = {}
    settled = 0
    seen = set()
    lost = set()
    permanent = 0
    prev = ""
    total = 0
    try:
        for n, raw, tip in conn.execute("SELECT n,data,chain FROM events ORDER BY n"):
            total += 1
            row = json.loads(raw)
            wire = json.dumps([n, prev, row], allow_nan=False, sort_keys=True, separators=(",", ":"))
            if n != total or hashlib.sha256(wire.encode()).hexdigest() != tip:
                raise ValueError("invalid prefix")
            prev = tip
            event = row["event"]
            if event == "reserve":
                key = row["key"]
                if key in seen:
                    raise ValueError("duplicate")
                seen.add(key)
                if row["role"] == "astra":
                    holds[key] = 122880000
                else:
                    holds[key] = 1536000 if row["stage"] == "locate" else 8192000
            elif event == "verify_refusal":
                key = row["key"]
                if key in lost or row["authorization"] != 8226154198:
                    raise ValueError("invalid refusal")
                permanent += holds.pop(key)
            elif event == "transport_loss":
                key = row["key"]
                if key in lost or len(lost) >= 10 or row["authorization"] != 8224683877:
                    raise ValueError("invalid transport loss")
                lost.add(key)
                seen.remove(key)
                permanent += holds.pop(key)
            elif event == "receipt":
                amount = row["nano"]
                if type(amount) is not int or not 0 < amount <= holds.pop(row["key"]):
                    raise ValueError("invalid debit")
                settled += amount
            elif event not in ("init", "blind", "done"):
                raise ValueError("unknown event")
            check_exposure(settled, permanent, sum(holds.values()))
    finally:
        conn.close()
    if not total:
        raise ValueError("missing journal")
    return dict(reservations=len(seen)+len(lost), pending=len(holds), settled_nano=settled,
                permanent_nano=permanent,
                max_unsettled_nano=sum(holds.values()), maximum_nano=settled+permanent+sum(holds.values()))
