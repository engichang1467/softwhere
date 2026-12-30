"""Offline Issue #86 teaching fixture. No human records, files, API or release path."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

VERSION = "softwhere.synthetic.v1"
SEATS = ("fixture-a", "fixture-b")
CHOICES = {
    "describe": ("neither", "fine", "location", "both"),
    "locate": ("unique", "multiple", "unidentifiable", "invalid"),
    "verify": ("accept", "multiple", "unidentifiable", "mismatch", "invalid"),
}
STAGES = tuple(CHOICES)


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def original_pixel(point: tuple[int, int], display: tuple[int, int], source: tuple[int, int],
                   *, clockwise: int) -> tuple[int, int]:
    """Invert an uncropped, scaled clockwise display using integer pixel centers."""
    for pair in (point, display, source):
        if type(pair) is not tuple or len(pair) != 2 or any(type(v) is not int for v in pair):
            raise ValueError("expected an integer pair")
    if min(*display, *source) < 1 or not all(0 <= p < d for p, d in zip(point, display)):
        raise ValueError("outside canvas")
    if type(clockwise) is not int or clockwise not in (0, 90, 180, 270):
        raise ValueError("explicit clockwise rotation required")
    # Undo the rotation on pixel centers before flooring. Reflecting a
    # floored source index assigns exact boundaries to the wrong pixel.
    x, y = point
    width, height = display
    for _ in range(clockwise // 90):
        x, y = y, width - 1 - x
        width, height = height, width
    return ((2 * x + 1) * source[0] // (2 * width),
            (2 * y + 1) * source[1] // (2 * height))


@dataclass(frozen=True)
class Target:
    photo: int
    text: str
    pixels: tuple[str, ...]
    box: tuple[int, int, int, int]

    @property
    def size(self):
        return len(self.pixels[0]), len(self.pixels)

    def contains(self, xy):
        # The synthetic masks fill their half-open boxes exactly.
        left, top, right, bottom = self.box
        return left <= xy[0] < right and top <= xy[1] < bottom


def scenes():
    """One target per photo on the first pass, then each photo's companion."""
    blank = "." * 12
    single = (blank,) + ("..XXX..OOO..",) * 3 + (blank,) * 2
    repeated = (blank,) + ("..XXX..XXX..",) * 3 + (blank,) * 2
    left, right = (2, 1, 5, 4), (7, 1, 10, 4)
    return (
        Target(0, "the small striped cup on the left", single, left),
        Target(1, "the striped cup", repeated, left),
        Target(0, "the plain cup", single, right),
        Target(1, "the cup on the right", repeated, right),
    )


@dataclass(frozen=True)
class Vote:
    ticket: str
    seat: str
    stage: str
    choice: str
    point: tuple[int, int] | None = None
    display: tuple[int, int] | None = None
    clockwise: int | None = None
    origin: str = "synthetic"
    schema: str = VERSION

    @property
    def key(self):
        return self.ticket, self.seat, self.stage

    def mapped(self, size):
        if self.stage == "locate" and self.choice == "unique":
            return original_pixel(self.point, self.display, size, clockwise=self.clockwise)
        if any(v is not None for v in (self.point, self.display, self.clockwise)):
            raise ValueError("only unique Locate decisions carry a click")
        return None


class Journal:
    """Simulate the custodian. Only next_card() output is reviewer-facing."""

    def __init__(self, seed=42):
        if type(seed) is not int:
            raise ValueError("integer seed required")
        targets = scenes()
        self.manifest = digest([VERSION, seed, SEATS, CHOICES, [asdict(t) for t in targets]])
        self._targets = {digest([self.manifest, i])[:24]: t for i, t in enumerate(targets)}
        self._votes = {}

    @property
    def revision(self):
        return len(self._votes)

    @property
    def stage(self):
        for stage in STAGES:
            if any((ticket, seat, stage) not in self._votes
                   for ticket in self._targets for seat in SEATS):
                return stage
        return None

    def next_card(self, seat, stage):
        if seat not in SEATS:
            raise ValueError("unknown seat")
        if stage not in STAGES or stage != self.stage:
            raise ValueError("stage locked")
        ticket = next((t for t in self._targets if (t, seat, stage) not in self._votes), None)
        if ticket is None:
            raise ValueError("waiting for other seat")
        t = self._targets[ticket]
        card = dict(ticket=ticket, text=t.text)
        if stage != "describe":
            card.update(pixels=t.pixels, original_size=t.size)
        if stage == "verify":
            vote = self._votes[ticket, seat, "locate"]
            card.update(previous=vote.choice, original_click=vote.mapped(t.size), mask_box=t.box)
        return card

    def submit(self, vote, *, revision):
        if type(vote) is not Vote or vote.schema != VERSION or vote.origin != "synthetic":
            raise ValueError("only synthetic votes for this version")
        if any(type(s) is not str for s in (*vote.key, vote.choice)):
            raise ValueError("invalid fields")
        if vote.ticket not in self._targets or vote.choice not in CHOICES.get(vote.stage, ()):
            raise ValueError("invalid ticket or choice")
        # Validate every value before equality: False must not alias pixel coordinate 0.
        vote.mapped(self._targets[vote.ticket].size)
        if type(revision) is not int or not 0 <= revision <= self.revision:
            raise ValueError("invalid revision")
        if vote.key in self._votes:
            if self._votes[vote.key] != vote:
                raise ValueError("conflicting duplicate")
            return False
        if revision != self.revision:
            raise ValueError("stale revision")
        card = self.next_card(vote.seat, vote.stage)
        if vote.ticket != card["ticket"]:
            raise ValueError("out of order")
        if vote.stage == "verify" and vote.choice == "accept" and card["previous"] != "unique":
            raise ValueError("cannot upgrade after reveal")
        self._votes[vote.key] = vote
        return True

    def _entry(self, vote):
        size = self._targets[vote.ticket].size
        return dict(event_id=digest([self.manifest, vote.key]), original_size=size,
                    original_click=vote.mapped(size), response=asdict(vote))

    def snapshot(self):
        """Private audit data for the synthetic custodian, never a reviewer card."""
        return dict(manifest=self.manifest, events=[self._entry(v) for v in self._votes.values()])

    @classmethod
    def restore(cls, seed, snapshot, expected_digest):
        if (type(snapshot) is not dict or set(snapshot) != {"manifest", "events"}
                or type(snapshot["events"]) is not list or digest(snapshot) != expected_digest):
            raise ValueError("invalid snapshot or digest")
        journal = cls(seed)
        if snapshot["manifest"] != journal.manifest:
            raise ValueError("incompatible manifest")
        for row in snapshot["events"]:
            try:
                data = row["response"].copy()
                for name in ("point", "display"):
                    if data[name] is not None:
                        data[name] = tuple(data[name])
                vote = Vote(**data)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("malformed or extra response fields") from exc
            if not journal.submit(vote, revision=journal.revision):
                raise ValueError("duplicate event in journal")
            if digest(row) != digest(journal._entry(vote)):
                raise ValueError("changed event or geometry")
        return journal

    def reconciliation(self):
        """Count a target once even if multiple seats or reasons flag it."""
        if self.stage is not None:
            raise ValueError("incomplete review")
        flags, photos, outside = {}, set(), 0
        for ticket, target in self._targets.items():
            reasons = set()
            for stage in STAGES:
                choices = {self._votes[ticket, seat, stage].choice for seat in SEATS}
                if len(choices) > 1:
                    reasons.add("disagree_" + stage)
            for seat in SEATS:
                point = self._votes[ticket, seat, "locate"].mapped(target.size)
                if self._votes[ticket, seat, "verify"].choice != "accept":
                    reasons.add("nonacceptance")
                elif not target.contains(point):
                    reasons.add("off_mask")
                    outside += 1
            if reasons:
                flags[ticket] = sorted(reasons)
                photos.add(target.photo)
        return dict(flagged_targets=len(flags), flagged_photos=len(photos),
                    accepted_clicks_outside=outside,
                    reasons={r: sum(r in items for items in flags.values())
                             for r in sorted({r for items in flags.values() for r in items})})


class MockBilling:
    """In-memory idempotency exercise only. No provider, credential or vote."""

    def __init__(self):
        self._receipts = {}

    @property
    def count(self):
        return len(self._receipts)

    def record(self, key, request):
        if type(key) is not str or not key.strip():
            raise ValueError("empty idempotency key")
        identity = digest(request)
        if key in self._receipts:
            if self._receipts[key] != identity:
                raise ValueError("changed mock payload")
            return False
        self._receipts[key] = identity
        return True
