"""Machine-only Issue #86 exercise. All inputs and prices are synthetic.

The custodian owns the roster and ledger. Only a reconstructed request reaches
the scripted responder. A mock lock never unlocks a human journal or a panel.
"""

from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Literal, Mapping, NotRequired, Self, TypedDict

from textaware.review_contract import CHOICES, Journal, digest, original_pixel, scenes

Provider = Literal["luna", "astra"]
Stage = Literal["describe", "locate", "verify"]
Point = tuple[int, int]
Job = tuple[Provider, Stage, int]


class Card(TypedDict):
    """Per-stage subset enforced by MockReview.request and submit."""

    request_id: str
    text: str
    pixels: NotRequired[tuple[str, ...]]
    original_size: NotRequired[Point]
    previous: NotRequired[str]
    original_click: NotRequired[Point | None]
    mask_box: NotRequired[tuple[int, int, int, int]]


SCHEMA = "softwhere.mock-review.v2"
# Fictional integer units per request, with no monetary conversion.
_PRICES: dict[tuple[Provider, Stage], int] = {
    ("luna", "describe"): 1, ("luna", "locate"): 2,
    ("astra", "locate"): 3, ("luna", "verify"): 1,
}
_TARGETS = scenes()
FULL_BUDGET = len(_TARGETS) * sum(_PRICES.values())


@dataclass(frozen=True, slots=True)
class Answer:
    choice: str
    confidence_pct: int
    point: Point | None = None
    # Fixed-choice probability mass in CHOICES[stage] order, in whole percent.
    class_pct: tuple[int, ...] = ()

    def validate(self, stage: Stage, card: Card) -> None:
        options = CHOICES[stage]
        if type(self.choice) is not str or self.choice not in options:
            raise ValueError("unknown choice")
        if type(self.confidence_pct) is not int or not 0 <= self.confidence_pct <= 100:
            raise ValueError("invalid confidence")
        if type(self.class_pct) is not tuple:
            raise ValueError("invalid distribution")
        if stage == "locate" and self.choice == "unique":
            # Stored pixels only. Display and original coincide, without cropping.
            size = card["original_size"]
            original_pixel(self.point, size, size, clockwise=0)
        elif self.point is not None:
            raise ValueError("only unique Locate has a point")
        if stage == "locate":
            if self.class_pct:
                raise ValueError("unexpected Locate distribution")
            return
        p = self.class_pct
        if (len(p) != len(options) or any(type(x) is not int or x < 0 for x in p)
                or sum(p) != 100 or max(p) != self.confidence_pct
                or p.count(self.confidence_pct) != 1
                or p[options.index(self.choice)] != self.confidence_pct):
            raise ValueError("invalid distribution")
        if stage == "verify" and card["previous"] != "unique" and self.choice != card["previous"]:
            raise ValueError("cannot replace abstention")


@dataclass(frozen=True, slots=True)
class Receipt:
    request_id: str
    request_sha256: str
    provider: Provider
    stage: Stage
    answer: Answer
    mock_units: int
    origin: str = field(default="mock", init=False)
    schema: str = field(default=SCHEMA, init=False)
    billed_cost: int = field(default=0, init=False)


# Scripted independently by wording. No reference, other response or score is
# used to generate either blind point. Recheck both whole synthetic scenes.
_TEXTS = tuple(t.text for t in _TARGETS)
_LUNA = (Answer("unique", 96, (3, 2)), Answer("multiple", 81),
         Answer("unidentifiable", 35), Answer("unique", 92, (3, 2)))
_ASTRA = (Answer("unique", 90, (3, 2)), Answer("invalid", 40),
          Answer("unique", 86, (8, 2)), Answer("unique", 97, (8, 2)))


def _fixture_answer(provider: Provider, stage: Stage, index: int) -> Answer:
    """Pure expectation for one known synthetic job, including during restore."""
    if stage == "locate":
        return (_ASTRA if provider == "astra" else _LUNA)[index]
    if stage == "describe":
        choice = ("both", "fine", "fine", "location")[index]
    else:
        choice = ("accept", "multiple", "unidentifiable", "accept")[index]
    options = CHOICES[stage]
    other = 15 if index == 1 else 2
    confidence = 100 - other * (len(options) - 1)
    return Answer(choice, confidence, class_pct=tuple(
        confidence if item == choice else other for item in options
    ))


def _respond(provider: Provider, stage: Stage, card: Mapping[str, object]) -> Answer:
    """The single mock dispatch boundary. Receives only immutable visible data."""
    text = card["text"]
    if type(text) is not str:
        raise ValueError("invalid synthetic text")
    return _fixture_answer(provider, stage, _TEXTS.index(text))


class MockReview:
    """One serial synthetic session. All four targets share one blind lock."""

    def __init__(self, seed: int = 42, *, budget_units: int = FULL_BUDGET):
        if type(budget_units) is not int or budget_units < 0:
            raise ValueError("invalid mock budget")
        self._budget = budget_units
        self._manifest = Journal(seed).manifest
        self._jobs: dict[str, Job] = {}
        self._ids: dict[Job, str] = {}
        for provider, stage in _PRICES:
            for i in range(len(_TARGETS)):
                job = provider, stage, i
                # Only the private ledger binds the reference-bearing manifest.
                # The seed separates sessions. All answers are fixed.
                key = digest([SCHEMA, seed, job])
                if key in self._jobs:
                    raise ValueError("request ID collision")
                self._jobs[key] = job
                self._ids[job] = key
        self._receipts: dict[str, Receipt] = {}
        self._invocations: dict[str, int] = {}

    @property
    def mock_invocations(self) -> int:
        return len(self._invocations)

    @property
    def invocation_units(self) -> int:
        return sum(self._invocations.values())

    def _reserve(self, key: str) -> None:
        """One attempt per ID. Rejected responses use capacity but earn no receipt."""
        if key in self._invocations:
            raise ValueError("duplicate or rejected mock invocation")
        provider, stage, _ = self._jobs[key]
        units = _PRICES[provider, stage]
        if self.invocation_units + units > self._budget:
            raise ValueError("mock budget exceeded")
        self._invocations[key] = units

    @property
    def spent_units(self) -> int:
        return sum(r.mock_units for r in self._receipts.values())

    def _complete(self, stage: Stage) -> bool:
        return all(key in self._receipts for key, job in self._jobs.items() if job[1] == stage)

    def request(self, provider: Provider, stage: Stage, index: int) -> Card:
        """Create a fresh provider view. Indices, seat IDs and tickets stay local."""
        if (type(provider) is not str or type(stage) is not str or type(index) is not int
                or (provider, stage, index) not in self._ids):
            raise ValueError("unknown mock job")
        if stage != "describe" and not self._complete("describe"):
            raise ValueError("Describe incomplete")
        if stage == "verify" and not self._complete("locate"):
            raise ValueError("blind phase incomplete")
        target = _TARGETS[index]
        card = Card(request_id=self._ids[provider, stage, index], text=target.text)
        if stage != "describe":
            card.update(pixels=target.pixels, original_size=target.size)
        if stage == "verify":
            previous = self._receipts[self._ids["luna", "locate", index]].answer
            card.update(previous=previous.choice, original_click=previous.point,
                        mask_box=target.box)
        return card

    def submit(self, card: Card) -> Receipt:
        """Rebuild the exact permitted fields and values, including on retries."""
        if type(card) is not dict or type(key := card.get("request_id")) is not str:
            raise ValueError("expected a mock request")
        if key not in self._jobs:
            raise ValueError("unknown mock request")
        provider, stage, index = self._jobs[key]
        expected = self.request(provider, stage, index)
        # JSON fingerprints distinguish True from 1 and 2.0 from 2. Reconstruct
        # instead of forwarding caller-owned data, including nested containers.
        identity = digest(expected)
        if card.keys() != expected.keys():
            raise ValueError("changed mock request fields")
        try:
            incoming = digest(card)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid mock request encoding") from exc
        if incoming != identity:
            raise ValueError("changed mock request")
        if key in self._receipts:
            prior = self._receipts[key]
            if prior.request_sha256 != identity:
                raise ValueError("request ID collision")
            return prior
        self._reserve(key)
        # All nested values on the custodian's card are immutable scalars or tuples.
        # Never validate an answer against a mapping owned by the responder.
        view = MappingProxyType(expected.copy())
        try:
            answer = _respond(provider, stage, view)
        except (TypeError, AttributeError) as exc:
            raise ValueError("invalid mock responder operation") from exc
        receipt = self._receipt(expected, answer)
        if answer != _fixture_answer(provider, stage, index):
            raise ValueError("unexpected fixture answer")
        self._receipts[key] = receipt
        return receipt

    def _receipt(self, expected: Card, answer: Answer) -> Receipt:
        key = expected["request_id"]
        provider, stage, _ = self._jobs[key]
        if type(answer) is not Answer:
            raise ValueError("unexpected response schema")
        answer.validate(stage, expected)
        return Receipt(key, digest(expected), provider, stage, answer, self._invocations[key])

    def snapshot(self) -> dict:
        """Private machine ledger only. Never retain rejected response contents."""
        return dict(schema=SCHEMA, manifest=self._manifest, budget_units=self._budget,
                    receipts=[asdict(r) for r in self._receipts.values()],
                    failed_requests=[k for k in self._invocations if k not in self._receipts])

    @classmethod
    def restore(cls, seed: int, snapshot: dict, expected_digest: str,
                *, budget_units: int = FULL_BUDGET) -> Self:
        """Validate recorded attempts using pure fixture data. Never dispatch."""
        review = cls(seed, budget_units=budget_units)
        if (type(snapshot) is not dict or type(snapshot.get("receipts")) is not list
                or type(snapshot.get("failed_requests")) is not list
                or digest(snapshot) != expected_digest):
            raise ValueError("invalid ledger or digest")
        if (snapshot.get("schema") != SCHEMA or snapshot.get("manifest") != review._manifest
                or snapshot.get("budget_units") != budget_units):
            raise ValueError("changed ledger")

        for row in snapshot["receipts"]:
            if type(row) is not dict or type(key := row.get("request_id")) is not str:
                raise ValueError("invalid receipt")
            if key not in review._jobs:
                raise ValueError("unknown receipt")
            job = review._jobs[key]
            card = review.request(*job)
            review._reserve(key)
            receipt = review._receipt(card, _fixture_answer(*job))
            if digest(asdict(receipt)) != digest(row):
                raise ValueError("changed receipt")
            review._receipts[key] = receipt
        for key in snapshot["failed_requests"]:
            if type(key) is not str or key not in review._jobs:
                raise ValueError("unknown failed request")
            review.request(*review._jobs[key])  # Enforce the same global lock on failures.
            review._reserve(key)
        if digest(review.snapshot()) != expected_digest:
            raise ValueError("changed ledger")
        return review

    def reconciliation(self) -> dict[str, int]:
        if not self._complete("verify"):
            raise ValueError("incomplete review")
        flagged = outside = disagreements = abstentions = nonacceptances = 0
        for i, target in enumerate(_TARGETS):
            luna, astra = (self._receipts[self._ids[p, "locate", i]].answer
                           for p in ("luna", "astra"))
            verify = self._receipts[self._ids["luna", "verify", i]].answer
            disagree = (luna.choice, luna.point) != (astra.choice, astra.point)
            missed = sum(a.point is not None and not target.contains(a.point)
                         for a in (luna, astra))
            abstentions += sum(a.choice != "unique" for a in (luna, astra))
            disagreements += disagree
            outside += missed
            nonacceptances += verify.choice != "accept"
            flagged += bool(disagree or missed or verify.choice != "accept")
        return dict(flagged_targets=flagged, off_mask_points=outside, disagreements=disagreements,
                    locate_abstentions=abstentions, nonacceptances=nonacceptances)
