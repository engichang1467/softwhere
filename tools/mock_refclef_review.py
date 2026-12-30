"""Run the mock-only Luna/Astra synthetic review, with no external inputs."""

import argparse
import json
from typing import NoReturn

from textaware.mock_review import FULL_BUDGET, MockReview
from textaware.review_contract import digest, scenes


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse includes raw, possibly sensitive arguments in its default errors.
        self.exit(2, "Invalid arguments. Use --synthetic [--seed INTEGER] [--check].\n")


def exercise(seed: int, *, check: bool = False) -> dict:
    review = MockReview(seed)
    plan = (("luna", "describe"), ("luna", "locate"), ("astra", "locate"), ("luna", "verify"))
    retries = 0
    for provider, stage in plan:
        for i in range(len(scenes())):
            if provider == "astra" and i == 3:
                # Seven of eight blind decisions. Preserve this boundary across a restart.
                saved = review.snapshot()
                review = MockReview.restore(seed, json.loads(json.dumps(saved)), digest(saved))
                try:
                    review.request("luna", "verify", 0)
                except ValueError as exc:
                    if str(exc) != "blind phase incomplete":
                        raise
                else:
                    raise RuntimeError("early reference disclosure")
            card = review.request(provider, stage, i)
            receipt = review.submit(card)
            pin = digest(review.snapshot())
            if review.submit(card) != receipt or pin != digest(review.snapshot()):
                raise RuntimeError("retry changed the mock ledger")
            retries += 1

    snapshot = review.snapshot()
    if check:
        # Replay the saved ledger, including every retry, without a second dispatch.
        pin = digest(snapshot)
        resumed = MockReview.restore(seed, json.loads(json.dumps(snapshot)), pin)
        for provider, stage in plan:
            for i in range(len(scenes())):
                resumed.submit(resumed.request(provider, stage, i))
        if digest(resumed.snapshot()) != pin or resumed.reconciliation() != review.reconciliation():
            raise RuntimeError("mock replay changed the result")
    receipts = snapshot["receipts"]
    audit = review.reconciliation()
    billed = sum(r["billed_cost"] for r in receipts)
    if (len(receipts) != 16 or retries != 16 or review.mock_invocations != 16
            or review.invocation_units != FULL_BUDGET or review.spent_units != FULL_BUDGET or billed
            or audit != dict(flagged_targets=3, off_mask_points=1, disagreements=3,
                             locate_abstentions=3, nonacceptances=2)):
        raise RuntimeError("unexpected mock review result")
    return dict(source="mock", synthetic=True, seed=seed, mock_receipts=len(receipts),
                mock_invocations=review.mock_invocations,
                mock_invocation_units=review.invocation_units,
                astra_rechecks=sum(r["provider"] == "astra" for r in receipts),
                budget_units=FULL_BUDGET, mock_cost_units=review.spent_units, billed_cost=billed,
                real_calls=0, provider_calls=0, real_photos=0, human_votes=0, approvals=0,
                training_updates=0, released=False, unchanged_retries=retries,
                manifest_sha256=snapshot["manifest"], ledger_sha256=digest(snapshot), **audit)


def main(argv: list[str] | None = None) -> None:
    parser = _Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true",
                        help="Check deterministic ledger replay.")
    args = parser.parse_args(argv)
    result = exercise(args.seed, check=args.check)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
