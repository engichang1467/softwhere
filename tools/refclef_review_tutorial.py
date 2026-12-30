"""Run the two-photo, credential-free synthetic exercise for Issue #86."""

import argparse
import json

from textaware.review_contract import Journal, MockBilling, SEATS, STAGES, Vote, digest, original_pixel


def exercise(seed):
    journal = Journal(seed)
    mock = MockBilling()
    rejected = []

    def reject(tag, reason, call):
        before = digest(journal.snapshot())
        try:
            call()
        except ValueError as exc:
            if str(exc) != reason or digest(journal.snapshot()) != before:
                raise RuntimeError("unexpected rejection or mutation: " + tag) from exc
            rejected.append(tag)
            return
        raise RuntimeError("unexpectedly accepted " + tag)

    first = SEATS[0]
    start = journal.next_card(first, "describe")
    if set(start) != {"ticket", "text"}:
        raise RuntimeError("Describe leaked information")
    if not mock.record("demo", start) or mock.record("demo", start):
        raise RuntimeError("mock replay would charge twice")
    reject("changed request", "changed mock payload", lambda: mock.record("demo", {}))
    reject("model vote", "only synthetic votes for this version", lambda: journal.submit(
        Vote(start["ticket"], first, "describe", "both", origin="machine"), revision=0))
    reject("outside display", "outside canvas",
           lambda: original_pixel((24, 2), (24, 12), (12, 6), clockwise=0))

    # Answers are scripted on synthetic inputs, independent of the reference overlay.
    # Each pass covers both photos before the companion descriptions.
    examples = (
        ("both", "unique", (6, 4), "accept"),
        ("fine", "multiple", None, "multiple"),
        ("fine", "unique", (16, 4), "accept"),
        ("location", "unique", (6, 6), "accept"),
    )
    retries = 0
    for stage in STAGES:
        for seat in SEATS:
            for index, (wording, locate, point, verify) in enumerate(examples):
                card = journal.next_card(seat, stage)
                if stage != "verify" and "mask_box" in card:
                    raise RuntimeError("leaked a reference")
                if index == 1 and seat != first:
                    wording = "neither"  # One deliberate wording disagreement.
                choice = {"describe": wording, "locate": locate, "verify": verify}[stage]
                click = {}
                if stage == "locate" and point is not None:
                    rotated = index == 3
                    click = dict(point=point, display=(12, 24) if rotated else (24, 12),
                                 clockwise=90 if rotated else 0)
                vote = Vote(card["ticket"], seat, stage, choice, **click)
                old = journal.revision
                if old == 15:  # All eight Describe decisions and seven blind Locate decisions.
                    reject("early reference", "stage locked",
                           lambda: journal.next_card(first, "verify"))
                    reject("early verify write", "stage locked", lambda: journal.submit(
                        Vote(start["ticket"], first, "verify", "accept"), revision=old))
                if stage == "verify" and index == 1 and seat == first:
                    reject("upgrade multiple", "cannot upgrade after reveal", lambda: journal.submit(
                        Vote(card["ticket"], seat, stage, "accept"), revision=old))
                if not journal.submit(vote, revision=old):
                    raise RuntimeError("lost first response")
                receipt = digest(journal.snapshot())
                if journal.submit(vote, revision=old) or receipt != digest(journal.snapshot()):
                    raise RuntimeError("replay changed a response")
                retries += 1
                if journal.revision in (3, 8, 15, 16, 24):
                    # Model a round trip through JSON and an independently retained digest.
                    journal = Journal.restore(seed, json.loads(json.dumps(journal.snapshot())), receipt)

    result = journal.reconciliation()
    if (result != dict(flagged_targets=2, flagged_photos=1, accepted_clicks_outside=2,
                       reasons={"disagree_describe": 1, "nonacceptance": 1, "off_mask": 1})
            or journal.revision != 24 or retries != 24 or len(rejected) != 6 or mock.count != 1):
        raise RuntimeError("the synthetic controls failed")
    return dict(source="synthetic", seed=seed, photos=2, tickets=4, seats=2,
                events=journal.revision, unchanged_retries=retries, rejected=rejected,
                mock_receipts=mock.count, provider_calls=0, human_votes=0, training_updates=0,
                released=False, manifest_sha256=journal.manifest,
                journal_sha256=digest(journal.snapshot()), **result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--synthetic", action="store_true", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--check", action="store_true", help="Require identical repeated results.")
    args = p.parse_args(argv)
    outcome = exercise(args.seed)
    if args.check and outcome != exercise(args.seed):
        raise RuntimeError("repeated results differ")
    print(json.dumps(outcome, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
