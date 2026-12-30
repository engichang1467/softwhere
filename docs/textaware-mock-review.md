# Issue #86 · Mock Luna and Astra review

This exercise checks the interface and the accounting rules before a decision on external processing. It uses the four invented targets in [the review tutorial](textaware-refclef-review-tutorial.md). It has no provider client, credential lookup, private file input, human submission path or release switch.

## Issue #86 · Run the fixture

From an existing frozen environment in the repository root, run

```bash
uv run --offline --no-sync --no-env-file python -m tools.mock_refclef_review --synthetic --seed 42 --check
uv run --offline --no-sync --no-env-file python -m pytest -q tests/test_mock_refclef_review.py
```

The command returns aggregate JSON. It exercises three stages and a second blind point check. Every example is scripted. Confidence and disagreement counts say nothing about provider quality on photographs.

| Operation | Mock role | Information visible to the responder | Output |
|---|---|---|---|
| Describe | Luna, fixed choice | Opaque request ID and text | Wording class with integer probability mass in the documented class order |
| Locate | Luna, point | Fresh ID, text, unmarked pixels and original dimensions | A single in-bounds point for a unique object, otherwise an abstention without a point |
| Blind Locate recheck | Astra, point | Own ID and the same blind content | Independent scripted answer with no Luna answer or reference |
| Verify | Luna, fixed choice | Original content, own earlier decision and click, reference rectangle | A disposition. Prior abstentions stay locked |

Each role gets a reconstructed view. The custodian rejects fields outside that view, duplicate IDs and conflicting requests. No companion expression, previous model suggestion or mask reaches Locate. The eighth Locate receipt opens Verify for the **machine fixture only**. The seventh receipt stays locked even after the ledger has been serialized and restored. An accepted Verify response cannot repair a missed original point. The custodian counts the miss separately.

## Issue #86 · Read the evidence

A seed-42 run has 16 machine receipts and 16 unchanged retries. Four Describe, four Luna Locate, four Astra Locate and four Verify actions cost 4, 8, 12 and 4 **fictional units**, respectively. All four requests get a recheck in the fixture to exercise the barrier. There is no dollar conversion. The fixture rejects the next unaffordable action before generating a response. Repeat submissions consume no extra units. A restart checks the manifest, expected digest, budget, admissible order, response and receipt contents. Keep the expected digest separate from the mutable ledger.

The fixture flags three targets, including one point outside its mask. Three Locate responses abstain and the two point providers disagree on three requests. These counters overlap. The serial in-memory exercise makes no claim about concurrent workers, external idempotency, provider retries, authentication or calibration.

## Issue #73 · Decisions still required

The [team handoff](https://github.com/engichang1467/softwhere/issues/86) leaves D1 and D2 open. Human review remains independent of the machine ledger. Any live pilot needs prospective data permission, disjoint development inputs, a quality tolerance, a separate spending limit and an explicit decision on human adjudication. No synthetic result releases [Issue #80](https://github.com/engichang1467/softwhere/issues/80), [Issue #76](https://github.com/engichang1467/softwhere/issues/76) or model training.

If the team approves a later integration, the [Decisions guide](https://developers.openai.com/api/docs/guides/decisions) describes choices from a declared set. A point needs separately validated coordinates. The proposed [Luna](https://developers.openai.com/api/docs/models/gpt-6-luna) and [Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) roles here model those boundaries only. They do not call or validate the live APIs.
