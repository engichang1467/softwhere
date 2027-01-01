# Flickr30k Entities qualification protocol

[Issue #129](https://github.com/engichang1467/softwhere/issues/129) · [Registered design](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8275132746) · [Source census](textaware-flickr-supply.md)

This is a deterministic candidate audit. It loads training caption records
and box annotations. Validation and test files contribute only split IDs.
It never downloads images, draws a pilot, dispatches a judge or enrolls a
photograph.

## Reproduce the census

Use the same pinned training metadata and source indexes as the source census.
Run twice in a network-isolated CPU process with the locked project extras.

```bash
uv run --no-sync python -m tools.flickr_qualification --metadata "$METADATA" --history "$HISTORY" > candidates.json
uv run --no-sync pytest -q tests/test_flickr_supply.py tests/test_flickr_qualification.py
```

The public JSON contains aggregates and SHA-256 commitments. Keep individual
expressions, original IDs, boxes, sample keys, role assignments and any future
review inputs private. The public, deterministic digest supports reproduction.
It cannot provide blinding on its own.

## What each step establishes

1. Verify all pinned files. Canonicalize numeric identities, reject aliases
   across splits and link within-split aliases. Preserve the previous screen's
   16,492-photo, 8,094-block denominator before applying new component rules.
2. Normalize and sort all five captions, retaining multiplicity and stripping
   annotation markup. Quarantine malformed bundles. Build connected components
   from matching bundles and original IDs, including records outside the
   candidate set. Propagate known prior-source exclusions across an entire
   component before selecting its minimum-hash eligible representative.
3. Require valid, singly owned, non-scene boxes with unambiguous normalized
   wording and disjoint targets. Rank entity pairs first, then phrase variants,
   so extra synonyms supply no additional opportunities to win the entity draw.
   Retain verbatim wording for each chosen variant. No reader prediction, loss
   or target size enters the ranking. The two-word and four-site sensitivities
   test the same chosen entities and phrases. They differ from the earlier
   best-available-pair census.
4. Remove 0%, 10% or 20% of the sorted ID-hash order before matching, using
   floor rounding. These prefixes simulate the cost of reservations. They do
   not create experimental roles. Pair hash-adjacent endpoints within identical
   projected layouts and leave odd remainders unmatched. Each two-photo block
   contributes both directions. Never count these as two independent blocks.
5. Invert the exact one-sided supply limits for each scenario after retiring
   200 blocks and retaining a target of 1,728. For a pass count only verified
   successes. For a stop include every unresolved outcome as a possible success.
   Retain both the inconclusive category and the structural impossibility case.

## Conditions still missing

An entity phrase can depend on a surrounding caption. Lexical uniqueness is
insufficient for standalone interpretation. Disjoint rectangles do not identify
foreground masks. Caption matches and known IDs cannot detect every repeated
scene, derivative or unindexed exposure. Prospective confirmation, fit and
transfer rosters need independent identity reconciliation before sampling.

Obtain source-specific processing and retention terms. Validate a blinded
standalone-expression protocol and independent mask source. Rebuild the
population after connected image-level exclusions, freeze donor and role
membership, recalculate cutoffs, and only then consider a separately recorded
random pilot. Permanently retire its photos without outcome-dependent replacement.
Do not combine this source with RefCLEF or use these structural totals as power.

## Primary sources

- [Flickr30k Entities release](https://bryanplummer.com/Flickr30kEntities/) and
  [pinned annotation files](https://github.com/BryanPlummer/flickr30k_entities/tree/68b3d6f12d1d710f96233f6bd2b6de799d6f4e5b).
- [Young et al., 2014, original image descriptions](https://shannon.cs.illinois.edu/DenotationGraph/data/).
- [Plummer et al., 2015, phrase-to-region correspondence](https://arxiv.org/abs/1505.04870).
