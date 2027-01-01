# Flickr30k eligibility after cross-dataset exclusions

**Issue #129 · Metadata only · Experiment 5 preparation**

The population for the next diagnostic must support 1,600 reciprocal donor blocks for Issue #80 and a disjoint 128 for Issue #76 after retiring all 200 blocks from a future blind pilot. The unit is one pair of distinct photographs, matched at identical letterbox geometry.

## Prior information

[PR #137](https://github.com/engichang1467/softwhere/pull/137#issuecomment-8277166812) already exposed all 18 structural scenarios. Under the four-site sensitivity, 1,962 fixed-wording blocks became 2,874 when retaining the same objects and allowing other annotated descriptions. Choosing another object pair gave 4,807. No previous estimate is an observation of semantic validity. Reproduce those controls before interpreting changes.

## Prospective rule

- Use the pinned training-only Entities population. Require the #137 alias and normalized caption exclusions across the entire roster, including excluded intermediates. Keep the same deterministic object pair. For each of its two entities retain the original wording when eligible, otherwise choose deterministically among existing eligible descriptions for that same entity. Require at least two lexical words under the inherited tokenizer and at least four intersecting full sites per target. Reject missing alternatives. No rewriting, ranking by model scores, or replacement target. Keep the exact wording and any-pair counts as sensitivities.
- Use Google's [published duplicate mappings](https://storage.googleapis.com/openimages/web/2022-06-21-overlaps-with-coco-and-flickr30k.html) to test additional connected exclusions using training IDs and public metadata only. Distinguish actual historical exposure from a conservative all-mapped exclusion. Do not treat every entry in the old Open Images exclusion list as exposure because it includes the candidate dataset itself. Report incomplete source coverage explicitly. Validate file schema, identifier handling and digests. No image retrieval or mask pixels.
- Separately intersect unique original Flickr30k training IDs with the exact Open Images crosswalk and the pinned public training segmentation index from PR #111. The published crosswalk has 1,357 rows before exclusions. Report counts linked to any training mask and at least two distinct masks on the same mapped image, plus a deliberately optimistic two-photo ceiling ignoring all geometry and semantic restrictions. No evaluation annotations or mask rasters. This is an upper bound for that crosswalk only. Mask presence cannot verify a referring expression.
- Rebuild exact layout groups after every exclusion. Report photo counts, odd remainders and two-photo blocks. Keep the earlier hypothetical 0%, 10% and 20% reservation scenarios separate. Do not switch policy on the basis of results.
- Use the exact finite-population rule from [PR #132](https://github.com/engichang1467/softwhere/pull/132#issuecomment-8272878839), sampling 200 without replacement and retiring the full pilot. For each possible outcome check the two one-sided 95% boundaries. Unknown results cannot help a pass and count as possible successes before a stop. The smallest statistically feasible frame is 1,955. Count verified successes only. Passing this supply screen would not establish scientific power.
- Require independent mask provenance without reference-box conditioning, blinded standalone interpretation, image use and retention clearance, near-duplicate checks and disjoint roles before any pilot. No live draw, data release, model scoring, training or external judge call in this study. Role assignments and enrolled counts remain zero.

## Reporting

Report all scenarios, limitations and source checks on this PR and [Issue #73](https://github.com/engichang1467/softwhere/issues/73), including aggregate plots, reproducible commands and CI. Keep identity mappings, text, photos and private paths out of all public artifacts. This CPU metadata study has no accelerator trace.
