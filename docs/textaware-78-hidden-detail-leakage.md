# Test leakage through preview pixels and selected patch IDs

[Issue #78](https://github.com/engichang1467/softwhere/issues/78) · [Study decisions](undefined) · [Decoder reference](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8110354426)

Check whether apparently hidden detail reaches the reader through preprocessing, selected positions or metadata. This synthetic study has no fitted model and makes no claim about natural-image accuracy.

## Verification

1. Build template-disjoint, balanced binary markers. Enumerate every marker pattern on two and four objects and every eligible request. Compare twins that differ only in the requested bit. Never select cases by model predictions.
2. Verify bitwise identity of the actual preview, fixed-request site IDs, outside pixels and sparse inputs on a miss. Include letterbox and boundary cases and verify oracle-site readability.
3. Use one free slot and a core excluding the four markers. For request-blind selection and uniform requests the maximum hit rate is 1/4. If misses reveal no information, accuracy is bounded by (1 + hit rate)/2, or 62.5%. Report exhaustive counts, hit/miss accuracy and the distinction from empirical estimates.
4. Include deliberate leakage and a request-aware oracle. If production preview equality fails, log the failure. Limit any cached-preview result to the isolated harness. No auxiliary learner is authorized.

## Handoff

Coordinate the preview and sparse-input contracts with #75. Report each broken invariant to #73. Resolve leakage before interpreting any real-image detail gains.

This branch starts at `0f548072e393b5417979ef5f2ad3e2901ad4bf55`. Keep #68–72 inputs and registered results unchanged. Work from the locked uv environment with one hardware extra. Keep private manifests, samples and traces outside version control. Do not fit selectors or open official evaluation splits.
