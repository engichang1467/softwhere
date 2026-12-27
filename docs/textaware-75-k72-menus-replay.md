# Build deterministic K72 menus and four-patch preview replay

[Issue #75](https://github.com/engichang1467/softwhere/issues/75) · [Study decisions](undefined) · [Decoder reference](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8110354426)

Determine what information reaches the reader for each candidate layout. Reuse a single preview, prefix and ordered locations while changing the source of the selected pixels. Preserve the historical D2 validator.

## Verification

1. Rank valid 14 × 14 sites in the unpadded part of the 37 × 37 grid. Fix 68 and supply four disjoint groups of four using the next two rank groups, best remaining contiguous 2 × 2 block and seeded uniform sites. Break ties in raster order. Reject insufficient support and record a missing-block fallback.
2. Use the original image for H. Enlarge the original normalized 154 × 154 FP32 preview for R. For R4 replace only the four additions using the enlarged preview while preserving the other 68. Repeat with bicubic for sensitivity. Never rerun selection on replay.
3. Hold positions, original visual prefix, marker and receiving expression fixed. Recompute contextual features jointly after the pixel intervention. Key resumable receipts by input, checkpoint, preprocessing, prefix, layout, split and decoder identity.
4. Test scalar decoding, summed reference and foil scores, exact input controls, cache invalidation and permutation invariants. One photo and one reader require 12 sparse encodes, 48 string scores and 24 generations for four options and three payloads before controls.

## Handoff

Provide deterministic fixtures to #78 and #80 and a private schema for #76. R4 controls attribution. It does not change training eligibility. The mandatory shared-layout comparison uses the original H outcomes.

This branch starts at `0f548072e393b5417979ef5f2ad3e2901ad4bf55`. Keep #68–72 inputs and registered results unchanged. Work from the locked uv environment with one hardware extra. Keep private manifests, samples and traces outside version control. Do not fit selectors or open official evaluation splits.
