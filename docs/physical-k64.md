# Physical K64 versus K72 on the same images

## The decision

Can shortening the sequence sent to the extractor save enough end-to-end
time to justify a new selector? This frozen development diagnostic supports
TextAware experiments 1 and 3. The [previous feasibility study](https://github.com/engichang1467/softwhere/pull/50#issuecomment-7878309837)
already measured a 3.72 / 3.82 percentage point loss of crowded recall when
discarding eight native sites on archived batch-eight layouts. Those numbers
are known before this test. We will measure single-image selection, dense
masks, crowded recall and latency at the actual sequence lengths. No training,
validation access, selection by test performance, or change to model defaults.

## Hold fixed

Use the existing four-chip v6e host, locked dependencies, frozen DINOv2
ViT-B/14, separate #32 heads for seeds 42 and 43 and each seed's #44 frozen
balanced readout. Use the same 154-pixel FP32 selector, 518-pixel input, 37 ×
37 grid, BF16 extractor autocast, FP32 projection with five-neighbor
interpolation and complete 518 × 518 host label mask. All eight methods
start with decoded RGB. Recompute image features, prefix and learned
geometry on every request. Only fixed grids can reuse site geometry.
Use authenticated #44 Ray pilot sources and #49 batch-one receipts. No
background producers or tracing in the measured windows.

Use all 2,019 calibration images (2,010 scenes) from ADE20K training. Keep
the 18,176 fit images, 15 excluded items, official validation and COCO-Stuff
out of this analysis. Keep private inputs, labels, per-image identifiers
and predictions off public services.

## Eight standalone paths

| Name | Sites sent to the transformer | Role |
|---|---:|---|
| soft_rank72 | 72 | Live score-aware eight-site replacement from #49 |
| soft_full64 | 64 | Run the full rank72 selection and keep only the protected anchors |
| soft_skip64 | 64 | Gather the same anchors directly from native selection, skipping replacement |
| soft_native72 | 72 | Original sequential four-map SoftWhere |
| matched64 | 64 | LookWhere with distance-two NMS, first 64 sites |
| matched72 | 72 | Same matched LookWhere with 72 sites |
| grid64 | 64 | Optimized centered 8 × 8 grid |
| grid72 | 72 | Optimized centered 8 × 9 grid |

All SoftWhere paths select 18 slots per map using shared sequential D2
suppression and stable ties by lower site ID. Both K64 paths retain slots
0–15 of each group in order. The eight omitted sites still affect the NMS
history. Do not change the training quota or slice the first 64 of 72.
Single-map matched64 may stop after 64 because it produces the identical
prefix. Verify no padding enters extraction, interpolation or the head.
Audit physical transformer input including prefix tokens and returned
sparse width on each chip outside timing. Require identical ordered IDs,
sparse feature hashes, masks and class counts between both anchor paths.
Check native, ranked, matched and grid K72 against archived physical B1
results. Check every warm timing panel against a separate full B1 pass,
including site order, mask SHA-256 and per-class counts. Reject incomplete
panels, misaligned scenes, nonfinite results, D2 failures or parity loss.
The smoke run uses a reduced panel and cannot enter the estimates.

## Endpoints and inference

Count covered four-connected nonvoid patch-mode components of size 3–25
cells with at least one selected site. Pool over 810 crowded images with
at least six such components (8,489 total). Report the at-least-three
subset (1,356 images and 10,615 components) and two-hit recall as sensitivity
checks. Report 150-class dense pixel mIoU from pooled intersection and
union, omitting zero-union classes. Compare the physical K64 anchors to
both native and live rank72, then to matched controls and grids. Report
losses and gains separately. Keep seeds separate.

Use 20,000 paired whole-scene bootstrap draws with PCG64 seed 42 and
canonical scene ordering. Include scenes with zero target components,
preserve linked images and recompute pooled ratios inside draws. Report
two-sided 95% percentile intervals, plus 98.75% bands on the four primary
crowded comparisons (two K72 references × two seeds). Retain the historical
development floor of −0.50 percentage points for each nominal crowded
lower endpoint, rounded to 12 decimals. A point or interval on this reused
split cannot establish superiority.

Run timing in order 42A, 42B, 43B, 43A. Use the same 1,024 timing scenes
and 28 disjoint warmup scenes as #50. Each of 32 intact blocks contains
32 recipients with balanced eight-policy Williams orders and reversals.
Rotate each block to the next chip for B. One block owner and one request
at a time. Time after decode from host RGB through preprocessing, transfers,
selection, extraction, interpolation, resizing, argmax and host return.
Synchronize before and after. Preserve stalls. Keep warmup, auditing,
device hooks and XProf outside timing. Capture each method once per seed
over the two sessions, three warmup and five active steps per rank.

Report p50, p90, p95, paired median block ratios and differences with
20,000 paired block bootstrap draws (seed 42). Blocks repeat across
rotations. Do not count them as independent replicas. Compare full64 with
rank72 to isolate physical shortening including its gather and readout,
skip64 with full64 to isolate replacement work and skip64 with native72
to check shortening without replacement. Report absolute and relative
costs for the matched and grid controls at both lengths. For a competitive
speed pass a K64 path must take at most 95% of each control's pooled p50
and win strictly in at least 25 of 32 paired block medians against each
grid and matched LookWhere budget in every session. Report each comparison
even on failure. Keep profiling separate from latency and throughput.

## What follows

If shortening helps only against the live rank path, remove redundant
selection work before considering any new training. If both K64 paths fail
against the grids, investigate shared extraction, interpolation and mask
generation with matched controls. If speed passes and coverage fails,
prioritize preserving useful native sites. A pass on both screens still
requires downstream accuracy, independent replication and the full
registered confirmation procedure. Publish receipts, failure modes, links,
all figures and reproducible aggregates regardless of outcome.
