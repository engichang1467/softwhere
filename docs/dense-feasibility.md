# Can eight replacements recover coverage and close the inference gap?

Frozen diagnostic for SoftWhere TextAware experiments 1 and 3, following
[the score-aware replay](https://github.com/engichang1467/softwhere/pull/49#issuecomment-7876779489)
at `22ff7bdeef985d8cdf9d87382c9f1cab04872666`. The two calibration results
and the narrow final-slot audit are already known. This prospective protocol
covers a new joint bound and paired cost interventions. It makes no
independent generalization claim. Change no production defaults or weights.

## Population and controls

Use the authenticated Ray B8 maps, ordered layouts and patch-mode component
labels from the prior full calibration replay. Keep both frozen DINOv2 ViT-B/14
heads (42 and 43) separate. Record matched LookWhere + NMS for both. Use
2,019 ADE20K training-split calibration images from 2,010 distinct scenes.
Leave the 18,176 fit images, 15 exclusions, official validation and COCO-Stuff
out of the analysis. Keep identifiers, labels, maps and predictions private.

The endpoint is component-weighted one-hit recall on four-connected,
3–25-cell components, primarily on crowded images with at least six such
components (810 images, 8,489 components). Repeat on images with at least
three (1,356 images, 10,615 components). A new hit outside native support
is useful for the endpoint but must be distinguished from a restored hit.

## A. Which decisions consume recoverable coverage?

Keep the first 16 of each map's 18 native slots or the first 64 of matched
LookWhere's 72. Remove the same eight sites as the prior experiment. Audit
the 64 anchors and every prefix of 1 through 8 insertions, in slot order,
for capped geometry and score-aware filling. Reinsert the actual native
slots separately as an identity check exempt from the original-ID exclusion.
Report native losses on removal, gains, restorations, new hits, remaining
misses and the net change. Check that insertion never decreases one-hit
recall, replay every layout and recover the prior endpoints exactly.

After **each** fixed prefix, maximize the final number of covered components
over all jointly feasible completions on that image. Candidate sites are
on the 37 × 37 grid. Exclude all 72 native IDs and require Chebyshev distance
at least two to anchors, fixed insertions and every other completion site.
New depth-zero sites cannot exceed the number removed at depth zero. Honor
the remaining count and slot allocation, with no further score or distance
rank constraints. Unlike the prior last-slot check this allows any legal
distance and border depth. Each site has at most one component label. Solve
the resulting distinct-component packing problem exactly, save a feasible
72-site witness privately and independently audit feasibility and optimality
on small enumerated problems. Include non-target fillers. A solver timeout,
invalid witness, or inconsistent prefix bound invalidates the result.

The bound at zero insertions is primary. The two paths must share it and
their maxima cannot increase when another choice is fixed. The eight-step
bound must equal realized coverage. Measure how many hits each decision
makes permanently unavailable to the best possible completion. Labels enter
only the retrospective ceiling. Its layouts never enter model evaluation.

Use 20,000 paired whole-scene percentile resamples (PCG64 seed 42, canonical
scene order, including scenes without targets). Recompute pooled numerator
and denominator within each draw. Compare the maximum with native in
percentage points using two-sided 95% intervals. Also report 97.5% intervals
for the two primary seeds. Round bounds to 12 decimals for decisions.
If the nominal crowded lower bound is below −0.50 points in either seed,
retire this fixed-removal family under this development rule. Otherwise
the family remains feasible for coverage alone. Neither an oracle gain nor
passing this screen establishes a deployable accuracy gain.

## B. Can cheaper selection alone meet the latency target?

Recheck the four published PR #49 batch-one sessions and their separate
XProf windows. Compare median time against 0.95 × grid and count strict
paired block wins. Preserve all stalls and distinguish ranking overhead,
device execution, memory occupancy and end-to-end latency.

Add a controlled timing diagnostic on the existing four-chip v6e. Freeze
154 × 154 selector input, 518 × 518 extractor input, K = 72, the FP32
selector and readout, BF16 extractor and five-neighbor interpolation.
Use four paths per decoded recipient.

1. Live SoftWhere rank8, from pixels through the synchronized host mask.
2. Live grid with its usual reusable geometry.
3. SoftWhere with the correct image-specific B1 site IDs already on chip.
   Recompute the image prefix and all features and use dynamic interpolation.
4. As in 3, with the image-specific interpolation geometry also on chip.

The last two are deliberately optimistic counterfactuals. They omit work
that a live model needs. They cannot be reported as deployable speedups.
Never cache image features, prefix tokens or predictions for these calls.
Require the exact ordered sites and 518 × 518 mask SHA-256 against the
independent physical B1 reference for every measured path. Verify mask
counts as well. Batch-eight masks cannot substitute for batch one.

Reuse 1,024 distinct timing scenes in 32 blocks of 32, with the same 28
disjoint warmup scenes. Use balanced four-policy Williams orders within
each block. Rotate intact blocks by one chip in the second session.
Execute 42 A, 42 B, 43 B, 43 A, one block owner at a time. Exclude JPEG
decode, setup of counterfactual inputs, compilation warmup, queueing,
telemetry export and profiling from the measured interval. Report pooled
p50/p90/p95 and paired block comparisons with 20,000 block resamples.
For each path require a pooled p50 ratio ≤ 0.95 and at least 25 of 32
strict paired block wins against grid in **every** session to meet the
speed target. Failure even with both caches redirects effort toward the
shared compute path or a smaller budget. It is evidence about these
implementations, not a bound on every possible kernel.

Collect a separate stage diagnostic for the live paths on at least four
recipients per block. Fence asynchronous work at stage boundaries, report
the perturbation relative to ordinary timings and keep these measurements
out of the speed decision. Collect fresh XProf windows after timing with
three warmups and five active steps per rank. Record four-chip bindings,
memory, duty cycle and limitations. Run one study at a time under the
existing lock. Use the existing W&B project and verify artifacts by readback.

## Next decision

No retraining or new capacity. Retain the prior accuracy and coverage
requirements for any future candidate. Use these diagnostics to decide
between protecting scarce native sites, reducing shared inference cost and
testing a smaller budget with matched controls. A lower-budget experiment
requires its own protocol. Publish both outcomes including failures,
provenance, all aggregate figures and downloadable evidence.
