# Can we make the full dense mask faster at identical output?

## Development decision, registered before measurement

[PR #51](https://github.com/engichang1467/softwhere/pull/51#issuecomment-7880888828)
lost coverage with little timing benefit when shortening the transformer.
Test the shared high-resolution projection and mask path before a new fit.
This engineering experiment supports TextAware experiments 1 and 3. It
cannot establish superiority on held-out data. Do not change defaults,
train, use official validation or access COCO-Stuff for this study.

Use the existing four-chip TPU v6e host and locked environment. Match
[the eight physical paths](physical-k64.md), shares of 18 and 16 sites per
map, full native suppression history and fixed-grid geometry cache. Use
frozen DINOv2 ViT-B/14 weights, #32 selectors, #44 balanced readouts, FP32
selection on 154 pixels, 518-pixel extraction under BF16 autocast,
FP32 readout and five-neighbor interpolation. Keep all 2,019 calibration
images from ADE20K training, the same 2,010 linked scenes and seeds 42
and 43. Never pick a different implementation per policy, seed or rotation.

## Three matched comparisons

Compare each change with a fresh unmodified implementation of every policy.

1. Mask only. Optimize FP32 bilinear resize from 37 × 37 to 518 × 518
   with align_corners false, first-class argmax ties and checked uint8
   transfer. The logical 150-class pixel tensor is 153.5 MiB. Establish
   actual allocation and fusion only where compiler or profiler evidence
   permits. Preserve nonfinite rejection and include validation in latency.
2. Projection only. Gather the selected RGB patches before the original
   non-overlapping 14 × 14 projection. Count the gathers, packing, bias
   and original positional lookup. Retain all five prefixes. Require
   exactly 64 or 72 projected patches and 69 or 77 transformer tokens.
3. Both. Apply the same two changes together. Report the deviation from
   additive savings descriptively using the corresponding within-panel
   effects. Keep the individual results even if the combination is slower.

Before the real panel, screen eager and opt-in compiled mask variants on
synthetic FP32 grids, including checked single-transfer, fused or tiled
reductions, against the original resize. Check near ties, equal classes
across tiles, adversarial boundaries and nonfinites. Select by median
warmed synchronized endpoint time across chips among exact candidates,
including host return. Reject unsupported, numerically drifting or
recompiling implementations. Keep the best exact alternative even if
slower. Check gathered projection against full embedding, including bias
and position, on synthetic inputs. Record the frozen recipes, rejected
experiments and any amendments in the PR before measuring real latency.
No synthetic timing enters a deployment estimate.

## Parity before timing

Verify the independent [#51 measurement revision](https://github.com/engichang1467/softwhere/commit/62f5fa9f869f77a504ebf3bd41beaf594d32bf92)
and its receipts for both seeds. Execute every baseline and candidate
independently on the full population. Check ordered IDs, physical widths,
finite features, exact normalized extractor feature hashes, every host
label byte including void pixels, and per-image class intersections and
unions. Require zero discrepancies before claiming parity. Validate
projection inputs and transformer sequences on every chip. Include an
untimed preflight. Reject a failed candidate for both seeds, diagnose the
cause and record any revised preflight. Never silently replace outputs.
Keep private receipts, individual rows, model weights and data on the host.

## Latency and statistics

Run 42A, 42B, 43B, 43A, one live batch-one request at a time on one chip.
Each session has three 16-arm panels. Each contains the same eight
baselines and eight versions with one registered change or the combination.
Balance panel order over 32 intact blocks using all six permutations
five or six times per session. Each panel block has 32 distinct images
and Williams orders with reversals. Each method occurs twice per position
and every distinct directed within-request neighbor pair occurs twice.
Use the same 1,024 scene representatives and 28 disjoint warmup inputs
as #51. Rotate intact blocks to the next physical chip in B. Each
session has 49,152 measured requests, 196,608 in total. Verify actual
order, serial execution, chip binding, calls and outputs. Include stalls.
Report a sensitivity check for transitions between images.

Time decoded host RGB through preprocessing, selection, transfers, projection,
extraction, interpolation, resize, argmax, validation and the complete host
mask, synchronized on both sides. Exclude JPEG decode, warmup, checksums,
collectives and profiling. No competing input producers or tracing. Record
p50, p90 and p95. Compute pooled p50 ratios, strict wins, paired median
block differences and ratios, and two-sided nominal 95% percentile intervals
from 20,000 paired block draws per session with NumPy PCG64 seed 42.
Rotations repeat images and are not independent samples.

For a change to qualify on a policy, require at most 95% of baseline p50
and at least 25 of 32 strict paired block wins in **every session**.
A universal claim requires all eight policies. Show all 96 primary cells,
including regressions. Separately compare every optimized SoftWhere
path against both equally optimized grid and matched LookWhere widths.
Neither criterion changes training defaults or replaces the official
independent tests of downstream accuracy and inference time.

## Evidence

Isolate XProf from the ordinary calls. Profile all four implementations
on all eight policies for both seeds with three warmup and five active
steps, one chip at a time, pairing variants on the same chip and rotating
across seeds. Check outputs after profiling, label incomplete captures
and require clean worker teardown. Distinguish memory capacity, bandwidth,
duty, utilization and end-to-end time. Publish all aggregate results,
methods, costs, W&B links, XProf artifacts, figures, failure modes and
a reproduction guide. Verify the rendered images and downloaded files.
