# Reproduce the dense mask and projection comparison

The [design](mask-projection.md), [synthetic screen](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7881394282)
and [real-input amendment](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7881475593)
define this comparison. Only the eager bounded mask and WHC256 projection
advance to the paired panels. All four paths are opt-in batch-one inference.
Keep the training defaults and historical checkpoints unchanged.

## Result and replay boundary

Keep the reference implementation. Every full route passed the output checks.
The bounded mask reached both latency thresholds in 8 of 32 policy–session comparisons,
the selected projection in 0 of 32 and the combination in 1 of 32.
None of the 24 policy and implementation pairs passed all four sessions.
These are development measurements. They do not test accuracy on held-out images.

To regenerate the ten aggregate tables from the original 22 confirmed job
directories in `personal/`, use the reporting revision and an empty destination.

```bash
uv run --no-sync python -m lookwhere.dense_mask_report \
    --commit 215fe2b3264f0a80b0f2140b8af7b47de0fe5f95 \
    --output personal/pr52-fresh-audit
```

With `--archives /path/to/archive`, supply the directory containing the study
groups and the historical calibration receipts. Quality and timing must use
the same archive. The exporter hashes the bytes it parses for every trace.

## Inputs and pinned software

Use one four-chip TPU v6e host, a clean SoftWhere tree, private W&B credentials
in the ignored `.env` and a writable scratch path. Supply the original
[PR #51 inputs](physical-k64-replay.md) plus the complete
`personal/pr51-b1-r{42,43}/physical-{42,43}` archives, pairing like seeds.
The [frozen receipts](../lookwhere/dense_mask_parity.py) pin the independent
measurements at `62f5fa9f869f77a504ebf3bd41beaf594d32bf92`. Paths are relative
to the repository root. Do not fetch official validation masks or COCO-Stuff.

The measured PR #52 revision was [215fe2b3](https://github.com/engichang1467/softwhere/commit/215fe2b3264f0a80b0f2140b8af7b47de0fe5f95).
Use that measurement checkout plus the later analysis module for a historical
audit, or run the primary series at one clean PR tip for a fresh replication. Record the
actual SHA. The latency and parity results describe only the measurement revision. Keep the
same lock and environment throughout. The code verifies physical chips via
VFIO and PCI receipts on Linux and compares monotonic intervals on one boot.

The commands below assume a fresh replication at the analysis tip, where
both launcher and verification CLI are present. For a historical audit,
keep the analysis checkout active and set `rev` to the full measured SHA,
then run only the verification commands against the existing groups. The
measurement checkout itself has no reporting CLI. For historical timing
and profile groups set `prefix=pr52`, as shown.

```bash
set -euo pipefail
uv sync --frozen --extra tpu
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
rev=$(git rev-parse HEAD)
prefix=pr52
export PASS42=$prefix-pass42 PASS43=$prefix-pass43
for seed in 42 43; do
    WANDB_GROUP=$prefix-pre${seed}b ./tpu/run_mask_projection.sh "$seed" smoke
done
for seed in 42 43; do
    WANDB_GROUP=$prefix-pass$seed ./tpu/run_mask_projection.sh "$seed" parity
done
uv run --no-sync python -m lookwhere.dense_mask_report --commit "$rev" \
    --passes "$PASS42" "$PASS43" --parity-only
```

For the archived study, use `PASS42=pr52-pass42b` and `PASS43=pr52-pass43`.
The first seed-42 pass reported a driver error during teardown and stays
excluded. The reporting CLI defaults to the accepted archives.
On a used host, set a new prefix for the entire replication. The launcher
uses a single study lock and refuses existing output directories. Verify exit
status, four workers, package list, confirmation hashes and the remote W&B
configuration, summary and history for each job. An indexing delay calls for
a retry of the read operation on the same run. Record failed jobs separately.

Do not proceed after any mismatch. Each smoke job checks 16 images × 32
paths and 768 short-panel calls. Exclude all smoke timings. Each full pass
checks all 2,019 calibration images × eight policies × four implementations.
Source data, fitted readouts, training split, order and probes stay fixed.
The program compares ordered sites, normalized FP32 feature bytes, the
complete uint8 label image including ignored pixels, and intersection/union
counts against the frozen references. At startup each rank additionally checks
raw projected BF16 tokens, prefix and pre-block inputs on a warm image.
Bitwise equality of all intermediate activations is outside this test.

## Ordinary latency

```bash
sessions=()
for tag in a42 b42 b43 a43; do
    sessions+=("$prefix-$tag")
    role=${tag:0:1}
    WANDB_GROUP=$prefix-$tag ./tpu/run_mask_projection.sh "${tag:1}" "${role^^}"
done
audit=(uv run --no-sync python -m lookwhere.dense_mask_report
       --commit "$rev" --passes "$PASS42" "$PASS43" --sessions "${sessions[@]}")
"${audit[@]}" --timing-only
```

One rank at a time owns a full block. The other ranks wait on host receipts.
For each of 32 blocks, each of the three panels contains both a live reference
and its paired change on all eight policies. A 16-arm Williams order balances
position and immediate predecessors within each 32-image block. The B session
moves each intact block to slot `(i + 1) % 32`. The second seed changes panel
order but retains the same recipients and within-panel orders. The four
sessions reuse the same 1,024 scenes. Keep the 28 disjoint warmup images per
chip and all profiler calls outside ordinary latency.

Start the clock after the initial synchronization on decoded host RGB. Stop
after the full host mask returns and device synchronization completes. Include
preprocessing, selection, host/device transfers, projection, transformer,
FP32 readout, interpolation, resize, argmax and validation. Decode and output
hashes sit outside the clock. Count the additional packing and collection work
in each optimized call. Use no competing input queue, Ray actor or parallel
request in this batch-one comparison.

## Isolated profiles

```bash
export WANDB_LOG_XPROF_ARTIFACT=true
profiles=()
for seed in 42 43; do
    for i in {0..7}; do
        group=$prefix-p${i}s$seed
        profiles+=("$group")
        WANDB_GROUP=$group ./tpu/run_mask_projection.sh "$seed" "P$i"
    done
done
"${audit[@]}" --profiles "${profiles[@]}" --output personal/"$prefix"-tables
```

Each of 16 launches takes four serial XProf captures. All four variants of
one policy use the same chip within a seed. Change the chip for the other
seed. Use the first eight warmup inputs, three preparation steps and five
active steps. Check all eight outputs against the reference, including the
capture labels and monotonic boundaries. The export reads Chrome trace
timestamps on one timeline. Each rank must
have five ordered, non-overlapping host spans and at least one positive
duration TPU event intersecting each span. Also require a matching
downloaded XPlane for every rank.

The extra columns in `captures.csv` describe host activity during profiling.
For each of the five calls, take the outermost ATen operators on the
annotated thread. Measure from the last convolution start or the reshape
before patch address arithmetic to the shared prefix concatenation start.
Report the median duration in µs and the median operator count. Packing
runs from that reshape up to the linear call and is zero for dense paths.
Sum only the outer ATen durations within packing. Count the `index_select`
and `pad` calls across the whole step. The mask tail starts at the final
bilinear resize or the bounded guard
and ends at step completion. These descriptive windows include dispatch,
overlapping accelerator work, possible waits and profiler overhead. They
cannot establish isolated kernel costs or explain a latency change by
themselves.

W&B's automatic dashboard and roofline in each profile run refer to rank zero.
The artifact contains all four labeled XPlanes. Parse each rank separately.
Time under the profiler includes instrumentation. The allocator and packed
weights can outlive one call, so a process peak cannot identify a single
operator's HBM requirement. The display order in `tpu-top` alone cannot
establish PCI identity. Collect its four rows from a separate pane with
`tpu/observe41.py` when available. Align Unix samples to request clocks
using `perf_counter_ns` between two wall-clock reads before and after the
launch. Check the anchors span <1 ms each, monotonic and performance clocks
agree within 1 ms and total offset drift is <250 ms. Sort samples, interpolate
the offset, trim 0.75 s per window edge and require at least three samples.
Report missing or misaligned windows and avoid filling them by inference.

## Supplemental raw projection audit

The two `raw` jobs were added after freezing the measurement code. They
check an intermediate tensor separately and never provide values to the
timing or XProf jobs. Run on the analysis revision with access to both
accepted full passes from `215fe2b3264f0a80b0f2140b8af7b47de0fe5f95`
on the same VM boot. The historical pins deliberately prevent reuse with
a different measurement revision.

```bash
export PASS42=pr52-pass42b PASS43=pr52-pass43
for seed in 42 43; do
    WANDB_GROUP=$prefix-raw$seed ./tpu/run_mask_projection.sh "$seed" raw
done
```

For each calibration image, apply the biased 14 × 14 convolution and
select its output by the eight ordered layouts on the host. Compare the
corresponding selected projections on the accelerator before normalization
or positional addition. Check all BF16 bits, including the sign of zero,
and count mismatches by image, patch and scalar. Do not count repeated
sites across policies as independent observations. Retain the earlier
output, timing and full-mask checks irrespective of these results.

## Supplemental stage measurements

On the same analysis revision, after both raw checks, run

```bash
for seed in 42 43; do
    WANDB_GROUP=$prefix-stage$seed ./tpu/run_mask_projection.sh "$seed" stages
done
```

The separate raw and stage jobs used [820ac90c](https://github.com/engichang1467/softwhere/commit/820ac90c441bfea43c6c987dc16dfbc224d01521).
Require zero `raw/changed_images` and 843,522,048 scalar comparisons per seed.
Check `audit/exact = 1` and `audit/staged = 896` per seed. Bind all receipts to the
same boot and ordered PCI devices, require increasing non-overlapping spans and
check the confirmed job status before using any of those fields. A W&B upload
alone cannot establish successful teardown. Keep unconfirmed jobs separate.
For the historical stage replay use `pr52-stage42` and `pr52-stage43b`.
The first seed-43 stage run exited with a driver error after uploading.

These measurements isolate costs with additional barriers on the 28 warmup
images. The inputs were previously used for warmup and diagnostics and are disjoint from
the 1,024 ordinary timing recipients. Assign seven images to each chip and
give one chip at a time all 32 combinations for its images. Exclude one extra
32-call instrumented warmup per chip. Rotate the four
variants through the four positions for each policy. Authenticate each
ordered layout, feature hash, mask byte hash and per-class count against
the original reference. Reject overlap, missing boundaries or drift.

Each host clock interval ends after synchronizing the
device, except for CPU work and an already blocking map transfer. Fences
change execution. The medians cannot be added to estimate a live request.
Split readout into FP32 projection, dynamic neighbor planning when needed,
and interpolation with bias. Report per-request sums for embedding and
mask generation before computing quartiles. The fixed order between policies
can affect attribution. No inference uses these descriptive differences. For the original path, embedding includes the full
convolution, positional addition, token gather and prefix concatenation.
For WHC256, report RGB gather and FP32 packing separately before the BF16
linear operation. Projection includes the exact positional lookup and
prefix concatenation. The final stage includes the checked host return.
A guard precedes resize only on the optimized mask. There is no host
map copy, NMS or ID upload for the cached grids. Keep absent stages
absent instead of counting a zero-duration operation.

## Interpretation and privacy

- `quality.csv` recomputes crowded recall and dense mIoU from authenticated
  reference sites and counts. Full parity makes the values applicable to each
  implementation. These training-calibration results do not confirm a new model.
- `latency.csv` gives session p50/p90/p95. `blocks.csv` gives 32-request medians.
  Within a block, pair only the same panel and session. `paired.csv` reports
  96 direct comparisons and 192 equal-implementation SoftWhere versus grid
  or matched LookWhere comparisons, plus first-position sensitivity with
  28 remaining pairs per block. `carryover.csv` records 9,216 pairs of
  restricted block medians. Ratios below one favor the candidate.
- `screen.csv` applies both registered requirements in **every** session,
  a pooled p50 ratio ≤0.95 and ≥25 strict block wins. `robustness.csv` gives
  the margin 0.95 × baseline minus candidate block median in ms, counts at
  this threshold and the median block ratios with each chip omitted.
  These additional diagnostics cannot change the decision.
- `interaction.csv` estimates combined savings beyond the sum of individual
  savings. Compute each panel's median paired difference separately, then
  combine the three medians within each shared bootstrap draw. Positive
  values favor combining the changes. The 95% percentile
  intervals use 20,000 matched draws of whole blocks with seed 42. They
  describe medians of paired block effects and their interactions. They
  do not quantify pooled p50 uncertainty or adjust for multiple comparisons.
- `runs.csv` and `captures.csv` contain provenance and counts. Keep all raw
  requests, recipient IDs, per-class arrays, model weights, inputs, host
  bindings, private paths and environment files on the authorized host.
  Inspect the aggregate inventory and verify remote bytes against SHA-256.

## Separate component test after the main publication

The [packing test](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7882898331)
has its own decision rule. It cannot change the failed four-session outcome.
Proceed only after a successful raw audit and all 32 required paired
device markers. The observed outer ATen medians were 259.6 µs for 64 patches
and 252.9 µs for 72 patches. Both widths added a median of 14 calls.

Download the [published aggregates](https://github.com/engichang1467/softwhere/tree/53507e08940ed1f419f0150dada30ff4c04cf3a9/pr-52/mask-projection) to `personal/pr52/release` or use the authenticated host copy.
Run both the table reconstruction and the separate raw and artifact checks.

```bash
(cd personal/pr52/release && sha256sum --check --quiet SHA256SUMS)
uv run --no-sync python personal/pr52/release/check.py
uv run --no-sync python -m lookwhere.dense_mask_pack_gate personal/pr52/release
```

The latter fails on a raw mismatch or duplicated XPlane and reconciles artifact
sizes, owners and scheduled chip assignments before permitting the additional component diagnostic.
Use the same frozen inputs, software and VM. The model loads from the same
archives as the original replay. New synthetic images and site orders are
generated on the cloud host. The compiled function covers only the 1,369 × 14
row lookup, gather, transpose and FP32 packing. Keep BF16 projection and
positional addition eager. Every rank receives its own HLO directory on
private scratch space. Use two fresh run groups.

```bash
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
export SOFTWHERE_PACK_HLO=1 TORCH_LOGS=recompiles,graph_breaks
for seed in 42 43; do
    WANDB_GROUP=replication52-pack$seed ./tpu/run_mask_projection.sh "$seed" pack
done
```

Compare 102 synthetic inputs for each rank, width and seed before any timing.
Require bitwise agreement of FP32 columns, BF16 projections and positioned
features. Confirm one static graph for each width per rank, with distinct
site shapes and gathered FP32 results of shape [K, 3584] in the private
compiler dumps. Check for graph breaks, CPU fallback and recompilation after
specialization. A width change during initial specialization is expected.
Use the same ordered physical chips and one boot, alternating width order
across ranks and seeds.

Each timed operation starts after device synchronization with the FP32 image
and sites already on the chip. End after positional addition, site selection
and synchronization, before prefix concatenation. Check the timed results
outside the clock. Exclude six warmups per chip and width. Measure 16 blocks
of six distinct, prechecked inputs. Each block uses all six orders of dense, eager WHC256
and compiled lookup. Require at least 5% lower pooled median on the 96 inputs
and 13 strict wins in 16 block medians against each control for every width,
chip and seed. A per-seed `screen/pass` checks timing and numerical conditions.
For a positive overall decision require both confirmed receipts, all 32 paired
comparisons and the separate compiler checks. Synthetic component time never
substitutes for host-to-mask latency.

### Independent lowering check

Stop the extension if any seed, width, rank, control or backend check fails.
The extra device budget is 90 minutes inclusive of independent checks.
A shared compiler cache can leave fewer HLO files than the number of graphs.
Keep the timed files. For a separate untimed check, assign each worker a
fresh `TORCHINDUCTOR_CACHE_DIR` and a unique
`TORCH_TPU_TIER2_COMPILATION_CACHE` name before importing Torch.
Run `compare` on the same 102 examples in each width order, then revisit
both widths and check the graph count again. Match both pre-optimization
and optimized HLO by width, ignoring source maps and specialization ordinals.
Verify the FP32 accumulator input, both gathers, transpose and zero padding.
A separate check cannot identify the exact executable loaded for each timed call.

### Conditional image follow-up

Follow the [separate protocol](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7884810595)
only after both synthetic passes and the backend audit. The operator file
is pinned to the component study at `f43cb75`. Both full parity jobs use all
four original paths, replacing the selected projection with compiled packing.
Run from a single clean follow-up revision. Check each receipt, rank binding,
and specialization log before continuing. Keep XProf separate.

```bash
unset SOFTWHERE_PACK_HLO
export TORCH_LOGS=recompiles,graph_breaks
export PASS42=replication52-lp42 PASS43=replication52-lp43
for s in 42 43; do
    WANDB_GROUP=replication52-lp$s ./tpu/run_mask_projection.sh "$s" LP
done
for job in 42A 42B 43B 43A; do
    WANDB_GROUP=replication52-l$job ./tpu/run_mask_projection.sh "${job:0:2}" "L${job:2}"
done
for s in 42 43; do
    for r in L0 L1 L2 L3; do
        WANDB_GROUP=replication52-$s$r ./tpu/run_mask_projection.sh "$s" "$r"
    done
done
```

The `lookup` panel compares `mask` against `both`, so only the projection
changes. Each policy must save at least 5% at pooled p50 and win at least
13 of 16 paired block medians in all four sessions. Form a descriptive
95% interval for the median of block differences by resampling whole blocks
20,000 times with NumPy seed 42. For sensitivity exclude both observations
for each image where either member was first. Only 14 pairs per block remain.
Repeated timings on development scenes provide no independent accuracy evidence.

### Verify the follow-up from receipts

The synthetic study ran at `f43cb756b51aed8b723f14cdea23294955e4074a`.
It gathered predefined sites from resident pixels, without scoring or NMS.
It cut projection-stage p50 by 25.9–29.4% against dense on synthetic inputs.
The [component report](https://github.com/engichang1467/softwhere/pull/52#issuecomment-7884887969)
explains the independent lowering check and incomplete timed HLO coverage.
Both seeds matched the reference across 129,216 full-route parity checks.
In a separate 16,384-request comparison, compiled packing changed p50 from
1.05% slower to 0.85% faster than dense projection with the same bounded mask.
No policy passed the per-session test. All 32 cells fell short of the 5% target.
Keep the existing defaults. These additional measurements reuse calibration data.

Use the original image-study revision `983adc14cb9dfa0db86df8d49fcca15e3ed84a7d`
for measurements and this revision for post-run verification. Keep the
measurement checkout clean. Run the verifier in a separate checkout with
access to the same private archives via the `--archives` option.

On a host with the private archives and the locked CPU environment, set
`rev` to the full measurement SHA. With the example tags above, verify each
stage before proceeding. For new runs, choose distinct group names and keep
each stage in the order shown.

```bash
rev=983adc14cb9dfa0db86df8d49fcca15e3ed84a7d
audit=(uv run --no-sync python -m lookwhere.dense_mask_report --lookup
       --commit "$rev" --passes replication52-lp42 replication52-lp43)
"${audit[@]}" --parity-only
audit+=(--sessions replication52-l42A replication52-l42B replication52-l43B replication52-l43A)
"${audit[@]}" --timing-only
"${audit[@]}" --verify-all --profiles replication52-{42,43}L{0,1,2,3}
```

The first 43B launch failed during TPU initialization before any request.
Its replay used a fresh group. Verify the successful launches with the following command.

```bash
uv run --no-sync python -B -m lookwhere.dense_mask_report \
    --lookup \
    --commit 983adc14cb9dfa0db86df8d49fcca15e3ed84a7d \
    --passes pr52-lp42 pr52-lp43 \
    --sessions pr52-l42a pr52-l42b pr52-l43br pr52-l43a \
    --verify-all \
    --profiles pr52-l42p0 pr52-l42p1 pr52-l42p2 pr52-l42p3 pr52-l43p0 pr52-l43p1 pr52-l43p2 pr52-l43p3
```

The verifier rebuilds the session order, timing plan and expected graph
counts. It checks the pinned compiler logs for one K72 to K64 guard per rank,
then verifies per-rank device assignments and profile pairs. It requires
all 14 runs for the full check. Keep the original 22-run export separate.
