# Running the K72 decoder audit

[Experiment 5 protocol](textaware-k72-decoder.md) · [Recorded secondary checks](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8092696421)

Use an existing v6e-4 host. Run one accelerator job at a time from the repository root. Keep model files, private evaluation records, receipts, raw traces and environment files out of Git. The audit depends on the private #69–71 inputs and cannot reconstruct those inputs from published aggregates.

## Inputs

| Variable | Required content |
| --- | --- |
| `DATA` | RefCOCO UNC manifests, audit and development images |
| `K72` | Sealed full #71 K72 report, registration and per-rank batch records with geometry |
| `PILOT` | Frozen #69 update-128 models and rerun journals |
| `TEACHER` | Original LookWhere weights |
| `CACHE` | Prepared model and tokenizer cache |
| `SHADOW` | #71 scalar sensitivity report JSON, SHA-256 `0b3b815d05338901a7b5f83edbff4c1ade884907a70a288283e298e0345b9df4` |
| `PATHWAYS` | Full #70 private pathway receipts and registration |
| `EVIDENCE` | Approved #69 and #70 tables consumed by the gated-reader audit |
| `OUT` | New private job directory on the VM |
| `CPU` | Python path in a separate locked CPU environment with the analysis dependencies |

Use the frozen `tpu` and `textaware` extras for scoring. Preserve the profile's four-rank environment and the original pilot, initialization and data identities.

```bash
set -euo pipefail
umask 077
mkdir -m700 "$OUT" "$OUT/public"
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/lookwhere" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
BASE=(--scores "$K72" --data-dir "$DATA" --pilot "$PILOT"
      --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE")
TPU=(uv run --no-sync ./tpu/run_tpu_dist.sh -m)
PUB="$OUT/public"
mkdir -p personal/ops
exec 9>personal/ops/accelerator.lock
flock -n 9
```

## Measure first, verify before analysis

The initial 64-case witness ran at [e5fa4ae](https://github.com/engichang1467/softwhere/commit/e5fa4ae02cb2ff1e6ff1e25ee0e851599cda552a). The full study ran at [c0f3ef1](https://github.com/engichang1467/softwhere/commit/c0f3ef1a44ae49b20f1f5c2095412b35a4f425d1). The full runner is unchanged in the reporting checkout. Use a fresh smoke output and record its completion checksum if repeating the pilot. Only the first pair on each chip contributes to the witness, with the original companions present.

```bash
"${TPU[@]}" tools.run_refcoco_decoder "${BASE[@]}" --smoke --output "$OUT/smoke"
WITNESS_SHA=$(sha256sum "$OUT/smoke/complete.json" | cut -d' ' -f1)
PIN=49ce3fc4d67f50e5d3276bfb93df25ea97d286d374641fbecdd6ad11fd04bcc2
"${TPU[@]}" tools.run_refcoco_decoder "${BASE[@]}" --output "$OUT/full"
"$CPU" -m tools.report_refcoco_decoder --root "$OUT/full" --original "$K72" \
  --data-dir "$DATA" --registration-sha256 "$PIN" --output "$PUB/results.json"
"$CPU" -m tools.report_refcoco_decoder_repeat --root "$OUT/full" --scores "$PUB/results.json" \
  --shadow "$SHADOW" --witness "$OUT/smoke" --witness-seal-sha256 "$WITNESS_SHA" --output "$PUB/history.json"
```

Use `--resume` on a partial full replay only after reconciling the previous exit and matching registration. Keep failed attempts for review. A nonzero historical comparison after report creation requires investigating the stored discrepancies. Do not relabel a disagreement as a successful replication.

The overlap check is descriptive. It compares the four-chip smoke launch and full run through the first stop. The older #71 report supports aggregate comparisons for the same 32 photographs. Inspect both directions of their first pair, all pairs on these photographs, and all pairs on the remaining 1,506 photographs separately. The primary analysis includes all photographs. No part of the development data becomes independent test data by exclusion.

## Find the first differing choice

```bash
COMMON=("${BASE[@]}" --registration-sha256 "$PIN" --replay "$OUT/full")
"${TPU[@]}" tools.run_refcoco_decoder_probes "${COMMON[@]}" --probe trace --output "$OUT/trace"
"$CPU" -m tools.report_refcoco_decoder_frontier --root "$OUT/trace" --scores "$PUB/results.json" \
  --output "$PUB/frontier.json"
```

Each rank first checks recipient zero of its original first batch. For each condition that agrees, take at most one extra differing example from that batch for diagnosis. Keep these samples separate. At the first differing choice, preserve the earlier tokens and compare the following links in order.

| Link | Change |
| --- | --- |
| Wrapper | Native generation to a direct last-logit forward |
| Mask | Explicit mask, positions and the manual attention call |
| Padding | Left-pad the same singleton |
| Batching | Restore the other 127 recipients and original order |
| Cache | Use a fresh static cache with exactly the current key width |
| Capacity | Add masked future slots |
| Incremental | Use cached history and a single new query |

On each divergent probe, recheck all 128 companion sequences against the saved outputs through their first stop or the limit. The original receipts cannot verify later positions after a stop. Count each diagnostic call separately, even when calls share companions.

Also apply incremental caching before restoring the batch. Compare the same witnesses in both orders. For batching, compare a full-prefix batch with a full-prefix singleton, then compare a cached batch with a cached singleton. For cache changes, compare both paths within each batch width. Check masks and logit differences on the common history, and replay matched → swapped → matched prefill on D. A flip at one link can be reversed later. The first logit difference, first generated token difference and the first observed sensitive link answer different questions. See [PyTorch on numerical accuracy](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html) and [Transformers on cache behavior](https://huggingface.co/docs/transformers/cache_explanation).

### Supplementary geometry checks

These checks address questions raised in the literature audit after scoring began. They leave both endpoints and the four primary intervals unchanged. For divergent witnesses only, use the common history at the first differing decision and a full forward pass without cache. Keep the same explicit mask policy and last-token projection throughout.

* Repeat the real batch unchanged.
* Hold width and logical positions fixed. Change the masked left-padding embeddings to 0.125 in the padded singleton. Exclude unpadded examples from this check.
* Compare the unpadded singleton with 128 copies of itself. Repeat at the padded width.
* Keep the target slot and batch size fixed. Compare 128 copies with the real companions.
* Rotate the real batch by half the width in rows, moving each prompt, media and forced history together. Compare the same recipient after undoing the slot change.

Report eligible-logit changes and local winner changes in the two witness groups separately. These probes cannot estimate incidence over all answers or establish invariance of incremental cache updates. In particular, a rotation changes both row and companion order.

## Isolated profiling and gated visual controls

The initial host-level-2 scalar attempt hit TPU trace truncation on every chip. At level 0 the scalar retry had no native cap warning, but the combined Kineto traces still exceeded one million events per rank. Exclude these attempts from timing. The matched replays below keep the same three warmups and five measured generations per rank. The [PyTorch activity filter](https://docs.pytorch.org/docs/2.15/profiler.html) retains CPU step annotations and TPU activity while omitting individual CPU operators at collection time. It cannot attribute time to those host operators. All original event, digest, marker and output checks still apply. Record any event-association warnings and unavailable memory counters separately.

```bash
mkdir "$PUB/xprof"
CANDIDATES=()
for FIT in 42-C 43-C 42-D 43-D; do
  for MODE in scalar fixed; do
    KEY="$FIT-$MODE"
    STATUS=0
    "${TPU[@]}" tools.run_refcoco_decoder_probes "${COMMON[@]}" --probe profile \
      --fit "$FIT" --decoder "$MODE" --host-level 0 --annotations-only --output "$OUT/$KEY" >"$OUT/$KEY.log" 2>&1 || STATUS=$?
    if (( STATUS != 0 )); then echo "Profile failed for $KEY" >&2; exit "$STATUS"; fi
    "$CPU" -m tools.report_refcoco_decoder_profiles --root "$OUT/$KEY" --scores "$PUB/results.json" \
      --launcher-log "$OUT/$KEY.log" --exit-code "$STATUS" --output "$PUB/xprof/$KEY.json"
    CANDIDATES+=("$PUB/xprof/$KEY.json")
  done
done
```

For a monitored launch, also pass `--wall "$WALL"` and `--polls "$POLLS"` to the single-capture reporter above. Use the same wall receipt fields and poll format as the replay telemetry below, with one UTC timing receipt per fresh invocation. Its interval must enclose the capture registration and completion file modification times. Pass these options for all eight jobs or none. Retain the files' original timestamps when backing them up. When all allocator snapshots are missing, the HBM figure can instead show sampled occupancy during the entire launches, including startup and waiting. It cannot identify brief allocation peaks.

Inspect the eight candidate summaries for caps, warnings, timing status and device coverage. Preserve rejected attempts. Replace both paths in a pair if a matched lower tracing level was needed. Run the following in the same shell after reviewing the selected files. The combiner requires five verified intervals with device activity on each of 32 rank traces.

```bash
"$CPU" -m tools.report_refcoco_decoder_profiles --combine "${CANDIDATES[@]}" --output "$PUB/profiles.json"

"${TPU[@]}" tools.run_refcoco_decoder_dependence "${COMMON[@]}" \
  --pathways "$PATHWAYS" --output "$OUT/donor"
"$CPU" -m tools.refcoco_gate_audit --pilot-dir "$PILOT" --evidence-dir "$EVIDENCE" \
  --output "$PUB/gates.json"
flock -u 9
```

Use a new directory for every profile. Preserve excluded attempts separately. Before combining, inspect caps and timing status and choose eight verified paths explicitly, one per endpoint and fit. If host tracing saturates, repeat both endpoints with the same lower host tracer level. Never infer timing from a capped or incomplete trace. Three warmups and five active steps per chip include generation only. A fixed call generates 24 slots for 128 rows, including post-stop work. Its per-row cost is amortized. Scalar generation covers one row and ends at the first stop or the cap.

For the donor control the recipient question and coordinates stay fixed. Replace the image pixels and visual prefix. Verify 64 matched recipients per D fit across launches and reconcile all available historical fixed pair means. A failed anchor check prevents reuse of the matched observations. Use 20,000 paired draws of 769 two-photo groups, separately adjusting the two scalar intervals. A donor effect alone cannot establish a benefit from choosing different sites on the same photo.

## Reporting

For an uninterrupted run, `tools.report_refcoco_decoder_telemetry` consumes the original job directory, process log, timing receipt and tpu-top polls with all four chips. It reads UTC wall times and original receipt modification times to estimate the window of each fit. Retain timestamps through backup. Missing polls, resumed runs or modified times require separate accounting.

```bash
"$CPU" -m tools.plot_refcoco_decoder --gates "$PUB/gates.json" --scores "$PUB/results.json" \
  --history "$PUB/history.json" --frontier "$PUB/frontier.json" --visual "$OUT/donor/complete.json" \
  --profiles "$PUB/profiles.json" --output "$PUB/figures"
```

Add `--systems` and `--donor-systems` with the respective verified telemetry JSONs when available. Review only the numeric public summaries and exported pages for upload. Perform online W&B publication separately using the ignored environment file. Verify the metrics and downloaded artifact digests, then embed every chart from the reviewed sets in the PR discussion.
