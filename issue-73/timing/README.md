# Forecasting the frozen #74 donor replay on four TPU v6e chips

[Question](https://github.com/engichang1467/softwhere/issues/74) · [Registered sampling scope](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8112152047) · [Frozen implementation](https://github.com/engichang1467/softwhere/tree/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd) · [Verified smoke](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8112065513) · [Exact workload](schedule.json)

This is a duration estimate. It uses previously examined RefCOCO UNC development photographs only. No new RefCLEF examples, no fitting, no learner updates and no decision on visual performance. A full run would start with a fresh registration and separate private output tree. Partial timing files are ineligible as full-run checkpoints.

## What one full replay means

The [pinned runner](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/tools/run_refcoco_donor_sites.py) processes four frozen update-128 checkpoints in B42, D42, D43, B43 order. B uses an image-only selector, D a question-conditioned one. It checks the same 1,538 historical photos, 769 reciprocal donor pairs and 5,068 expression pairs in each checkpoint. Each pair is measured in both directions. At K72 the reader decodes one unpadded request at a time, with no KV cache. Each rank commits up to four expression pairs per receipt. Four pairs per receipt does not imply batched decoding.

The 13 conditions comprise six original order comparisons, six raster repeats and an independent identity check. The six cross original, donor and blank pixels with own and paired sites. Donor content uses the donor prefix. Blank retains the original prefix. D can reuse only the verified matched, swapped and wrong-image scalar predictions from #72. The first pair on each of eight photos per rank is checked again in both directions on D. Every teacher-forced score is fresh. Count distinct encoded strings among true, paired foil and eligible same-category foil for each recipient and cell.

| Quantity | Measured subset design | Full design |
|---|---:|---:|
| Expression pairs per checkpoint | 126 | 5,068 |
| Directed requests across checkpoints | 1,008 | 40,544 |
| Condition outcomes | 13,104 | 527,072 |
| New scalar generations | 11,676 | 466,640 |
| Reused D generations | 1,428 | 60,432 |
| Regenerated D anchors, included above | 84 | 384 |
| Teacher-forced calls | 26,624 | 1,070,004 |
| Active rank receipts | 128 | 5,072 |

Regeneration belongs to new calls. Neither a reused prediction nor a teacher-forced call counts as another fresh generation. A whole B checkpoint needs 131,768 new generations. A whole D checkpoint needs 101,552 new generations and 30,216 reuses. Both need 267,501 likelihood calls.

## Time accounting

[Timing wrapper](time_refcoco_donor_probe.py) · [Independent receipt check](check_probe.py) · [Estimator](estimate_replay.py)

Four ranks have 1,267, 1,290, 1,263 and 1,248 expression pairs. The slowest active rank constrains each synchronized round. Use the largest elapsed round time across all ranks, including barriers, measured around the combined compute, commit and readback. Do not add compute to commit time or sum four elapsed rank times. There are 323 synchronized rounds per checkpoint. Of those, 312 involve four ranks, four involve three, one involves two and six involve one. The final single-rank round has half the usual number of pairs.

Include the first round, one deterministic draw from each of six contiguous strata of the next 311 four-rank rounds, the first reduced-occupancy round and the final half-width round. Draws use the SHA-256 rule in `rounds()` with seed 42. Each checkpoint has its own timing vector. For observed synchronized times `W` in seconds, the projection is

```text
W[0] + 51 W[51] + 52 (W[98] + W[155] + W[205] + W[227] + W[274])
     + 5 W[312] + 11 W[322]
```

The five reduced multi-rank rounds use `W[312]` as proxy. Eleven half-width equivalents represent five full single-rank rounds and the final half-width round. There is no direct measurement of the two-rank round. The first round includes parity and any first-use overhead. It does not separately identify compiler latency.

From measured shell elapsed time subtract the observed synchronized rounds and the observed final receipt scan. This preserves the launcher, setup, checkpoint restores, releases, input revalidation and teardown once each. Add the four projected passes, a scan proportional to directed rows (40,544 / 1,008), and separate CPU reporting. Reporting includes a directly timed CPU input rebind plus 18.49 seconds measured on a synthetic full-size archive using the same reporter and 20,000 resamples. A separate synthetic seal took 13.97 seconds, which is a check on the scaling assumption and is not added again. CPU performance and actual file sizes may vary.

**Sensitivity.** Replace each checkpoint's interior by its own fastest and slowest sampled interior round. Separately replace the complete tail by 10.5 steady rounds, or adjust the mix for assumed per-likelihood costs of 0.04, 0.06 and 0.09 generations. The latter uses the maximum new-generation plus weighted likelihood count within each round. These are planning scenarios, not statistical confidence limits. Six interior samples per checkpoint cannot quantify long-run drift, contention, intermittent failures or all input-dependent decoder lengths.

**Scheduling rule.** For planning, add at least one hour for one recoverable interruption on this host, then 15% contingency and one hour for evidence backup. Increase the restart allowance if startup, seal and repeated cold rounds exceed an hour. Also check the slowest-interior scenario with the same reserve. Baseline VM chip-hours include time when CPUs finish reporting on an allocated VM. They differ from accelerator-active time and from the padded window. An expired or lost VM is outside the single-restart assumption. A projected fit in the remaining lifetime grants no permission to run.

## Reproduce the workload and bounded measurement

Work in a fresh private checkout of [the exact #84 revision](https://github.com/engichang1467/softwhere/commit/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd). Use the [#84 runbook](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/docs/textaware-74-frozen-donor-sites.md) for the required private sources, checksums and `SOURCE` and `BASE` argument arrays. The existing smoke must pass. `EVIDENCE` names this evidence folder. `PRIVATE` is an owner-only work folder outside the input trees. Use the frozen CPU and TPU environments separately. Set `CPU_ENV`, `TPU_ENV`, `SMOKE74` and the existing shared `STUDY_LOCK` explicitly.

```bash
set -eu
umask 077
test "$(git rev-parse HEAD)" = 23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd
test ! -e tools/time_refcoco_donor_probe.py
install -m 600 "$EVIDENCE/time_refcoco_donor_probe.py" tools/time_refcoco_donor_probe.py
echo 'adc68f2e9ee9bc4ad615e272506f0e9e7fd7a11ef01cc571364d5c39634adc55  tools/time_refcoco_donor_probe.py' | sha256sum -c -
export PYTHONPATH="$EVIDENCE:$PWD:$PWD/lookwhere"
export SOFTWHERE_BACKEND=cpu UV_PROJECT_ENVIRONMENT="$CPU_ENV"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync --offline python -m pytest -q -o pythonpath= --rootdir="$EVIDENCE" \
  --confcutdir="$EVIDENCE" -p no:cacheprovider "$EVIDENCE/test_check_probe.py" \
  "$EVIDENCE/test_estimate_replay.py"
uv run --no-sync --offline python "$EVIDENCE/check_probe.py" "${SOURCE[@]}" \
  --schedule "$PRIVATE/schedule.json"
cmp "$PRIVATE/schedule.json" "$EVIDENCE/schedule.json"
```

The bounded invocation below measures inference only. It has no option to start the full experiment. It requires the same host, an unused output, a validated smoke archive and exclusive ownership. Save the status even when a control fails. Keep the log private.

```bash
(
  set -eu
  exec 9<>"$STUDY_LOCK"
  flock -n 9
  export UV_PROJECT_ENVIRONMENT="$TPU_ENV" SOFTWHERE_BACKEND=tpu
  export PY="$TPU_ENV/bin/python" TORCHRUN="$TPU_ENV/bin/torchrun"
  export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
  out="$PRIVATE/probe-1"
  test ! -e "$out" && test ! -e "$out.start" || exit 13
  date +%s > "$out.start"
  set +e
  timeout -k 120s 10800s uv run --offline --no-sync ./tpu/run_tpu_dist.sh \
    -m tools.time_refcoco_donor_probe "${BASE[@]}" --smoke-root "$SMOKE74" \
    --output "$out" --timing-only > "$out.log" 2>&1
  rc=$?
  echo "$rc $(( $(date +%s)-$(cat "$out.start") ))" > "$out.status"
  exit "$rc"
)
```

Verify every private receipt and cross-check overlap with smoke on the CPU. The independent checker rejects partial, conflicting, stale, unbound or extra rank records and writes aggregate timings only. An independent repeat will have different elapsed times.

```bash
uv run --no-sync --offline python "$EVIDENCE/check_probe.py" "${SOURCE[@]}" \
  --schedule "$PRIVATE/schedule.json" --smoke-root "$SMOKE74" \
  --probe "$PRIVATE/probe-1" --output "$PRIVATE/measurement.json"
PIN=$(sha256sum "$PRIVATE/measurement.json" | cut -d' ' -f1)
uv run --no-sync --offline python "$EVIDENCE/estimate_replay.py" \
  --schedule "$PRIVATE/schedule.json" --measurement "$PRIVATE/measurement.json" \
  --measurement-sha256 "$PIN" --output "$PRIVATE/estimate.json"
```

Forty synthetic tests cover scheduling, repeated scalar outputs, anchor counting, distinct score strings, occupancy, time accounting, receipt integrity, scope and failure handling. Keep prompts, per-photo outputs, source files, private paths and credentials out of the public report. The unprofiled sample does not measure XProf utilization or end-to-end deployment latency.
