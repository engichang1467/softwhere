# Frozen K72 donor replay and isolated generation profiles

[Research issue](https://github.com/engichang1467/softwhere/issues/74) · [Registered family](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8111905412) · [Historical runbook](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/docs/textaware-74-frozen-donor-sites.md) · [Forecast](../../issue-73/timing/forecast.md)

**Only the profiles were complete when this launch record was written.** The historical 1,538-photo replay began on one four-chip TPU v6e at 09:12:22 UTC, 27 December 2026. It uses 5,068 expression pairs per checkpoint. Follow the [live counts](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/sw74livea36abf4e) and [tracker](https://github.com/engichang1467/softwhere/issues/73) for the handoff. No training, RefCLEF scores or eligibility decisions are part of this study.

## Separate profile results

[W&B capture run](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/sw74xp68174c40) · [Download XProf and Kineto summaries](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/textaware-74-crossed-generation/v0) · [Compact public counters](profiles-visible.json)

![Instrumented scalar generation times and event coverage on four checkpoints](markers.svg)

We measured `wrong_swapped`. The paired expression supplies the recipient-image sites. A reciprocal donor supplies the pixels and the prefix. The recipient expression, marker, frame and K72 remain fixed. The first historical pair on each rank, direction zero, was prepared once per checkpoint using the original frozen code. Each call used the unpadded scalar decoder with no KV cache. Markers cover generation, box parsing and synchronization after media preparation.

Each of B42, D42, D43 and B43 used all four local ranks. Profiling serialized the rank owners, with three warmups and five active calls per owner. All 128 calls reproduced the corresponding sealed smoke prediction exactly. The CPU reader independently verified 16 XPlanes and 16 Kineto traces, checked 80 active markers and required positive TPU activity inside each marker. It validated the original input and checkpoint hashes, rank ownership, trace digests, launcher exit and the retained event filter.

| Fit | Median marker, ms | Range of rank medians, ms | TPU event coverage | XProf duty cycle | Program HBM bandwidth, GiB/s | Roofline efficiency |
|---|---:|---:|---:|---:|---:|---:|
| B42 | 1,553.34 | 1,521.85–1,555.87 | 10.39% | 10.1% | 72.71 | 4.77% |
| D42 | 1,566.37 | 1,524.87–1,605.01 | 10.20% | 9.9% | 71.45 | 4.68% |
| D43 | 1,534.46 | 1,521.71–1,556.98 | 10.39% | 10.1% | 72.81 | 4.77% |
| B43 | 1,555.73 | 1,519.99–1,586.93 | 10.30% | 10.0% | 72.09 | 4.73% |

![Roofline from inclusive XProf program totals and HBM bandwidth](roofline.svg)

The roofline graphic uses the XProf program ceilings of 946,700 GFLOP/s and 1,525.5 GiB/s. Arithmetic intensity was 30.33 FLOP/byte. The corresponding bandwidth ceiling was 49.68 TFLOP/s and the mean of the four program-rate medians was 2.35 TFLOP/s. These program-level measurements do not identify the cause of idle intervals. A systems follow-up should separately time host dispatch, scalar stop checks and per-token device waits after the current study. Preserve the registered decoder and independently check any alternative against #72.

**Limits.** This measures repeated generation for one historical request per rank and checkpoint. It cannot establish any accuracy effect, population latency, end-to-end speedup or all-rank throughput. Coverage measures the union of device intervals within each marker. Duty cycle comes from a distinct XProf measurement. The retained traces do not support allocator peaks or MXU utilization. Keep those fields missing. Any later `tpu-top` display samples are operational data only.

**Excluded attempt.** Host tracer level 2 hit the native one-million-event limit. We interrupted that profiling attempt after 188 seconds and preserved it separately. A fresh level-0 capture retained CPU user markers and device activity in 1,433 seconds. The accepted files had 460,923–463,248 trace events apiece, zero event-limit warnings, and 16 host-association warnings. We checked marker order and device overlap directly and make no host-operator attribution. No profile timing enters the unprofiled full replay.

The logged artifact contains reviewed numeric summaries and trace hashes only. We downloaded both files and verified their digests and all 47 tracked metrics. The first readbacks preceded W&B summary propagation. Raw traces, activation values, individual predictions, photos, prompts and environment files must remain private.

| Commitment | SHA-256 |
|---|---|
| Historical inputs | `6146865125ce91e3a308b6d386e5d6fd1065bc35654a7c4d19f5ea38b93eeaa5` |
| Smoke | `6c3eed4248060c10dd4859820eb8d4d7c6eaf8819003561fbc3642cd27122643` |
| Full registration | `a36abf4ec26b42b312fbf081100994a1fb4f16cb6ea871d30c183802cade001c` |
| Accepted profile code | `68174c40805b992f5488b7099155395846b0aa0f638f4c66fd72b8182af111c6` |
| XProf summary | `dd1c4cdfd9d689050c346ca981665b7015f06fa4dce28ac3c603215955cbd7c0` |
| Timing summary | `0e72aea81be07bce1f023cdc3196cd7520884177eec76a042919ef57181d3921` |

## Reproduce in isolated directories

Use a private checkout at `23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd`. Recreate the pinned CPU and TPU environments separately using the repository's uv lock. Use exactly one hardware extra per environment plus the TextAware dependencies. Supply the original `SOURCE` and `BASE` shell arrays and `SMOKE74` from the [frozen runbook](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/docs/textaware-74-frozen-donor-sites.md). Both runs require the historical private data, Qwen3-1.7B, DINOv2 ViT-B/14, original 154 and 518 views and the four update-128 FP32 reruns. Treat `WORK` as a fresh, private, absolute path containing the scripts from this directory. Use the host study lock. Never merge the timing sample, smoke, excluded attempt or profiling tree with `frozen`.

```bash
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH="$WORK:$PWD:$PWD/lookwhere:$PWD/tests"
exec 9<>"$STUDY_LOCK"
flock -n 9
export UV_PROJECT_ENVIRONMENT="$CPU_ENV" SOFTWHERE_BACKEND=cpu
uv run --offline --no-sync python -m tools.run_refcoco_donor_sites "${BASE[@]}" --preflight
uv run --offline --no-sync python -m pytest -q --rootdir="$WORK" --confcutdir="$WORK" \
  -o pythonpath= -p no:cacheprovider "$WORK/test_finalize74.py"
export UV_PROJECT_ENVIRONMENT="$TPU_ENV" SOFTWHERE_BACKEND=tpu
export PY="$TPU_ENV/bin/python" TORCHRUN="$TPU_ENV/bin/torchrun"
TPU=(uv run --offline --no-sync ./tpu/run_tpu_dist.sh)
COMMON=("${BASE[@]}" --full --smoke-root "$SMOKE74" --pairs-per-batch 4)

# Separate generation capture. The flag selects the verified inputs, not full scoring.
date +%s > "$WORK/xprof2.start"
set +e
"${TPU[@]}" "$WORK/profile_crossed_l0.py" "${COMMON[@]}" \
  --output "$WORK/xprof2" > "$WORK/xprof2.log" 2>&1
rc=$?
set -e
echo "$rc $(( $(date +%s)-$(cat "$WORK/xprof2.start") ))" > "$WORK/xprof2.status"
test "$rc" = 0
grep -q '^PROFILE_SET_OK ' "$WORK/xprof2.log"

# The unprofiled study is a different process with its own output and log.
date +%s > "$WORK/initial.start"
set +e
"${TPU[@]}" -m tools.run_refcoco_donor_sites "${COMMON[@]}" \
  --output "$WORK/frozen" > "$WORK/initial.log" 2>&1
rc=$?
set -e
echo "$rc $(( $(date +%s)-$(cat "$WORK/initial.start") ))" > "$WORK/initial.status"
test "$rc" = 0
export UV_PROJECT_ENVIRONMENT="$CPU_ENV" SOFTWHERE_BACKEND=cpu
unset PY TORCHRUN
pin=a36abf4ec26b42b312fbf081100994a1fb4f16cb6ea871d30c183802cade001c
uv run --offline --no-sync python -m tools.report_refcoco_donor_sites \
  "${SOURCE[@]}" --root "$WORK/frozen" --registration-sha256 "$pin" \
  --output "$WORK/verified-aggregate.json" > "$WORK/analysis.log" 2>&1
date +%s > "$WORK/verification.end"
```

Only an identical interrupted scoring registration may use `--resume`. Preserve previous logs. A conflict marker, changed source hash, missing smoke overlap, failed launcher or missing seal blocks release. Do not restart scoring on a publication failure. Verify the original publication receipt through the CPU-only readback path. For profile conversion use `verify_profiles.py FIT RANK` for each of the 16 sealed profile ranks, then `verify_profiles.py` and `score_profiles.py`. The original audit binds the excluded attempt separately. A fresh reproduction should retain its own exclusion metadata and must never synthesize the rejected logs.

## What determines the scientific result

The registered four primary contrasts are B42/B43 image-and-prefix effects at own sites and D42/D43 recipient minus donor swap effects. All invalid boxes are misses at IoU ≥ 0.5. Average within photo and resample donor-linked contrasts as 769 whole reciprocal groups. Use seed 42, 20,000 paired draws and two-sided Bonferroni-adjusted 98.75% intervals. Preserve the [#72 negative result](https://github.com/engichang1467/softwhere/pull/72#issuecomment-8108982477). No interim effects enter a decision. The [RefCLEF checks](../../issue-73/readiness/README.md) are independent and cannot be cleared by this historical comparison.
