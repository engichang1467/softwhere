# SoftWhere TextAware four-chip pilot
This is an engineering replay on training captions. It ends after 128 of 2,000 scheduled alignment updates for each arm. No localized questions, ADE20K evaluation, COCO-Stuff evaluation or serving measurements enter this study.

## Environment and inputs

Use one four-chip v6e TPU, one locked training job at a time. Use the project's uv lockfile and its documented TorchTPU and CPU extras in isolated environments. The input checks need the Ray and TextAware dependencies in the isolated CPU environment. Use a separate process for each capture. The first reports ran on a separate CPU environment on the vision host. Later reports ran on the training host with the TPU backend disabled and matched analysis package versions. Only the reporting process had access to W&B.
- [Preregistration](https://github.com/engichang1467/softwhere/commit/1f6d86eb040efe642a35e6949de4085e447362ee)
- [Training and selector profile launcher](https://github.com/engichang1467/softwhere/commit/5406032baa85bdccdf03fa3debd47f15894f44fa). For the exact revision history, use the first-step and source revisions in `lineage.csv`. The selector was distilled earlier in this PR.
- [Caption profiler and CPU reporting](https://github.com/engichang1467/softwhere/commit/11d7dc214927a4cc166ac6f67a15af2827687c3f). The synchronization fix is outside the capture window. It holds the remaining workers until the primary worker checks the four traces.
- LLaVA-Pretrain revision `70f9d1e5e1a697fe35830875cfc7de1dd590d727`. Use your own authorized copies of the pretrained models and caption data. Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Use the LookWhere DINOv2 checkpoint with digest below.
- The Bash snippets assume the repository root as the current directory, executable `tpu/run_tpu_dist.sh` and absolute input, output and interpreter paths. Use a fresh output root. Set RAW to the extracted source, DATA to the accepted caption view, CACHE to the pinned tokenizer/model cache, TEACHER to the visual checkpoint, AUDIT to a new verification folder, CPU to the CPU Python, OUTPUT to the pilot root, PROFILE to the profile root, and REPORT to a fresh report directory. Disable network access to remote weights once staged. Keep the private input and checkpoint directories off public branches.

### Check the corpus


```bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export HF_HUB_DISABLE_TELEMETRY=1 RAY_USAGE_STATS_ENABLED=0 TOKENIZERS_PARALLELISM=false
export PY="$PWD/.venv/bin/python" TORCHRUN="$PWD/.venv/bin/torchrun"
cpu() {
  SOFTWHERE_BACKEND=cpu TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$CPU" "$@"
}
echo "14c6bc607aca099e54ae717c4707f76b89b5552259e2bb586c87c53f0442aea1  $TEACHER" | sha256sum -c -
exit_check=0
cpu -m tools.verify_textaware_inputs --data-dir "$RAW" --cache-dir "$CACHE" \
  --output-dir "$AUDIT" --workers 32 || exit_check=$?
test "$exit_check" = 1
manifest=blip_laion_cc_sbu_558k.json
digest=8b078512ab93192e52aca5e4863eca569b4791fb8ee505e607d97c778a0a4790
echo "$digest  $AUDIT/private/$manifest" | sha256sum -c -
```

Exit 1 means quarantine review is required. Confirm that the 13 rows have invalid answer spans and match the audited source. A fatal failure or a different accepted manifest means this is a different run. Use the accepted manifest at the root of DATA alongside the same relative image files. Our accepted view used regular files and hardlinks. Make sure the accepted manifest cannot overwrite its source. Never publish the private quarantine or input rows.

```bash
echo "$digest  $DATA/$manifest" | sha256sum -c -
mkdir -p "$OUTPUT" "$PROFILE"
for s in 42 43; do
  cpu -m tools.textaware_ray_parity --data-dir "$DATA" --cache-dir "$CACHE" \
    --lookwhere-checkpoint "$TEACHER" --output "$OUTPUT/ray-$s.json" \
    --examples 256 --seed "$s" --actors 4 --length 128
done
```

Check both parity receipts before fitting. The actor check covers 256 rows per seed across four ranks. It compares transformed tensors, masks, token IDs, answer labels and order. The native loader supplies training. Ray setup timing comes from a small sequential test with potential cache effects.

### Train and exercise recovery

The visual teacher and language backbone stay frozen. The two seeds use separate 600-update selector warm starts. Each alignment arm restores only its own seed's distilled selector and begins with fresh trainable parameters and optimizer state. The four physical ranks each see one example per microbatch, with 64 accumulation steps for effective batch 256.

```bash
export SOFTWHERE_BACKEND=tpu
common=(
 ./tpu/run_tpu_dist.sh -m textaware.train
 --device tpu --llm qwen3 --data-dir "$DATA" --cache-dir "$CACHE"
 --lookwhere-checkpoint "$TEACHER" --output-dir "$OUTPUT"
 --batch-size 4 --grad-acc-steps 64 --distill-steps 600 --max-steps 2000
 --fixed-padding --max-seq-len 128
 --num-foveal-tokens 4 --topk-patches 72 --nms-min-dist 2
 --lr 0.0001 --warmup-ratio 0.03 --weight-decay 0 --max-grad-norm 1
 --diversity-loss-weight 0 --num-workers 0 --save-steps 32 --wandb-mode disabled
)
check_run() {
  cpu -m tools.textaware_recovery_audit --root "$OUTPUT" --seed "$1" --stage "$2" \
    --update "$3" --input-summary "$AUDIT/summary.json" --manifest "$DATA/$manifest" \
    --manifest-sha256 "$digest" "${@:4}"
}
for s in 42 43; do
  "${common[@]}" --seed "$s" --distill-only --distill-stop-after-updates 1
  first="$OUTPUT/seed-$s/distill-boundary-1.pt"
  test ! -e "$first"
  cp "$OUTPUT/seed-$s/distill.pt" "$first"
  check_run "$s" S 1
  "${common[@]}" --seed "$s" --distill-only
  check_run "$s" S 600 --previous "$first"
done
for run in A42 C42 B42 D42 D43 B43 C43 A43; do
  s="${run:1:2}"
  a="${run:0:1}"
  dir="$OUTPUT/seed-$s/seed-$s-$a"
  test ! -e "$dir"
  for stop in 1 128; do
    "${common[@]}" --seed "$s" --arms "$a" --check-answer-every 32 \
      --stop-after-updates "$stop"
    if test "$stop" = 1; then
      check_run "$s" "$a" 1
    else
      check_run "$s" "$a" 128 --previous "$dir/checkpoint_64.pt"
    fi
  done
done
```

AdamW uses LR 0.0001, zero weight decay, gradient clipping at 1, a 60-update warmup on the alignment schedule and cosine decay to 1% of peak. K72, four maps, max aggregation, distance 2, 154 and 518 pixel views, 128 text tokens, and a spatial KL coefficient of 1 remain fixed. A/C use MLP and B/D use gated cross-attention every four layers. C/D condition the selector on the question. Probes use answer loss alone at updates 1, 32, 64, 96 and 128. Magnitudes come from rank zero with distributed pass checks. Parameter deltas are measured from update 1. The hashes in `lineage.csv` bind actual checkpoints, schedules, source commits, accepted manifest and optimizer digests. A new fit can produce new tensor hashes.

### Separate profiles and aggregate report

Use the actual corresponding checkpoint digest for each capture. Profile after its training process exits. The profiled replay performs forward and backward passes with zero optimizer updates. The full schedule below shows the pilot shapes. Keep each profile in a new directory. The two initial failed replays are excluded from the measurement tables.

```bash
for run in S42 S43 A42 C42 B42 D42 D43 B43 C43 A43; do
  s="${run:1:2}"
  a="${run:0:1}"
  weights="$OUTPUT/seed-$s/distill.pt"
  if test "$a" != S; then
    weights="$OUTPUT/seed-$s/seed-$s-$a/checkpoint_8192.pt"
  fi
  pin=$(sha256sum "$weights" | cut -c1-64)
  ./tpu/run_tpu_dist.sh -m tools.profile_textaware --pilot-dir "$OUTPUT" \
    --data-dir "$DATA" --lookwhere-checkpoint "$TEACHER" --cache-dir "$CACHE" \
    --arm "$a" --seed "$s" --warmup 3 --active 5 --output "$PROFILE/$run" \
    --checkpoint-sha256 "$pin"
  cpu tools/textaware_profile_figures.py "$PROFILE/$run" \
    --output "$PROFILE/$run-figures" --seed "$s" --arm "$a"
done
cpu tools/textaware_pilot_report.py "$OUTPUT" "$REPORT" --check-answer-every 32 --allowance-pct 20
```

The training launchers disable in-process W&B to keep timing separate. After recovery the reporting worker logs aggregate rows, media and XPlanes to W&B. It reads back the history, configuration and artifacts before publication. See `links.csv`, `verified.json` and `ranks.csv`. Each XProf artifact contains the four rank files in a plugins/profile tree. Download the artifact in W&B and open its log directory in XProf. Credentials, pretrained weights, raw prompts and private journals stay outside the public release.
Compare cross-entropy and spatial KL only within seed and connector for the final 32 updates. These are correlated training trajectories. Use `launchers.csv` for elapsed processes, `training.csv` for the instrumented update durations and `sensitivity.csv` for projection assumptions. Backup transfers overlapped parts of the pilot. Startup, profiling, monitoring, evaluation and storage contention cannot be separately identified from those differences.

## Read the measurements

The timing tables use different clocks. Each launcher records its own start and stop. Sum the two process durations for a trial and divide 32,768 by this sum for the launcher rate. The recovery check between launches, the separate profiling job and the reporting process are outside that timer. The update timer also excludes answer probes and saves. The four-chip telemetry uses the resumed process from second 120 to five seconds before exit. Take the median for each chip over this interval, then the median across the four chips. The peak sampled HBM percentage instead includes both processes. See `chips.csv`, `sampling.csv` and `telemetry-10s.csv` for the time coverage, per-chip statistics and binned traces.

The first update of each fit is a deliberate recovery exercise. Inspect `lineage.csv` for the initial checkpoint, recovered state, selector and optimizer hashes. The answer-only gradient probes run on the final microbatch after each selected optimizer step. For image-only arms the test replaces question token IDs with different, non-image IDs and checks equality of the ordered site indices. This is an invariance control. The conditioned arms require a gradient into the question projection. Neither result establishes a correct change in the attended object.

Use `contrasts.csv` to inspect question-conditioned minus image-only cross-entropy and spatial KL at updates 97–128. CE averages the answer-token means of individual examples, with equal weight per example and per update. No held-out quality estimate is inferred. For the time projection, include both selector totals once, plus 2,000 times each alignment run's mean update time. For sensitivity, count the observed first 128 updates once and estimate the remaining 1,872 updates per arm using either updates 33–128 or 97–128. The 20% allowance is an assumption across the entire projection.

## Repeat the XProf check

The W&B XProf artifacts contain the actual distributed XPlanes. Verify the four per-run digests in `verified.json` before opening them. The files are under `plugins/profile/<tag>/rank-<index>.xplane.pb`. The original capture had three warmup microbatches followed by five active microbatches. To check the memory summary on a CPU-only interpreter, work from the measured profiler revision and the original artifact files in a fresh directory. Set `PROFILE_EXPORT` to the parent of a separate subdirectory per tag. Set `RELEASE` to the public result directory.

```bash
export PROFILE_EXPORT RELEASE
cpu - <<'PY'
import csv, hashlib, json, os, tempfile
from pathlib import Path
from tools.textaware_profile_figures import _memory
from xprof.convert import raw_to_tool_data as rtd

root = Path(os.environ["PROFILE_EXPORT"])
with (Path(os.environ["RELEASE"]) / "ranks.csv").open() as f:
    for row in csv.DictReader(f):
        tag, rank = row["tag"], row["rank"]
        p = root / tag / "plugins" / "profile" / tag / f"rank-{rank}.xplane.pb"
        data = p.read_bytes()
        assert hashlib.sha256(data).hexdigest() == row["xplane_sha256"]
        for attempt in (1, 2):
            with tempfile.TemporaryDirectory() as tmp:
                obj, _ = rtd.xspace_to_tools_data_from_byte_string(
                    [data], [str(Path(tmp) / p.name)], "memory_profile",
                    {"use_saved_result": False})
                stats, (t, _) = _memory(json.loads(obj))
                assert t == sorted(t)
                assert stats["peak_hbm_gib"] == float(row["peak_hbm_gib"])
                print(tag, rank, attempt, stats["span_ms"], stats["sampled_peak_gib"])
PY
```

The authoring process used XProf 2.24.3 and each source file's original basename. Different names may affect host labels. Each XPlane was converted twice more, each time with a fresh temporary directory. See `xprof-repeatability.csv` for the original and repeated readings, and `xprof-stability.csv` for the range per rank. The sampled timeline can vary across conversions. The quoted capture peak comes from the allocator summary. A sampled span is unsuitable for measuring step time. Keep the training telemetry and replay evidence separate.

