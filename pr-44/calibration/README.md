# ADE20K calibration on four TPU v6e chips

This is the aggregate evidence for [SoftWhere PR 44](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7864731494). It covers the two-seed training-partition replay. Official validation, independent confirmation, selector training and single-request deployment timing remain separate.

The split omits nine exact and six reviewed near matches to official validation. It uses 18,176 training images in 18,105 scenes for fitting and 2,019 in 2,010 other scenes for calibration. The pooled dense metric sums per-class intersections and unions before averaging across nonempty classes. Each confidence interval conditions on the fitted weights.

## Reading the files

* Open `ade-calibration.pdf` for the twelve figures, also stored individually as 01–12 PNGs. The XProf dashboard and roofline exports come directly from the run artifacts. Each refers to rank 0. Per-rank readbacks and XPlane checksums are in `measurements.json`.
* `cells.csv` contains all 178 distinct policy, budget and seed combinations. `effects.csv` reports paired candidate-minus-control changes in dense mIoU, in percentage points. Nominal 95% percentile intervals use 20,000 whole-image or scene draws with RNG seed 42. Grid contrasts are additional exploratory checks. The four systems runs yield two distinct seeds. There is no aggregation across executions as independent replicates.
* `quality.json` adds per-map allocation, hit counts and the crowded ordering test. Eligible images contain at least three nonvoid 3–25 cell connected regions, crowded images at least six. The K=72 diagnostic uses connected groups of donors and scenes when comparing the recipient's own map with its assigned map. It reports the change in this contrast from D1 to D2 for spatial softmax and raw score pooling.
* `parity.json` checks the four prior complete budgets, fresh versus recovered runs, both pairs and the mid-fit restart. K=219 was only partial on the interrupted run, so the recovery entry marks it unmatched. All checks compare ordered site arrays, masks by digest, class counts, coverage, analysis, the readout and AdamW state.
* `measurements.json` groups the verified W&B records, source revisions, input digests, per-budget timing and summaries, plus XProf summaries for each chip. Follow each run URL and the profile artifact link with project access. The pooled rates use the all-rank fit interval. Scoring uses rank 0 elapsed time through the final four-rank barrier per budget and includes the last partially padded batch. Torchrun duration includes analysis, profile, startup and shutdown. Queue warmup and launch overhead affect the different windows differently.
* `telemetry.json` rows contain UNIX seconds, four HBM percentages, four TensorCore percentages and four duty-cycle percentages, in chip order. Samples are sorted and taken from the shared tpu-top pane. Multiple polls can capture the same display frame. Polling can miss transient peaks. Profiled memory bandwidth and peak allocation are distinct measurements.
* Check the download with `sha256sum -c SHA256SUMS` from this directory. To rebuild the report, run `UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" uv run --no-sync python personal/pr44-evidence/render.py` from the repository root, after placing the files together under `personal/pr44-evidence` with the pinned plotting environment on a cloud host. The renderer reads adjacent aggregates. Image generation needs no checkpoints or data access.

## Hardware and versions

One four-chip v6e host in europe-west4-a, one TorchTPU rank per chip and a CPU-only Ray session (12 CPUs, 4 GiB object store, queue depth two). uv 0.14.0, Python 3.12, torch 2.15.0+cpu with torch-tpu 0.3.0 and libtpu 0.0.54, torchvision 0.29.2+cpu, timm 1.0.32, Ray 2.61.0, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, Matplotlib 3.11.2, W&B 0.31.3 and XProf 2.24.3. The torch CPU wheel supplies PyTorch to the TorchTPU backend. All fits and scoring use TPU devices. The CPU environment handles ingestion, verification, statistics and rendering. Lockfile SHA-256 `a4057452922caddb91577bad248a0a334e6cbc6ed9942005c1001df35498b7af`.

## Run key

| Key | Purpose |
|---|---|
| pair, pair43 | Six alternating fit windows per seed with exact state checks |
| tail, window4 | 67 fitting and 259 calibration rows, one versus four grouped transfers |
| fitcore, fitfast | Continuous 32-step fits and separate K=72 fit profiles |
| recover, recover2 | Diagnostic retries on the historical revision. Both failed a late Ray shutdown check. Excluded from accepted measurements |
| preflight | Post-fix 67/259 padded-tail run with a separate profile |
| recover3 | Pinned seed-42 readout recovered for scoring, with zero updates |
| core42, fast42 | Full data at seed 42, Core first |
| fast43, core43 | Full data at seed 43, cached index first |
| mid42 | Verification of the last 68 updates from a private checkpoint at update 500 |

The 13 base policies share a frozen LookWhere DINOv2 ViT-B/14 extractor and a single linear dense readout per seed. Two 12-policy pooled-score panels at K=72 provide diagnostics. LookThere uses a forced count. A cell is one policy at one budget and one seed. W&B links, capture limitations, launch commands, recovery steps and decisions are in the PR discussion.

## Reproduce the checks

For the bounded Ray comparisons and the padded-tail trial use the [initial benchmark revision](https://github.com/engichang1467/softwhere/commit/404825c8cacb67c523f8a95fa445938666cdea2e). For the four fresh runs, successful score-only replay, interrupted fit check and post-fix preflight use [d86d330c](https://github.com/engichang1467/softwhere/commit/d86d330c7c58f0b100b8e08799a4512ae345209c). The two rejected Ray sessions used [56119768](https://github.com/engichang1467/softwhere/commit/56119768764ec85e98cd08957f3a15c56823446a), the original run revision. The [input setup](https://github.com/engichang1467/softwhere/blob/d86d330c7c58f0b100b8e08799a4512ae345209c/docs/dense-replay.md#running-the-replay) specifies the private ADE data, six model files, separate locked CPU and TPU environments and verification steps. The discovery and scratch commands run on the study VM.

Use the existing credential file on the cloud host. Each job uses a new W&B group. The calibration compares Ray Core with the same worker queue and a cached-index reader plus retained pixel activations. Logged label and weight hashes are in the aggregate files. The original readout was restored for scoring only, and the mid-fit run restores 500 of 568 updates on the exact training revision.

```bash
export DENSE_WORKERS=2 DENSE_CHUNK=1 WANDB_MODE=online
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage44/scratch"
unset DENSE_LIMIT_FIT DENSE_LIMIT_EVAL
run_calibration() {
  local seed=$1 arm=$2 loader=ray-core
  local -a extra=()
  if [[ "$arm" == cached ]]; then
    loader=ray-cached
    extra+=(--retain-pixels)
  fi
  DENSE_LOADER="$loader" DENSE_SEED="$seed" WANDB_GROUP="pr44-$arm-$seed-$SUFFIX" \
    ./tpu/run_dense_replay.sh pilot --budgets 16 72 128 136 219 --common \
      --score-chunk 8 --metric-workers 4 --policy-batch 1 "${extra[@]}" --profile
}
SUFFIX=$(date -u +%Y%m%dT%H%M%SZ)
run_calibration 42 core && run_calibration 42 cached &&
  run_calibration 43 cached && run_calibration 43 core
```


### Speed and tail commands

Run each line with a new W&B group, using the common settings above. The examples use `SUFFIX` as a unique ID. Every timing command uses all four ranks under the study lock. The preflight uses the same 67/259 pilot fit and scoring limits as the window checks, plus a separate profile.

```bash
for seed in 42 43; do
  WANDB_GROUP="pr44-compare-$seed-$SUFFIX" DENSE_SEED="$seed" DENSE_LOADER=ray-core \
    ./tpu/run_dense_replay.sh speed --change combined || exit 1
done
for arm in trace-core trace-retained; do
  WANDB_GROUP="pr44-$arm-$SUFFIX" DENSE_SEED=42 DENSE_LOADER=ray-core \
    ./tpu/run_dense_replay.sh speed --change "$arm" || exit 1
done
for window in 1 4; do
  WANDB_GROUP="pr44-window-$window-$SUFFIX" DENSE_LOADER=ray-cached DENSE_SEED=42 \
    DENSE_LIMIT_FIT=67 DENSE_LIMIT_EVAL=259 \
    ./tpu/run_dense_replay.sh pilot --budgets 16 72 128 136 219 --common --retain-pixels \
      --metric-workers 4 --score-chunk 8 --policy-batch 1 --transfer-window "$window" || exit 1
done
```

The post-fix preflight ran on the same revision as the complete fits. The wrapper captures a separate five-step XProf trace after a three-step warmup.

```bash
WANDB_GROUP="pr44-preflight-$SUFFIX" DENSE_SEED=42 DENSE_LOADER=ray-cached \
  DENSE_LIMIT_FIT=67 DENSE_LIMIT_EVAL=259 \
  ./tpu/run_dense_replay.sh pilot --budgets 16 72 128 136 219 --common \
    --score-chunk 8 --metric-workers 4 --policy-batch 1 --retain-pixels --profile
```

### Recovery checks

The original [interrupted calibration](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/hna5hted) had a completed fit. Supply a private snapshot with its original manifest and readout. Set `ORIGINAL` to the directory holding those two files and `STAMP` to the trusted checkpoint digest. Preserve all original files. To verify historical parity, also retain the original fit receipts, timing records, four complete budget reports and their four-rank shards. The first 76 cells are comparable. There was no complete K=219 report at interruption.

```bash
STAMP=63ee58f284c878dfe0fe60b1c774900f3aacb6309a45fbbe32af9916adf00714
DENSE_SEED=42 DENSE_LOADER=ray-core WANDB_GROUP="pr44-score-$SUFFIX" \
  ./tpu/run_dense_replay.sh pilot --budgets 16 72 128 136 219 --common \
  --score-chunk 8 --metric-workers 4 --policy-batch 1 --profile \
  --score-from "${ORIGINAL:?original pilot directory}" --score-sha256 "$STAMP"
```

### Mid-fit restart

This test uses the optimized seed-42 data order. Under the same tested source revision, copy the intermediate `readout.pt` together with `run.json` to a new, protected directory. The source can be captured immediately after a scheduled save and verified with PyTorch `weights_only=True`. Retain the original. Our input SHA-256 was `5e732994172bbb16c707297e2037d1c7e92707f82900b947989676418416c84e`. Check both AdamW step counters, cursor 500 and the digest of the full input configuration. All four ranks must share that directory. A re-created checkpoint can have a different file digest. Pin the digest independently before a new restart.

Use a new online W&B group and a fresh operating directory, check sufficient storage, and run from a clean checkout. Hold `personal/tpu-study.lock` throughout. Within that exclusive session provision a private CPU Ray address using the same launcher settings, **without changing the archived training revision**. Point `TRIAL` at the new pilot directory that contains only the two copied files before launching. Set `DENSE_RAY_ADDRESS` and use the following worker command. Close and wait for the supervisor before accepting the result.

```bash
SOFTWHERE_BACKEND=tpu SOFTWHERE_AMP_DTYPE=bfloat16 \
  ./tpu/run_tpu_dist.sh -m lookwhere.dense_replay pilot --loader ray-cached --retain-pixels \
  --seed 42 --groups personal/ade-neighbors --workers 2 --chunk 1 --policy-batch 1 \
  --budgets 16 72 128 136 219 --common --profile --score-chunk 8 --metric-workers 4 \
  --output "${TRIAL:?fresh restart copy}" --resume
```

Verify the original checkpoint again after replay. Require a zero exit status, no fatal markers in the study log, four per-rank fit receipts starting at 500 and the final launcher checksum of `complete.json`. Verify the final optimizer tensors, probe, all 89 policy and budget combinations, and the 68-step suffix of the logged losses and gradient norms against the uninterrupted cached fit. For the complete procedure, see [the exact restart supervisor and verifier](restart.md). The four receipts identify the starting cursor. We did not independently attest the loaded bytes on each rank. The mid-fit verification shares the seed and data. It is excluded from all speed and accuracy rankings.
