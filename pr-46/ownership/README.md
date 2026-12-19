# Whose layout helps? SoftWhere at 72 patches

[PR #46](https://github.com/engichang1467/softwhere/pull/46) · [Frozen design](https://github.com/engichang1467/softwhere/blob/4e491fbfa384c219793a1008dd26bcd9b659a164/docs/dense-ownership.md) · [Run order](https://github.com/engichang1467/softwhere/pull/46#issuecomment-7871185322) · [Measured code](https://github.com/engichang1467/softwhere/tree/9f41dc260da55529c1edd681189cb9f9d2dd5997) · [Report](softwhere-pr46.pdf)

Filling eight gaps improves the masks even with a layout borrowed from another scene. The primary test requires a positive lower bound on both the SoftWhere interaction and its advantage over matched LookWhere, separately for both seeds. All four lower bounds fell below zero. The own-layout recall checks also fail. This exploratory result leaves defaults unchanged. [PR #44](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7868501488) defines the donor permutation and probes. [PR #45](https://github.com/engichang1467/softwhere/pull/45#issuecomment-7869997221) defines the gap fills, live controls and cross-shape diagnostic.

## Read the evidence

| Evidence | Contents |
|---|---|
| [Run ledger](runs.csv) · [Measurements](measurements.json) | Attempts including preflight, tested commits, lock and package digests, W&B URLs, rank-zero XProf artifact URLs, model and probe hashes, scoring and timing summaries |
| [Layout scores](layouts.csv) · [All intervals](intervals.csv) | 32 arm rows across both shapes and seeds. Each interval entry identifies the measure, comparison, unit, point estimate and nominal 95% lower and upper endpoints |
| [Quality and timing](quality.json) · [Decision checks](checks.csv) | Full precision, grouped geometry, all contrasts, status of each check, schedule and receipt hashes, PCI bindings, paired blocks and repeat discrepancies |
| [Shape deltas](shape_pixels.json) | Per-policy pixel changes between B8 and B1 on the four own-image policies with matching PR #45 hashes at both endpoints |
| [Per-policy latency](requests.csv) · [Block summaries](blocks.csv) · [Ratios](ratios.csv) | Warm milliseconds, first warmup request on each rank, reference discrepancies, matched block medians and wins. Each original block has a fixed index across both sessions. Execution order changes in B |
| [Profiles](profiles.csv) · [Device counters](telemetry.json) | One row per XPlane with trace and rank information. Sorted tpu-top samples, clock diagnostics and per-rank scoring times. The columns field specifies time, execution slot, measurement-mask bits and four-element arrays ordered by monitor display row |
| [Aggregate positions](location.json) | Exploratory per-site frequency checks for the 64 protected sites and eight removed and inserted sites. Aggregate own and donor counts match independently for each arm |
| [Independent calculation](independent.json) · [Input aliases](groups.json) | Discrepancy between two implementations of the interval estimates, plus timing and device-move checks |
| [Checksums](SHA256SUMS) | SHA-256 for every other file in this directory. The numbered PNGs are the report pages. Each run also has its own rank-zero dashboard and roofline PNG |

### How to interpret the contrasts

All 20,210 ADE20K training records pass through the same partitioning protocol as PR #44. Fifteen exclusions leave 18,176 fit and 2,019 calibration records. Existing weights are frozen. Each evaluation uses 488,668,796 nonvoid pixels and 2,010 distinct scenes. Neither official validation nor COCO-Stuff is used. The seeds revisit the same examples and cannot be pooled as independent replications.

The low-resolution view is 154 × 154. The high-resolution extractor sees 72 positions on the 37 × 37 lattice of a 518 × 518 input. We retain the fixed PR #32 SoftWhere selector for each seed, the original DINOv2 ViT-B/14 extractor and the two PR #44 linear pixel readouts. The balanced sparse readout is named `shared`. The dense-trained readout is named `dense` and is also evaluated on sparse features. Extraction uses BF16 autocast. Selectors and readouts use FP32 and the dense prediction uses five-neighbor interpolation. No optimizer updates take place.

Both selectors use distance-two suppression. Keep the first 16 of 18 slots per SoftWhere map or the first 64 matched LookWhere slots. For gap-8, replace exactly eight slots by greedily taking the largest minimum Euclidean distance to the kept and already inserted sites. Exclude every original site. Ties use the lowest row-major index. Each donor transfers the entire ordered layout, including its anchors. Recipient pixels, prefix, label, batch shape, position in the batch, model and readout remain fixed. The new context can change features at retained positions.

For each selector the interaction is the gap-8 gain on own layouts minus the corresponding gain on donor layouts. The differential subtracts the matched LookWhere interaction from SoftWhere's. A positive own advantage at either fixed geometry does not establish a positive interaction. The per-site maps on the last report page are an additional descriptive check. No border-effect hypothesis was registered.

All quality intervals use 20,000 paired percentile draws with RNG seed 42. Resample the 1,000 connected donor and scene components per seed, keeping all cells, shapes and probes aligned. The 1,008 pairs and one directed triple are fixed. Sum per-class intersection and union across the sampled records before averaging 150-class IoU over positive unions. Recall uses pooled counts of four-connected small components occupying 3–25 patch-mode cells. The eligible group has at least three components and the crowded subset has at least six. Zero-contribution images remain in the sampling frame. The one-hit protection threshold is a lower endpoint of −0.50 percentage points for SoftWhere own gap-8 versus native. Two-hit recall is secondary.

### Timing and numerical agreement

The B8 and B1 scoring jobs use two Ray workers and identical transport batches of 32 across four ranks. Each rank gets eight rows before masking. For B1 the model is called on one real image at a time. The rank counts are 507, 504, 504 and 504. Each replay scores eight layouts with two probes. Report the span from the earliest scoring start through the latest scoring finish. This rate counts recipients, regardless of how many policies were evaluated.

Separate B1 jobs time only the 12 live own-image policies with the balanced readout. The dynamic policies include host-side site selection. The uniform grid reuses fixed coordinates and an interpolation plan, and still computes the image prefix. Start with decoded RGB in host memory, including resize and crop in the request. Stop after a synchronized full 518 × 518 host mask. Ray, file I/O, W&B writes, mask hashing, donor lookup and XProf stay outside the measured interval. All stalls are retained. The first warmup timings can reflect initialization and are excluded from the warm distribution.

Session A keeps the PR #45 assignments. B shifts the whole block to the next physical chip and keeps order within the block. Seed 42 ran A then B, seed 43 ran B then A. Every chip warms on 28 recipients per method. The 32 blocks of 32 distinct scenes each use one active chip at a time. The same 1,024 scenes are reused across sessions and seeds. The 49,152 calls supply 24,576 repeated pairs. Require exact ordered sites, SHA-256 of all mask pixels including void locations, and per-image class counts, against the PR #45 B1 reference and across the pair. This is distinct from equality between B8 and B1.

Ratios compare the named candidate against the named control. Pooled median ratios divide full-session medians. Block ratios divide within-block medians. A strict win requires a ratio below 1. The interval is over the median of the 32 block ratios with 20,000 paired block resamples and seed 42. The earlier speed screen requires a pooled ratio at most 0.95 and at least 25 block wins per comparison. These intervals describe the observed sessions. Device and time effects cannot be separated by this rotation.

Each job profiles four live own-image paths after measurement, with a different method per rank and roles rotated across jobs. XProf uses three warmups then five measured steps. The four ranks profile concurrently, whereas the timing uses a single active chip. Allocation, HBM bandwidth and duty are distinct quantities. The terminal can miss short peaks and its counter sources can lag. Window summaries average all four display rows whenever any rank is measuring. They include idle peers during timing. A monitor row is not a verified process-to-chip mapping. Physical assignment for repeat checks comes from each process’s PCI and VFIO binding. The aggregate XProf artifact contains every rank’s XPlane. The per-run W&B artifact holds the rank-zero profile including its dashboard and roofline.

## Reproduce from public aggregates

Download the directory from the pinned figure commit. From inside it, run the following checks before writing any new files. The first needs only standard Python. The second uses the locked NumPy and Matplotlib versions and writes into a fresh scratch copy to preserve the downloaded files.

```bash
sha256sum -c SHA256SUMS
python3 verify_release.py
```

From the matching repository checkout with the CPU environment already prepared, set `evidence` to the absolute path of this evidence directory.

```bash
set -euo pipefail
work=$(mktemp -d personal/plot46.XXXXXX)
cp "$evidence"/*.json "$evidence"/*.csv "$evidence/render.py" "$work/"
UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" uv run --no-sync python "$work/render.py"
```

The aggregate verifier checks file hashes, recomputes point contrasts and guardrails, and reconstructs block wins, medians and device rotation. The private inputs are necessary for numerical mask checks or recomputing bootstrap intervals from per-image sufficient statistics. The release omits RGB images, ground truth, individual IDs, individual layouts, model weights and credentials.

## Reproduce on the four-chip host

Use the [replay guide](https://github.com/engichang1467/softwhere/blob/9f41dc260da55529c1edd681189cb9f9d2dd5997/docs/dense-replay.md), the original licensed training data, the frozen seed-specific readouts and the authenticated PR #44 and PR #45 archives. The study refuses alternate donors, heads and receipts. The six fixed PR #45 parent hashes are in [the input module](https://github.com/engichang1467/softwhere/blob/9f41dc260da55529c1edd681189cb9f9d2dd5997/lookwhere/dense_ownership.py). The run manifests include their hashes and the PR #44 readout, model, order and shard hashes. A clean checkout alone does not contain the research data.

The measured host was a four-chip TPU v6e in europe-west4-a. The runtime used Python 3.12.16, uv 0.14.0, Torch 2.15.0+cpu with TorchTPU 0.3.0 and libtpu 0.0.54, Ray 2.61.0, W&B 0.31.3, XProf 2.24.3, NumPy 2.5.5 and SciPy 1.18.1. The Torch package suffix identifies the base wheel. The model ran on the TPU extension. The CPU environment on the same host handles Ray data work and statistical analysis. Configure online W&B with the ignored `.env` on that host. Set `SOFTWHERE_SCRATCH` to a private disk path. Each command acquires the study lock. Always use a new trial prefix.

```bash
set -euo pipefail
umask 077
source /etc/profile.d/softwhere-uv.sh
test "$(git rev-parse HEAD)" = 9f41dc260da55529c1edd681189cb9f9d2dd5997
echo 'a4057452922caddb91577bad248a0a334e6cbc6ed9942005c1001df35498b7af  uv.lock' | sha256sum -c -
export SOFTWHERE_BACKEND=tpu DENSE_LOADER=ray-cached DENSE_CHUNK=1 DENSE_WORKERS=2
export WANDB_MODE=online SOFTWHERE_SCRATCH="${SOFTWHERE_SCRATCH:?Set private scratch directory}"
unset WANDB_RUN_ID WANDB_RESUME WANDB_NAME DENSE_LIMIT_FIT DENSE_LIMIT_EVAL
unset DENSE_LATENCY_SOURCE DENSE_SHAPE_SOURCE
trial="pr46-redo-$(date -u +%Y%m%d%H%M%S)"
run_ownership() {
    local tag=$1 role=$2 seed=$3
    shift 3
    WANDB_GROUP="$trial-$tag" DENSE_SEED="$seed" DENSE_OWNERSHIP_ROLE="$role" \
        ./tpu/run_dense_replay.sh ownership "$@"
    sha256sum -c "personal/$trial-$tag/confirmed.sha256"
}
run_ownership ps score 42 --preflight
run_ownership pb single 42 --preflight
run_ownership pt rotate 42 --preflight
run_ownership pv same 42 --preflight
run_ownership s42 score 42
run_ownership s43 score 43
run_ownership b42 single 42
run_ownership b43 single 43
run_ownership a42 same 42
run_ownership r42 rotate 42
run_ownership r43 rotate 43
run_ownership a43 same 43

export UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu" SOFTWHERE_BACKEND=cpu
export WANDB_MODE=disabled OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TPU_VISIBLE_CHIPS="" TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH="$PWD:$PWD/lookwhere"
uv run --no-sync python -m lookwhere.dense_ownership_stats \
   --commit "$(git rev-parse HEAD)" --output "personal/$trial-quality.json" \
   --score42 "personal/$trial-s42/ownership-42" --score43 "personal/$trial-s43/ownership-43" \
   --single42 "personal/$trial-b42/ownership-42" --single43 "personal/$trial-b43/ownership-43" \
   --same42 "personal/$trial-a42/ownership-42" --same43 "personal/$trial-a43/ownership-43" \
   --rotate42 "personal/$trial-r42/ownership-42" --rotate43 "personal/$trial-r43/ownership-43"
```

The four preflight commands above use the final code for new checks. The original ps, pb and pt used [the first implementation](https://github.com/engichang1467/softwhere/tree/e758be65124f9cb0140eed5afd0728eb3f7777e3). We added explicit physical device identity checks and bound labeled XProf traces to receipts before pv and all measured jobs. The two scoring preflights used 259 recipients from seed 42 with full donor lookup. Each timing preflight used 16 scenes. None contributes to a reported interval. See [the run ledger](runs.csv) for each commit and artifact.

With the private original outputs mounted in their original locations, run the following from the measured code checkout using the CPU settings above. For a fresh replay replace the `pr46-k72-` group prefix in the auxiliary readers with your fresh prefix and pass the new quality JSON. The originals bind the public hashes and will differ from newly timed sessions.

```bash
uv run --no-sync python "$evidence/independent.py" "$evidence/quality.json" "$evidence/groups.json" "personal/$trial-audit.json"
uv run --no-sync python "$evidence/location.py" "$evidence/groups.json" "personal/$trial-location.json"
cmp "$evidence/location.json" "personal/$trial-location.json"
```

The auxiliary pixel reader `shape_public.py` expects `personal/owner46/groups.json` and writes `changes42.json` and `changes43.json` there. It first compares both endpoint stamps with PR #45, then computes descriptive pixel counts from those archived diagnostics. The fraction of valid pixels that changed and the count of changed full masks answer different questions.
