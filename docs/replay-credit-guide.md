# K72 credit assignment during training

[Study question and preregistration](replay-credit.md) · [PR #54 discussion and evidence](https://github.com/engichang1467/softwhere/pull/54) · [Frozen intervention protocol](budget-replay-guide.md)

The treatment changes a training label. After the same eligible neighbor is
forced, **direct exchange** holds every other patch fixed. **Replay** preserves
the prefix and reconstructs the suffix, including later maps, by greedy
non-maximum suppression (NMS). The classifier and spatial interpolation see
each candidate through a fresh extraction. During evaluation no alternative,
reward, or suffix reconstruction enters the selector.

## Reproduce the measurements

Use a clean checkout of `43f6baddc0320886433aa0f9ada10c8a696e19c3`
on the four-chip v6e host. This pins measurement independently of reporting
changes. Both commits use the same `uv.lock`. Check all four devices and
start with a free study lock on the data disk. Use a single series at a time.
The persistent `softwhere:0.1` pane must already be displaying tpu-top.
Keep the TPU environment in `.venv` and a separate CPU environment with
Ray at `personal/cpu`. Preserve the ignored `.env` for W&B authentication.
Do not pass credentials on the command line.

Stage the authorized ADE20K training images, masks, input cache, DINOv2
ViT-B/14 checkpoint, PR #32 heads, PR #44 readout and audited partitions.
The [input setup](dense-replay.md) and [batch-one controls](budget-replay-guide.md)
give their provenance. Use `personal/dense-data` and `personal/dense-assets` for the views and weights. The study also needs these private inputs.

- `personal/ade-audit`, `personal/ade-neighbors`, `personal/readout44/release/quality.json`
  and `personal/pr44-r{fast,dense}{42,43}/pilot-{seed}` establish order,
  donor checks, scene IDs and readout identity. The fit uses no donor labels.
- `personal/pr53-{score,probe}{42,43}/budget-{seed}` supplies the authentic
  batch-one controls and frozen decision panel. Reference components follow
  [the checked cache](../lookwhere/dense_credit_reference.py). Neither
  these evaluation labels nor the calibration masks supervise the fits.
- Follow `lookwhere.dense_physical_run.set_inputs` for the launcher’s data
  and checkpoint paths. Verify the original checksums before launching.
  The shared credential file, input views, model states, per-image arrays
  and Ray or W&B working directories stay off the figure branch.

Use only a fresh, empty output namespace. For a repeat series set
`prefix=pr54-replica` in a new checkout. The canonical audit below targets
the original `pr54` namespace and rejects accidental substitutions.

```bash
set -euo pipefail
umask 077
test "$(git rev-parse HEAD)" = 43f6baddc0320886433aa0f9ada10c8a696e19c3
uv sync --frozen --extra tpu
export SOFTWHERE_SCRATCH="$HOME/softwhere-stage54/scratch"
export WANDB_LOG_XPROF_ARTIFACT=true PYTHONPATH="$PWD"
prefix=pr54
launch_credit() {
    local seed=$1 arm=$2
    WANDB_GROUP="$prefix-$arm$seed" TARGETS="$prefix-targets$seed" \
        ./tpu/run_credit.sh "$seed" "$arm"
}
for arm in smoke targets; do
    for seed in 42 43; do launch_credit "$seed" "$arm"; done
done
for arm in control exchange replay exchange1 replay1; do launch_credit 42 "$arm"; done
for arm in replay1 exchange1 replay exchange control; do launch_credit 43 "$arm"; done
```

The two smoke jobs exercise ten target batches and ten training updates
each, including optimizer recovery. Their metrics stay separate. Each
target job computes 18,176 paired proposals, including exclusions. The
primary arms use only the 71 predeclared batches (2,272 attempts). Do not
pool them with their superset of 568 batches. In the group names
`replay142` means `replay1` at seed 42 and `replay42` means `replay` at
seed 42. The every-step sensitivity changes both frequency and cumulative
auxiliary weight. It cannot isolate dose from timing.

Check the exit status, clean process teardown, immutable completion receipt,
checkpoint cursor and all four ranks before accepting a cell. Preserve
interrupted attempts separately. A retry with a different group name
requires explicit reconciliation of the paths and command receipts.
The measured revision's automatic W&B command summary does not identify
the arm and target group. The configuration, launcher record and commands
above identify both. The reporting revision makes the arm explicit for
future calls and leaves all measured history intact.

## Audit the archived jobs

Use the **reporting revision** from the results comment with the original
private `personal/` inputs and confirmed groups. Release validation uses
the measured hashes, the actual ordered arguments from the launcher and
the reporting checkout's lock and registration. Use the locked TPU
environment with device discovery disabled for reading XProf files.
The reporting processes run on the same cloud host and need no TPU workers.

```bash
set -euo pipefail
umask 077
export SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD"
audit_root=$(mktemp -d "$PWD/personal/pr54-verify.XXXXXXXX")
uv run --no-sync python -m lookwhere.dense_credit_checks "$audit_root/checks"
uv run --no-sync python -m lookwhere.dense_credit_profiles_audit \
    "$audit_root/checks" "$audit_root/audited"
uv run --no-sync python -m lookwhere.dense_credit_report \
    "$audit_root/checks" "$audit_root/study.json"
uv run --no-sync python tools/credit_figures.py \
    "$audit_root/study.json" "$audit_root/figures"
```

If W&B indexing is incomplete, verify the group again with
`--tag <arm><seed>` after indexing. The readback command refuses to overwrite
successful receipts. Each W&B run must match every recorded metric, step
row, aggregate artifact file, dashboard, roofline plot and four XPlanes.
The separate audit reopens all 56 captures and independently hashes each
monitor file. These monitor hashes date to analysis. The measured W&B
artifacts do not authenticate the original host stream.

The scientific audit checks the 36,352 decision draws against the image
hashes and decision clock, rank-zero target counts, optimizer settings,
ordered inputs, per-update valid pixel counts, final weight identities,
legal K72 sets and exact paired evaluation population. Scene bootstraps
are conditional on these fitted heads. They do not estimate across-training
variance. No result licenses a full validation or external benchmark claim.

Read the public package without the private inputs by checking
`sha256sum -c SHA256SUMS` in the downloaded figure folder. The chart tool
also accepts its `study.json.gz` directly. This regenerates the tables
and report from aggregates. Recomputing scene draws and W&B evidence
requires the corresponding restricted receipts.

## Interpret wall time and profiling

- Wall training includes loading, logging, optimizer work, checkpoint
  verification and synchronization. It excludes preparation, evaluation,
  profiling and launcher startup. Ray wait is observed on rank zero.
  Warm throughput divides 17,920 images by summed step durations over
  updates 9–568. Inter-step gaps are reported separately.
- Host monitoring uses polls inside step intervals, first taking each
  slot's median and then their median. Samples can lag. Slot numbers
  have no authenticated mapping to ranks. The per-job PNGs also show
  startup, evaluation and shutdown. Omit smoke rates from comparisons.
- XProf starts on a disposable reset after measurement. Update index 0
  primes the path, 1–3 warm it, and 4–8 are active. This overrepresents
  auxiliary updates for the primary fits (one in five). The two original W&B
  figures in each group describe rank zero. Four-rank summaries distinguish
  allocator high-water marks, bandwidth and compute efficiency.
  Both labels were prepared together. Fit timing cannot tell us the
  independent cost of live replay or deployment latency.

See [the next test of decision freshness](replay-credit-next.md) for a
prospective design and explicit failure criteria.
