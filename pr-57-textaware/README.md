# TextAware on four v6e chips

**Start at one example per chip with 64 accumulation steps.** That leaves 14.00 GiB free per chip in the most demanding observed window. One dedicated four-chip host looks sufficient to run the four initial alignment arms in sequence alongside vision work on another machine. The time estimate still needs a real-data check.

These are synthetic capacity checks. The [K72 training results for PR #57](https://github.com/engichang1467/softwhere/pull/57#issuecomment-7902079715) used separate jobs, data and acceptance tests.

[Three-page capacity report](capacity.pdf) · [W&B run](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/12312b445637) · [Diagnostic files](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/textaware-capacity/textaware57-textaware-capacity-12312b445637/v0) · [XProf windows](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/textaware57-xprof-profile-12312b445637/v0) · [Verified hashes](SHA256SUMS)

## What one host can run

| Shape on four chips | Effective examples | Peak observed GiB per chip | Remaining GiB | Compute for both seeds | With 20% allowance |
|---|---:|---:|---:|---:|---:|
| 1 per chip × 64 | 256 | 17.24 | 14.00 | 114.25 h | 137.10 h |
| 2 per chip × 32 | 256 | 28.45 | 2.79 | 80.45 h | 96.54 h |

* In the first configuration alignment took 25.31–26.10 s per synthetic update across the arms. The second shape was faster but all four first answer checks exceeded the 25 GiB planning threshold. Consider that shape only after measuring a sustained run including diagnostics and restart.
* Four ranks agreed on the initial and final trainable parameter hashes within each probe. AdamW moments were finite. The optimizer and untrained initialization were fresh for each probe. No weights were retained. A shared effective batch alone does not establish matched model trajectories.
* A and C use an MLP. B and D use gated cross-attention. A and B select from the image alone. C and D also receive the question. The common first stage S uses spatial KL. Use one shared S checkpoint per seed in a real run.
* All four arms passed the native [evaluation checks](evaluation-checks.csv) at K16, K72, K128 and K136. Each rank ran a different K on the same synthetic image and two prompts. The 80 calls include text-only controls. These checks cover exact site counts, unique valid IDs, swapped routing and finite reference log probabilities. They cannot measure useful grounding, VQA quality or service latency.

### How to interpret the estimate

We used the slowest rank on the second unprofiled update of each accumulated probe at seed 42. The [calculation](sizing.json) assumes two seeds with 600 KL updates each and 2,000 updates per alignment arm per seed. In seconds the estimate is `1200 × S + 4000 × (A + B + C + D)`. Adding 20% is a planning scenario. We have no confidence interval from a single timed update per shape. A [seven-day Flex-start allocation](https://docs.cloud.google.com/tpu/docs/create-flex-start-compute) provides at most 168 hours.

With S fixed at 1.115 seconds, a mean of **31.42 seconds per alignment update** is the ceiling for the one-example shape under that allowance. Recompute from sustained unprofiled timings and actual overhead before committing. Measure cold starts, data staging, decode and sharding, checkpoint writes and two recovery boundaries, validation, telemetry and serving. Do not run another training or inference process on the same four chips during measurements.

## Reproducing the probes

Use a clean four-chip TPU checkout of [53779111](https://github.com/engichang1467/softwhere/tree/53779111d91e8ede09e905dcb85121694557223f). The five Python files here match the recorded probe sources byte for byte. The private machine-specific launch wrappers have been replaced below with the repository study guard. Check the manifest by running `sha256sum --check SHA256SUMS` in this evidence folder.

We used Python 3.12.16, torch 2.15.0+cpu, torch-tpu 0.3.0, libtpu 0.0.54, transformers 5.27.1, Ray 2.61.0, W&B 0.31.3 and XProf 2.24.3. The [protocol](protocol.json) includes the lock hash, teacher hash, seed and tensor shapes. All measured programs use native TorchTPU. Ray streaming and the custom model in vLLM-TorchTPU still need parity tests.

1. Set `EVIDENCE` to the absolute path of this folder. In the fresh source checkout put the authorized LookWhere checkpoint at `../dense-assets/lookwhere_dinov2.pt`. The scripts expect a personal directory for caches. Use the same exclusive study lock as other experiments on this host.
2. The following setup downloads only the pinned public language model. No licensed images or private questions are needed. Run in a dedicated environment with the cloud VM's TPU runtime configured.

```bash
set -euo pipefail
umask 077
test "$(git rev-parse HEAD)" = 53779111d91e8ede09e905dcb85121694557223f
test -n "${EVIDENCE:?Set the evidence directory}"
mkdir -p personal
for file in sizes.py capacity_safe.py capacity_acc.py capacity_warm.py capacity_eval.py qwen_verified.json protocol.json
do
  test ! -e "personal/$file"
  cp "$EVIDENCE/$file" "personal/$file"
done
export UV_PROJECT_ENVIRONMENT="$PWD/personal/tpu-venv"
uv sync --frozen --python 3.12 --extra tpu --extra textaware --extra ray
export VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
export PATH="$VIRTUAL_ENV/bin:$PATH" PYTHONPATH="$PWD:$PWD/lookwhere"
export PY="$VIRTUAL_ENV/bin/python" TORCHRUN="$VIRTUAL_ENV/bin/torchrun"
export SOFTWHERE_AMP_DTYPE=bfloat16 WANDB_MODE=disabled
"$PY" - <<'PY'
from pathlib import Path
import hashlib, json
from huggingface_hub import snapshot_download
def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
p = json.loads(Path("personal/protocol.json").read_text())
assert sha("uv.lock") == p["lock"]
assert sha("../dense-assets/lookwhere_dinov2.pt") == p["teacher_sha256"]
q = json.loads(Path("personal/qwen_verified.json").read_text())
snapshot = Path(snapshot_download(q["repo"], revision=q["revision"],
    allow_patterns=list(q["files"]), cache_dir="personal/qwen-cache"))
for name, expected in q["files"].items():
    assert (snapshot / name).stat().st_size == expected["bytes"]
    assert sha(snapshot / name) == expected["sha256"]
PY
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$PY" personal/sizes.py
```

3. With all four chips idle, choose an empty scratch directory with more than 10 GiB free. Run **one** trial per fresh shell or subshell, changing the group for every attempt. The study guard rejects collisions and checks the four-rank exit status.

```bash
(
  export SOFTWHERE_SCRATCH="$PWD/personal/scratch"
  export WANDB_GROUP=capacity-repro-D-b1-s1
  source tpu/study.sh
  start_study
  trial capacity personal/capacity_safe.py --arm D --local 1 --text 2048 --accum 64
)
```

| Probe | Python file | Arm | Local | Accumulation | Scope |
|---|---|---|---:|---:|---|
| s1 | capacity_safe.py | S, A, C, B, D | 1 | 64 | First KL tail or answer check, second update timed separately |
| g1 or g2 | capacity_acc.py | S, A, C, B, D | 2 | 32 | Same windows at larger shape |
| w1 | capacity_warm.py | A, C, B, D | 1 or 2 | 1 | Narrow second update at fixed LR |
| e1 | capacity_eval.py | A, C, B, D | 1 | 1 | Native evaluation only |

4. Check `capacity.status`, `capacity/metrics.json` and each rank's trace. The aggregate [W&B receipt](wandb.json) reports post-run readback. Use [probes.csv](probes.csv) for trial-level data and [xprof-by-rank.csv](xprof-by-rank.csv) for gradients, HBM and trace hashes. The monitor can miss short peaks. The selected XProf windows do not bound every future allocation. The warm and accumulated probes use different accumulation and LR settings.

### Exceptions and controls

The broad D trace hit the event cap. All four of those files are marked excluded. The 72 remaining XPlanes are from narrow windows. Kineto warned about event attribution, so the profiles cannot establish an exhaustive operator breakdown. One D startup failed to bind gRPC before measurement. The replacement passed after an independent four-chip health check. See [exclusions.json](exclusions.json).

The initial gated answer gradient into the selector was around 10⁻⁹ at one example per chip. Check parameter movement and the answer-only path again after warmup. On the development data, coordinates alone located 9,994 of 9,994 targets. Treat those prompts as shortcut controls. The 63 paired scenes drafted for inspection are unreviewed and previously exposed. Require an independently reviewed, adequately powered confirmation set of at least 200 fresh images before a grounding claim. Keep official validation closed until the protocol is fixed.
