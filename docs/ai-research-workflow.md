# SoftWhere research workflow

**Decision on 19 December 2026.** The [two-seed replay](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7864731494)
supports a faster way to fit the shared linear readout. Keep the selector
defaults unchanged. A method claim still needs higher dense pixel mIoU
and faster batch-one inference at the same operating point. Hold official
scoring and the larger training study until their separate checks pass.

## What the review changed

| Evidence | Interpretation | Required control |
|---|---|---|
| [CUDA pilot](https://github.com/engichang1467/softwhere/pull/33) | One seed and a small development sample can catch execution mistakes. | Restore identical initial state and sample order for both arms. Respect the scheduler's visible devices, verify unique physical GPU IDs and lock them before dispatch. Leave unrelated services running. |
| [ImageNet H5](https://github.com/engichang1467/softwhere/pull/42#issuecomment-7830454740) | The dense and native checkpoints reached 82.348% and 81.718% top-1 respectively. Native sparsity was 87.534%. Changing the checkpoint and allocation together confounds attribution. | Replay native and fixed budgets on identical weights. Match exposure across trained controls. Report selected K, padded width, tail latency and valid throughput by stage. |
| [W&B labels](https://github.com/engichang1467/softwhere/pull/43#pullrequestreview-6422493841) | A normalized command identifies an entry point. | Record the tested SHA, lockfile digest, data and split hashes, checkpoint SHA-256, seed, policy, actual settings and worker topology. Keep raw arguments, credentials and private data out of public logs. |
| [Dense calibration](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7864731494) | At K = 72, adding distance-two suppression to LookWhere reduced SoftWhere's +3.449 and +3.367 point advantages to +0.025 and −0.261. Grid led both seeds. | Keep grid, matched spacing, native LookThere and legal exchange. Score accuracy and latency at the same operating point. |

The calibration used 18,176 fit images and 2,019 other training images.
Resampling 2,010 calibration scenes gives nominal 95% intervals against matched
NMS of [−0.465, +0.523] and [−0.725, +0.251] mIoU points. These intervals leave
both signs plausible. Requiring two selected sites per crowded component
reversed the coverage gain over plain LookWhere. Include both hit counts
as mechanism diagnostics and reserve pixel mIoU for the accuracy decision.
Use the 1,000 linked groups only for the donor reassignment diagnostic.

## Before official scoring

1. On the approved cloud host, check quota, expiry, free space and the shared
   study lock. Keep tests, downloads, data work and reports on cloud hardware.
   Use SSH, SCP and cloud control from the workstation. Preserve separate
   frozen `uv` environments. Use the [historical H5 revisions](imagenet-h5.md#which-revision-to-use)
   for the original study.
2. Verify the stored hashes. Test a mid-run interruption and the next update
   on all ranks. A pointer records a commit. Only a checked restore verifies
   the model and optimizer. Account separately for untimed saves. Check the
   W&B identity and history before any writable resume.
3. The [two-seed engineering checks](dense-throughput.md) covered all five
   budgets. Use the depth-two Ray queue, cached index and retained pixel
   activations as an opt-in fit setting on this host. Verify parity again
   after a hardware, preprocessing or precision change. Keep one policy per
   extractor call and one image per loss chunk. More HBM use changed masks
   in a grouped-policy test. Time scoring separately from fitting.
4. Measure the trained candidate, LookWhere and D2 LookWhere at five
   budgets for both seeds, plus two native LookThere points. These **32
   measurements** lock one budget per method across seeds. Each LookWhere
   reference can use its own K. Preserve native LookThere masks and use
   the candidate K for both internal controls. Frozen heads cannot stand
   in for trained intervention arms.
5. Independently audit rights, byte and scene overlap, prior exposure, class
   support and joint power of at least 80%. Verify the actual private manifest
   against the published digest. [Match every scored ID and scene](dense-replay.md#verify-confirmation-before-reporting-a-result)
   to that manifest, including requests in timing order. Prefer unseen ADE150
   scenes. Use COCO-Stuff
   for transfer only if chosen before scoring. If neither qualifies, keep the
   claim open. Never swap confirmation sets after observing results.

## The decision sequence

- **Study A.** Refit the balanced common head on 20,195 eligible images.
  Evaluate the entire [registered matrix](dense-replay.md), including 37
  policies at 72 patches and 13 at each other budget. Report 2,000, 1,991
  and 1,985 validation sensitivities and check readout dependence.
- **Study B.** Price the six policies and two seeds at 54,000 updates per
  fit. Include preparation, compilation, validation, recovery, confirmation
  and publication. Reserve 20% of remaining time. Check the approved spend
  before scheduling. If exchange matches downstream replay, withdraw the
  explanation based on later choices.
- **Confirmation.** Use the prespecified family of 16 one-sided tests.
  Rebuild pooled counts in 20,000 paired draws. Each seed must exceed
  +0.50 points on the adjusted lower bound against each external reference
  and zero against both internal controls. If a lower bound is within
  0.05 points of its threshold, repeat with 100,000 paired draws and
  require both analyses to pass. Require faster median latency
  from decoded RGB to completed mask, adjusted upper ratio below 1 and at
  least 25 strict wins in 32 blocks per external comparison. Publish all
  matched budgets even when the locked candidate uses fewer patches.
- **Release.** Give implementation, accelerator ownership, inference and
  statistics, profiling, and independent verification separate owners.
  One job owns the TPU. Time the unprofiled path and capture XProf
  separately. The local `confirmed.sha256` records execution only.
  Read back W&B histories and artifact contents, link each run
  and profile, embed each final PNG and verify its anonymous checksum.
  Report failed attempts, uncertainty and limitations. Check the integrated
  diff and CI before merging by exact head SHA. Preserve historical revisions.
- **After the vision decision.** Keep Ray and TorchTPU for the validated
  workload. Evaluate vLLM-TorchTPU on an exported TextAware checkpoint
  before sharing a deployment claim. Introduce TorchTitan, TPU Sync and
  veRL only for demonstrated sharding, transfer or rollout needs.
