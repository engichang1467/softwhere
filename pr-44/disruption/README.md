# Spatial disruption and position correction at 72 patches

[12-page report](spatial-replay.pdf) · [All paired estimates and intervals](comparisons.csv) · [Registered design](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7867712181) · [Code](https://github.com/engichang1467/softwhere/tree/af127332a88a77dc707c2bc186b25fa7fb721c0b) · [Reproduction guide](https://github.com/engichang1467/softwhere/blob/af127332a88a77dc707c2bc186b25fa7fb721c0b/docs/dense-disruption.md)

## Decision

**Keep the native settings.** Neither experiment met the prespecified criterion on calibration. Both readouts, both seeds, all images and both spatial repetitions are included. The unit of inference is the underlying scene. These experiments do not establish a new best selector.

### A. Displacing sites helped pixel scores but reduced component recall

| Seed | Frozen readout | Native SoftWhere | Four-cell moves | Native matched LookWhere | Four-cell moves |
|---|---|---:|---:|---:|---:|
| 42 | Sparse | 30.018 | 30.937 | 29.993 | 30.859 |
| 42 | Dense | 27.518 | 28.646 | 27.385 | 28.414 |
| 43 | Sparse | 30.120 | 31.278 | 30.381 | 31.515 |
| 43 | Dense | 27.010 | 28.418 | 27.181 | 28.371 |

Values are pooled pixel mIoU in percent on held-out training scenes. The report plots moved minus native mIoU. The registered `*_loss` columns use native minus moved. Reverse signs and exchange interval endpoints to convert.

Only 1,997 and 1,991 of 2,019 images achieved 24 moves at radius four. Both miss the required 1,999. Keep the results diagnostic. The paired difference in loss between selectors includes zero in each of four intervals. The eight-move check is possible on every image. At radius four, SoftWhere's crowded any-hit recall fell by 4.535 and 4.135 percentage points. The matched LookWhere drops were 5.625 and 5.489 points. A gain on dense prediction can coincide with a loss on individual object hits.

### B. The fit-only position correction concentrated SoftWhere

The corrected layout retained a median one native site. Effective support fell from 268.3 to 207.3 cells and from 268.5 to 207.4. The shuffled penalty led the intended correction by 0.52–0.65 pixel mIoU points across four contrasts. The intended correction's own changes relative to native were uncertain. The positive interaction with LookWhere is driven largely by deterioration in corrected LookWhere. LookWhere's marginal distribution actually broadened, from 561.8 to 763.3 effective sites.

### Post hoc checks

A separate analysis of cached integer positions found that the four-cell intervention reduced SoftWhere's average nearest-site distance in every calibration image after pooling repeats. It also reduced mean fifth-neighbor distance. The correction instead put 66.83% and 67.64% of selections in cells with no native selections in the fit split, which receive a +3.43 standardized score bonus. These checks were chosen after observing outcomes and cannot establish causality. They motivate a test that bounds replacement count and protects component coverage.

## Evidence and runtime

| Run | W&B | Rank-zero XProf | Scoring span | Recipients/s |
|---|---|---|---:|---:|
| Preflight · 259 | [Run](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/2stu2odm) | [Profile](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-2stu2odm/v0) | 14.722 s | 17.593 |
| Seed 42 · 2,019 | [Run](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/rncpkbik) | [Profile](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-rncpkbik/v0) | 92.710 s | 21.778 |
| Seed 43 · 2,019 | [Run](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/cxol5af2) | [Profile](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/xprof-cxol5af2/v0) | 93.498 s | 21.594 |

Each full seed used 18,176 fit images, 2,019 calibration images, 2,010 calibration scenes and 488,668,796 valid pixels. Calibration comprises images held out of probe fitting within ADE20K training. Neither ADE validation nor COCO-Stuff was scored. One four-chip v6e host ran each job serially. The preflight used 256 fit images and did not enter the scientific contrasts.

* The scorer extracts 20 layouts and evaluates 40 readout combinations per recipient. Ray supplies batches of 32 across four ranks. Neither the replay nor the isolated corrected-policy XProf run measures request latency.
* XProf runs after scoring with three warmup and five active steps. All 12 XPlanes are identified by SHA-256 in [xprof.csv](xprof.csv). No truncation warning was detected. Absence of a warning does not guarantee complete event capture.
* W&B readback verified all 44 metrics per run in unsampled history and summaries. Six files per rank-zero profile matched the original bytes. Some first reads were missing summary fields. Fresh reads confirmed them without changing the runs.
* [Performance](performance.csv) reports throughput over the full phase span and [telemetry](telemetry.json) uses the common interval sampled across ranks. Wait measures loader time. The first batch includes setup and possible compilation. These timings cannot isolate compiler cost.
* [Measurements](measurements.json) contains run identities, hashes, per-rank summaries, and trace URLs. The [quality file](quality.json) includes original checkpoint digests, calibration protocol, site counts and results. [Geometry](geometry.csv) includes fallbacks and nearest distances in either direction. [Occupancy](occupancy.csv) summarizes marginal concentration and overlap. [Spatial diagnostics](spatial.json) report within-image Euclidean distances and tie-aware fit-frequency bins.

## Reproduction

The code revision is `af127332a88a77dc707c2bc186b25fa7fb721c0b`. The lock SHA-256 is `a4057452922caddb91577bad248a0a334e6cbc6ed9942005c1001df35498b7af`. The TPU environment contained `libtpu==0.0.54`, `numpy==2.5.5`, `pillow==13.0.0`, `protobuf==7.37.0`, `ray==2.61.0`, `scipy==1.18.1`, `tensorboard==2.22.0`, `timm==1.0.32`, `torch==2.15.0+cpu`, `torch-tpu==0.3.0`, `torchvision==0.29.2+cpu`, `wandb==0.31.3`, `xprof==2.24.3`. The CPU PyTorch wheel is used by the TorchTPU backend.

After reproducing the three runs from the guide, use its locked CPU environment on the same host. Set `D` to the absolute path of a local copy of this release and run from the repository root with the authorized inputs.

```bash
export SOFTWHERE_BACKEND=cpu UV_PROJECT_ENVIRONMENT="$PWD/personal/cpu"
export PYTHONPATH="$PWD:$PWD/lookwhere" TORCH_DEVICE_BACKEND_AUTOLOAD=0
uv run --no-sync python "$D/independent.py" "$D/quality.json" personal/disruption44/recomputed.json
uv run --no-sync python "$D/spatial.py" "$D/quality.json" personal/disruption44/geometry-review.json
```

A repeated primary analysis reproduced the [quality file](quality.json) byte for byte. [Independent results](independent.json) check all 456 point estimates and 912 endpoints using an alternative implementation, with maximum absolute discrepancy below 3×10⁻¹⁴ points. Each nominal interval uses 20,000 paired scene bootstrap draws at seed 42. Repetitions share each recipient's weight. The reference random D2 scores come from the frozen archive.

The aggregate report is reproducible without data access. Work in a copy of the release directory, verify `sha256sum -c SHA256SUMS`, then use `uv run --no-sync python render.py` in the locked CPU environment. Different font and plotting versions can affect rendered bytes. Files with `xprof_` in the name are the original W&B profile media and remain separate from the 12 report pages.
