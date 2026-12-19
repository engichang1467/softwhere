# SoftWhere readout sensitivity at 72 patches

[PR 44, results and preregistration](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7866515759) · [Experiment protocol](https://github.com/engichang1467/softwhere/blob/33d0255f5377a884a47c713c6e5b9ea7fc7a8100/docs/dense-readout-sensitivity.md) · [Earlier five-budget calibration](https://github.com/engichang1467/softwhere/tree/501d2b84d8564651d671eab91f8de406e4de2999/pr-44/calibration)

Start with [the nine-page report](readout-sensitivity.pdf). Both readouts scored the same sparse feature locations for each policy. Dense fitting gives a frozen ViT-B/14 the complete raster grid. It changes the fit distribution, attention context and fit-time reconstruction together. The dense-trained minus shared-trained change in each policy gap is an interaction. It does not isolate the causal effect of policy assignment.

| File | Contents |
| --- | --- |
| `policies.csv` | 37 policies × 2 seeds. Each row has both readouts, the change in mIoU points, and common spatial coverage. |
| `contrasts.csv` | 48 estimates with nominal 95% bounds. Positive gaps favor the matched SoftWhere head. A positive interaction means the gap increased. |
| `quality.json` | Tested commits, hashes, four-arm contrasts, per-seed and combined decisions. |
| `source-check.json` | Source equality checks and reconstructed CPU initialization digests over FP32 weight then bias. Historical device tensors were not recorded at step zero. |
| `performance.csv` | Unprofiled timings and sampled device utilization by phase. The first batch is excluded only in the steady input-wait column. |
| `telemetry.json` | Timestamp-sorted samples within the common active interval of all ranks. Seconds are relative to each phase. |
| `measurements.json` | Aggregate configs, learning histories, W&B and XProf links and verification records. |
| `xprof.csv` | Profile summaries for all 20 rank traces. The two archived runs profiled sparse scoring. The new runs profiled full-grid fitting. |

`fast42` and `fast43` identify the two archived balanced sparse fits. `dense42` and `dense43` refer to full-grid fits. `dpre` is a 256/259-image engineering check excluded from the scientific comparisons. Do not compare the whole wall times of jobs that scored different numbers of budgets. XProf captures used three warmups and five active steps on separate copies after scoring. Raw XPlanes are in W&B.

Use `sha256sum --check SHA256SUMS` before regenerating figures with `python render.py` in a copy of this folder. The renderer reads the exported JSON with NumPy and Matplotlib. The original PNG dashboards and rooflines are verified W&B media. All training files, image IDs, masks, checkpoints and per-image predictions stay private.

The analysis reuses ADE20K training scenes. It supplies no independent validation, batch-one inference speed or COCO-Stuff result.
