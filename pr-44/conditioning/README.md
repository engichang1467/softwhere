# How much does an image benefit from its own selection layout?

[Six-page report](layout-conditioning.pdf) · [Analysis plan](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7867130992) · [Protocol and command](https://github.com/engichang1467/softwhere/blob/5bbc547ddec951ce33043d6917492da9c0b3cf4f/docs/dense-conditioning.md) · [Earlier readout study](https://github.com/engichang1467/softwhere/pull/44#issuecomment-7866515759)

At 72 patches and minimum distance 2, **both selectors benefit from keeping their own layout**. In all four seed and readout comparisons, the nominal 95% interval for SoftWhere’s gain over the matched LookWhere gain includes zero. Four of eight required lower bounds pass. Keep the current defaults. This study does not demonstrate superiority or equivalence.

## Reading the evidence

Each recipient kept its own RGB, prefix and labels. Only the patch locations came from another scene. The archived probes were fitted using either sparse inputs or the entire token grid. Both were scored sparsely. The 2,019 images are part of ADE20K training. The original scores were public before the paired analysis. No official validation or independent test images were used.

Within each seed, the same 20,000 bootstrap draws resample 1,000 connected groups of scenes and donor cycles. Pixel mIoU is recomputed by pooling counts and dropping zero-union classes per draw. Each interval is conditional on the fitted models and one assignment per seed. The intervals are nominal. These four comparisons reuse the same underlying scenes.

| File | What it contains |
| --- | --- |
| [scores.csv](scores.csv) | 48 pixel mIoUs in percent. SoftWhere and matched NMS each have an original and reassigned layout. |
| [contrasts.csv](contrasts.csv) | 60 paired estimates in percentage points. The eight primary lower bounds are flagged in the gate column. |
| [overlap.csv](overlap.csv) | Number of selected sites in common between original and reassigned layouts. Quantiles describe variation across recipients. |
| [coverage.csv](coverage.csv) | Component hits and recall under native allocation. These descriptive measures depend on sites alone. |
| [sources.csv](sources.csv) | Four W&B source runs with XProf links and pinned input hashes. |
| [quality.json](quality.json) | The complete aggregate results, inference design, cluster sizes and run provenance. |
| [independent.json](independent.json) | Reproduction errors for 48 scores, 60 estimates and 120 endpoints. |
| [independent.py](independent.py) | Second implementation using a direct graph traversal and the four rank shards per run. Requires private source data. |
| [render.py](render.py) | Recreates six figures and the PDF using the public aggregate JSON alone. |

**Signs.** SoftWhere gain and matched gain are own minus borrowed layout. The interaction is SoftWhere gain minus matched gain. Each layout gap is SoftWhere minus matched LookWhere NMS. The interaction also equals the original-layout gap minus the borrowed-layout gap. Different amounts of spatial overlap make the severity of the two swaps unequal.

## Verification and reuse

The tested analysis commit is [`5bbc547dd`](https://github.com/engichang1467/softwhere/commit/5bbc547ddec951ce33043d6917492da9c0b3cf4f). Its [frozen inputs](https://github.com/engichang1467/softwhere/blob/b5f448fb23d6c79b355f97e13e86db9a9d810ece/pr-44/readout/quality.json) and [original TPU measurements](https://github.com/engichang1467/softwhere/blob/b5f448fb23d6c79b355f97e13e86db9a9d810ece/pr-44/readout/measurements.json) document the readouts. The [historical XProf archive](https://forge.coreweave.com/wandb/cataluna84/softwhere/artifacts/xprof-profile/pr44-k72-readout-xprof-profile/v0) contains 16 relevant rank traces and four engineering traces. Sparse runs profiled prediction, dense-trained runs profiled fitting. This follow-up used cached counts on the cloud host CPU and made no timing comparison.

Run `sha256sum --check SHA256SUMS` in the download directory. Rebuild the figures with `uv run --no-sync python render.py` in a copy with NumPy and Matplotlib installed. With authorized private archives and the repository's locked CPU environment, run the [analysis command](https://github.com/engichang1467/softwhere/blob/5bbc547ddec951ce33043d6917492da9c0b3cf4f/docs/dense-conditioning.md) from the repository root. Use `uv run --no-sync python PATH/independent.py PATH/quality.json AUDIT.json` with a fresh output path for the second check. No per-image IDs, labels, masks or ordered selections are distributed here.
