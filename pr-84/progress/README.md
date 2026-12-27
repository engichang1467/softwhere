# Monitoring the full frozen replay

[Scientific registration](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8116158879) · [Profile results and scorer](../full/README.md) · [W&B operational metrics](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/sw74livea36abf4e)

**Progress evidence only.** The denominator is 5,072 rank receipts across 4 checkpoints. A receipt contains up to 4 expression pairs, with 2 directions and 13 conditions per pair. The last receipt on three ranks is shorter. Consequently completion as a fraction of receipts is not exactly the fraction of conditions or elapsed time. B42, D42, D43 and B43 also have different generation reuse costs. Do not extrapolate by simply dividing elapsed time by the progress bar.

Every snapshot fixes the time boundary before loading inputs. The checker validates the registered input tree and code fingerprint, pins the original smoke, rejects missing or discontinuous receipts and checks the committed batches using the original independent verifier. It verifies the own/paired identity sham, retained historical D anchors, category support and exact first-batch overlap. The snapshot exposes counts and performance only. It never averages model outcomes. Final accuracy and intervals require a successful distributed exit, 5,072 receipts, an intact completion seal and a fresh CPU report.

**Hardware display.** The progress trace comes from the running four-chip `tpu-top` display sampled approximately every five seconds. Each bin summarizes the available percentages across ranks and times. Bounds are the lowest and highest rank-median duty cycles in that bin. The last bin can be shorter. Gaps remain missing. HBM values are sampled occupancy, not bandwidth, headroom guarantees or allocator peaks. Displayed MXU and duty cycle measure different activity. XProf captures the individual decoder in separate, serialized windows, so neither measurement can be substituted for the other.

## Reproduce a snapshot

Use the private CPU workspace with the original `SOURCE` arguments in the [runbook](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/docs/textaware-74-frozen-donor-sites.md). Set `TOOLS` to this monitoring directory, `FULL_TOOLS` to the adjacent full folder and `WORK` to the private launch directory. The required numeric hardware log is written by the separate live metrics collector. Copy the source at the exact tested revision and use the locked CPU environment. Only the filenames and aggregate timestamps are exposed to the plotting process.

```bash
set -eu
umask 077
export SOFTWHERE_BACKEND=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$TOOLS:$FULL_TOOLS:$PWD:$PWD/lookwhere"
uv run --offline --no-sync python -m pytest --rootdir="$TOOLS" --confcutdir="$TOOLS" \
  -o pythonpath= -p no:cacheprovider -q "$TOOLS/test_display74.py"
uv run --offline --no-sync python "$TOOLS/verify_prefix.py" "${SOURCE[@]}" \
  --root "$WORK/frozen" > "$WORK/verified-prefix.json"
uv run --offline --no-sync python "$TOOLS/display74.py" \
  --snapshot "$WORK/verified-prefix.json" --work "$WORK" > "$WORK/display-bins.json"
```

The new snapshot will be later than the one in the report if the study has continued. Preserve one signed-off version of every published snapshot. The presence of an intermediate receipt never grants eligibility for a different experiment.
