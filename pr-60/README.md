# TextAware offline replay

[Study and discussion](https://github.com/engichang1467/softwhere/pull/60) • [Registration](https://github.com/engichang1467/softwhere/blob/e94aecd265868fed8849693e4709bd8b73cb74d8/docs/textaware-offline.md) • [Six-page report](textaware-replay.pdf) • [Run, checkpoint and XProf index](links.csv)

The primary color test found no matched-layout benefit at K72 at either seed. The 64 paired development images and separate 16 relation pairs cannot establish equivalence or confirm a method. These models completed 128 of 2,000 alignment updates.

- [Conditions](conditions.csv) gives rates as fractions. The question-only condition has no spatial score. Each row describes repeated measurements on the same set of images.
- [Intervals](intervals.csv) gives differences in fractions. Multiply by 100 for percentage points. Only eight rows on color are primary. Whole images are resampled jointly with 20,000 draws at seed 42. Adjusted intervals use a two-sided family size of eight.
- Each arm folder contains three reviewed XProf charts. The profiles cover synchronized paired prefill. They exclude greedy token generation. Each model has one W&B run with four downloadable XPlanes. Access depends on project permissions.
- [Checksums](SHA256SUMS) cover the six aggregate plots, PDF and 24 profiler plots. No training or evaluation examples, raw profiles, run metadata dumps, private manifests or model weights are included.

## Rebuild the six report pages without training data

Run this in the [scoring project at 48104c3](https://github.com/engichang1467/softwhere/tree/48104c399bd9d00637fe07bc79ea05f780fd6cf1) with the locked environment. Set `TABLES` to a local copy of this directory's two public JSON tables. Use a fresh output folder.

```bash
uv run --no-sync python -m tools.plot_textaware_replay --stats "$TABLES" --output new-report
```

The figures use the aggregate numbers directly. Generating them does not require a TPU, W&B credentials, model access or per-example data.