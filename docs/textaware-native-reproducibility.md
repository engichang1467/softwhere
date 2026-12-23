# Native first-update reproducibility

This diagnostic follows a failed cross-start comparison in seed 42. See the [timestamped amendment](https://github.com/engichang1467/softwhere/pull/62#issuecomment-7932524587) to the [original design](textaware-steps.md). The initial smoke, restart, component, B1 screen and native profiler jobs use [the original benchmark](https://github.com/engichang1467/softwhere/tree/ea34af73216f05be1d33a2bc11daafb101f1e18c). All original measurements remain intact.

## What we can test

A first native update in a new process and the first untimed update in an independent screening process produced identical combined state digests in seed 42. The following native update and the closing repeat produced a second, different digest. Each starts with the original optimizer state and the same ordered examples. Rounding of distributed reductions is one possible explanation. Equal reported loss cannot locate a cause.

Keep the original report strict. A manifest with a `bridge` entry for **both** seeds produces an additional diagnostic report. It always returns `passed=false`. Include the two original unmodified native screens even if an intervention appears faster. We report whether the ordinary smoke and warmed controls reproduced exactly for each seed. Do not promote any path from this analysis.

1. Launch one fresh process group per seed. Restore the same C checkpoint and data window three times. Compare cold to itself, warm to cold and a warmed repeat to warm. Measure gradients after clipping, parameter displacement, AdamW moments, training sites, prediction sites, teacher-forced argmax and reference scores. These are audits. Exclude their timers from speed measurement.
2. Require the first endpoint to reproduce the smoke and the original first untimed native result. Both later endpoints must reproduce the measured native result and its closing repeat. Reject unstable warm repeats, different shards, timing overlaps and changes to starting state. Enforce the same separation for the initial native warmup and measured control in each width screen.
3. If these checks pass, retain the original ordering, conservative memory bounds, width ladder, candidate selection rule and paired comparisons for **diagnostic** estimates. Independent fresh process groups provide a check on start order. The procedure does not establish continuous training parity or quality.

Use the same locked environment and exclusive study lock as the original experiments.

```bash
bash tpu/run_textaware_steps.sh 42 bridge Bridge42
bash tpu/run_textaware_steps.sh 43 bridge Bridge43
```

Supply the two attempt names under `bridge` in their respective seed blocks of the original manifest. Keep candidate configuration absent for these native jobs. The rest of the reporting interface is unchanged.
