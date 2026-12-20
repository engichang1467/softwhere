# Do disagreement-only preferences improve K72 replay?

[Results and discussion](https://github.com/engichang1467/softwhere/pull/56) · [Registered protocol](https://github.com/engichang1467/softwhere/blob/9712b2948645827f6688494cd4dac96ade2289b6/docs/credit-weight.md) · [Eight-page PDF](weight-study.pdf)

We changed how a fixed amount of supervision was allocated between patch choices. Restricting the loss to cases where exchange and replay disagreed failed the registered criterion. Direct exchange led replay on both dense mIoU and crowded recall in that setting. Keep the current defaults.

Both seeds use 18,176 ADE20K fit images and a reused panel of 2,019 development images from 2,010 scene groups. Official validation and COCO-Stuff stay sealed. These comparisons do not estimate generalization to new data. Reported uncertainty is conditional on the two fits and comes from 20,000 paired whole-scene resamples within each seed.

- Read the numbered figures or PDF first. The 72 job charts include four-chip activity and separate XProf captures, plus rank-zero dashboard and roofline charts. The interleaved workload, warm throughput and profile samples measure different intervals.
- The CSVs contain scores, all paired comparisons, per-update aggregates, data and checkpoint identities, profile summaries, decisions and the run and artifact links. study.json.gz is the aggregate machine-readable record. replication.json compares the shared treatments with previous runs. profile-audit.json covers all 18 accepted jobs and 72 independently replayed profiles.
- Measured code is `9712b2948645827f6688494cd4dac96ade2289b6`. Reporting code is `1bc5517be445de620b9f11af89a95b7a8a7ec268`. Use `sha256sum -c SHA256SUMS` from this directory. The manifest covers every other public file. Source images, per-image layouts, weights and private manifests are excluded.
