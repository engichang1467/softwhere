# K72 live replay at training time

[Study and results](https://github.com/engichang1467/softwhere/pull/55) · [Protocol](https://github.com/engichang1467/softwhere/blob/c583ad3669ad604064f18c21d9131d4600e02cee/docs/live-replay.md) · [18-page report](live-replay.pdf)

We tested whether refreshing the layout and comparison on the current selector makes replaying suppression more useful than direct exchange. Each of two seeds has five fresh fits on 18,176 ADE20K training images. Quality is measured on 2,019 reused calibration images grouped into 2,010 scenes. The registered decision requires a live replay advantage of at least half a dense mIoU point and positive adjusted bounds for both the live comparison and the interaction in both seeds. Neither seed reached half a point. Preserve the starting defaults. Official validation and COCO-Stuff remain sealed.

## Reading the release

- Start with 01-decision, 03-interaction and 18-frontier. The PDF and the 18 numbered PNGs use the same measurements. The CSVs include paired contrasts, histories, timing, profiles, decision criteria and direct W&B links.
- study.json.gz contains the complete public aggregate record with input, training, checkpoint and evidence digests. replication.json compares shared cells to PR #54. The checksums in startup.json compare the first eight matched updates on frozen and live trajectories. They hash compact JSON lists of rows in the indicated field order. The training code is pinned to `c583ad3669ad604064f18c21d9131d4600e02cee`. The audit and rendering code is `1cab1f00cfb1ea75f88a5928be8f99aabc306014`.
- profile-audit.json covers the 14 accepted jobs and 56 rank profiles. Each job has a four-rank summary, monitor timeline and the original W&B dashboard and roofline from rank zero. On page 17, Step ms denotes the median across ranks of each profiled host-step median. The short separate profiles are for attribution. Use the unprofiled timing columns for performance.
- The three pre- groups are from a superseded revision. Their figures document attempts excluded from inference. The additional failed smoke without a completed profile is described in the PR. All retained scientific results use the same measured commit.
- SHA256SUMS covers every other file. Run `sha256sum -c SHA256SUMS` from this directory. Source images, individual layouts, training weights and private input manifests remain outside the public bundle.
