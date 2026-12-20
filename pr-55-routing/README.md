# Can a whole-scene choice recover the K72 gap?

[Primary PR #55 results](https://github.com/engichang1467/softwhere/pull/55#issuecomment-7893323373) · [All training and XProf links](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/runs.csv)

An ideal chooser allowed to see the correct answers still cannot reach grid mIoU or stay within half a point of initial crowded recall by switching between the two live fits. Adding the three other trained fits changes the answer. Even with a common method name per scene across seeds, one assignment clears both grid scores while spending the entire recall allowance.

## Scope

This is a post hoc analysis of fixed predictions for 2,019 calibration images in 2,010 linked scenes, with 8,489 eligible components on 810 crowded images. Each unit takes one complete saved output for every pixel, class and component. With a shared choice, the name stays the same and the trained parameters follow the seed. The analysis used existing results with no model calls. Official ADE20K validation and COCO-Stuff remained sealed.

Every choice uses the true labels. A feasible solution proves existence on this panel. An upper bound can rule out restricted strategies on this panel. Neither answers whether a learned rule could predict a good choice, or how fast it would be. No confidence intervals, generalization estimates or replacement for the registered primary comparison follow from these calculations.

## Read in three steps

1. [Independent choices](routing_protocol.md) · [five figures](routing.pdf). For each seed, bound pooled mIoU across 150 classes and compute exact maximum crowded hits. The analysis compares the two live fits with the pool of all five trained fits. It also checks how each limit changes under coverage requirements. See [reference.csv](reference.csv), [bounds.csv](bounds.csv), [constraints.csv](constraints.csv) and [assignments.csv](assignments.csv).
2. [Shared choices](joint_protocol.md) · [two figures](joint.pdf). Maximize the smaller of the two surpluses above 5,094 and 5,081 hits. Separately, evaluate the mean of two dataset-level mIoUs with no recall constraint. [Coverage](shared_hits.csv) and [mean quality](shared_quality.csv) may come from different choices.
3. [Both goals at once](cap_protocol.md) · [one figure](cap.pdf) · [all 18 rows](simultaneous.csv). Apply both hit floors simultaneously and compare the smaller of the two gains over the corresponding grid scores. Evaluate nine integer weights for each grouping. A dynamic program minimizes each weighted penalty exactly. An independent solver checks the minimum. We score each actual assignment with pooled class counts. Bounds are rounded outwards and the optimum of the nonlinear score is generally unknown.

## Main values

| Quantity | Seed 42 | Seed 43 |
|---|---:|---:|
| Matched grid mIoU | 31.35403% | 31.72029% |
| Live pair mIoU upper bound without a recall floor | 30.99224787% | 31.01193961% |
| Live pair maximum crowded hits | 5,007 | 4,942 |
| Initial selector hits | 5,136 | 5,123 |
| Hits required to stay within 0.50 pp | 5,094 | 5,081 |
| Five-fit assignment with weight 3/8 for seed 42, mIoU | 31.67399% | 32.14137% |
| Same assignment, hits | 5,094 | 5,081 |

The shown assignment used 602 task-only, 329 frozen-pair exchange, 342 frozen-pair replay, 350 live exchange and 387 live replay choices. These are the five columns arm0 through arm4 in the final table. Grid, matched LookWhere and the untouched selector are references outside the pool. Even the separate five-fit maxima of 5,193 and 5,100 hits fall short of LookWhere D2 at 5,559.

The best possible smaller mIoU gain over grid at both floors lies in [+0.31996135, +0.49373462] pp with linked scenes. Allowing each image its own choice gives [+0.31990109, +0.50078074] pp. A looser restriction may yield a slightly worse constructed assignment even though its true optimum cannot decrease. A half-point gain over grid is distinct from the original trial's half-point target versus live exchange.

## Reproduction

The reporting tree is `1cab1f00cfb1ea75f88a5928be8f99aabc306014` and the measured tree is `c583ad3669ad604064f18c21d9131d4600e02cee`. Set `AUDIT` to this directory and work from that reporting checkout with its locked CPU environment. Public figure regeneration uses only this release.

```bash
(cd "$AUDIT" && sha256sum -c SHA256SUMS)
export SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled TORCH_DEVICE_BACKEND_AUTOLOAD=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg PYTHONPATH="$PWD:$AUDIT"
uv run --no-sync python -m pytest -p no:cacheprovider -q "$AUDIT"/test_*.py
uv run --no-sync python "$AUDIT"/cap_render.py "$AUDIT"/audit.json render
```

For a private independent reanalysis, mount the same authenticated PR44, PR50, PR53 and PR55 archives below `personal` as in the [run guide](https://github.com/engichang1467/softwhere/blob/1cab1f00cfb1ea75f88a5928be8f99aabc306014/docs/live-replay.md). Supply [the original study](https://raw.githubusercontent.com/engichang1467/softwhere/9fce1c5f4b08bfa44633807f27904667715a07b5/pr-55/study.json.gz) as `STUDY` and the fourteen job-specific W&B and XProf verification directories as `RECEIPTS`. Reanalysis requires private image-level records. Those data, raw model scores, identifiers and optimizer states are excluded from this release.

```bash
uv run --no-sync python "$AUDIT"/routing_analyze.py "$STUDY" "$RECEIPTS" individual.json
uv run --no-sync python "$AUDIT"/joint_analyze.py "$STUDY" "$RECEIPTS" individual.json shared.json
uv run --no-sync python "$AUDIT"/cap_analyze.py "$STUDY" "$RECEIPTS" shared.json reproduced.json
cmp "$AUDIT"/audit.json reproduced.json
```

Each of the three analyses ran twice with identical JSON. Every step checks its own protocol digest and the preceding data digest where applicable. The final file embeds the preceding records. Synthetic tests cover full enumeration on small fixtures, arithmetic, tie rules, malformed inputs, tampered results and rendering. Regeneration from the public aggregate checks all eight PNGs, three PDFs and seven CSVs. It does not require access to the private inputs.
