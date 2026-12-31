# Issue #77 | Replay-aware selector on artificial inputs

[Issue #77](https://github.com/engichang1467/softwhere/issues/77) · [D3 and D4 decisions](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8258777776)

## Scope

The fixture uses 18 invented geometry and outcome records from Issue #75. They are indices 0, 17, …, 255 plus 18 and 237. The two additional records test disjoint success sets in opposite reader orders. B42 and B43 are two artificial success tables. No reader weights, pictures, annotations or API judgments enter this command. The prospective readers are two independent Qwen3-4B-Instruct-2507 gated B fits. Neither is available here.

Each row sees 11 × 11 preview features, a single expression embedding and 16 candidate sites. The scorer upsamples the features to 37 × 37 and applies a shared MLP at each site. The score of an option is the mean of four site scores. The frozen core of 68 sites is common. A tied maximum selects the first option in the registered order. The image-only control zeros the projected query. No teacher information or companion answer enters this computation.

## Checks

In the locked CPU environment, run the following commands from the repository root.

```bash
python -m pytest -q tests/test_menu_objectives.py tests/test_synthetic_menu.py
python -m tools.synthetic_selector --synthetic --seeds 42 43
```

The command saves and restores the initialized FP32 state in memory and checks exact score equality. It measures objective values and score derivatives at the same initial predictions. No optimizer or resumable training state is created. A tied reward is counted only when all four rewards agree. The Huber diagnostic averages the base and auxiliary fractions of absolute residuals above one nat. Report gradient clipping separately in a future pilot.

For each of six unordered option pairs, compare the two single-request differences to frozen reference-minus-foil margins H. The paired auxiliary compares their half-difference to the H half-difference minus the enlarged-preview R half-difference. Base and auxiliary have equal weight. Also run ordinary H, direct H − 0.5 R, paired H only, unpaired detail, fixed random sign per synthetic pair and seed, expected negative reference log likelihood and negative expected decoded success. Both expectations use a unit-temperature softmax on original options. R4 changes only four additions and remains evaluation-only.

The regression fixture gives paired and half-replay optima identical between-request contrasts but different shared means. Adding one quarter of the sum of the two R margins to the direct optimum changes both selected groups from index 1 to index 0. This construct shows why a matched decision comparison is necessary. It says nothing about measured accuracy.

## Stop

Keep fitting paused. Require both qualified 4B readers to pass Issues #80 and #76, including shared-layout headroom, on eligible disjoint data, followed by a separate decision. Future work would additionally need split-specific caches bound to provenance, true one-extraction inference, fit and restore tests, measured gradient clipping and absolute matched gains, repairs and harms. Compare the fixed and learned image-only policies and the existing 4 × 18 policy separately because the latter has a different action space. The short pilot is limited to 128 updates per cleared cell. This command cannot start it.
