# TextAware training-source screen for issue 73

**The 256-photo primary panel cannot come from RefCOCO+ under the prior-exposure exclusions.** All 16,992 training image identities were assigned to a previous UNC partition or quarantined. This triggered the preregistered RefCLEF UNC inventory check before new model scoring.

[Protocol and dependencies](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8111330163) · [Aggregate output](sources-v2.json)

![Training inventory and geometry ceiling](inventory.png)

**Use version 2.** Decimal edge contact is treated as zero intersection. The superseded v1 binary addition changed the number of RefCOCO+ photographs with an eligible geometry before exclusions from 9,262 to 9,261. The extra photo is already excluded. The primary decision, stress-test counts and rendered figure agree across versions. All 15 synthetic tests pass, including a subpixel boundary regression.

## What to count

Use original training photo identity. Count a photograph only once even if several descriptions or pairs qualify. Treat every historical fitting, engineering and development assignment and the previous exact duplicate quarantine as unavailable. Never count a second expression or target as a fresh photograph. The 8,089 RefCOCOs photographs are an upper bound from geometry and text inequality. A human still needs to check unambiguous descriptions. Exclude protected partitions, prior exposure, pixel duplicates and near duplicates before selecting a panel. No predictions, official validation or test records are needed to reproduce this screen.

## Reproduction

Use the private historical UNC manifest directory attested by SHA-256 `363db62b2077d500db8fd3f08950192fd0b721093b03ddeff7c42e40fdd5b08d`. The CLI verifies that audit and only opens the three historical training partitions. From the [#72 code checkout](https://github.com/engichang1467/softwhere/tree/0f548072e393b5417979ef5f2ad3e2901ad4bf55), use the locked CPU and TextAware environment. Stage these training files on the cloud host as `plus.parquet` and `small.json` in a private directory. The CLI checks both file digests before parsing.

- [RefCOCO+ training Parquet](https://huggingface.co/datasets/jxu124/refcocoplus/blob/12e20b0b6039fbf656e89e2f26597e84c1037847/data/train-00000-of-00001-7294665695c630ee.parquet)
- [RefCOCOs training metadata](https://huggingface.co/lemonskyer/sovg/blob/32b738afc364f354c0f064d26af8a9585c835d69/data/train.json)

With `AUDIT` set to this report directory, `DATA` to the staged training sources and `UNC` to the private manifest directory, run

```bash
uv sync --frozen --extra cpu --extra textaware
PYTHONPATH="$AUDIT" uv run --no-sync python -m pytest -q "$AUDIT/tests/test_audit_textaware_sources.py"
uv run --no-sync python "$AUDIT/tools/audit_textaware_sources.py" \
  --unc "$UNC" --plus "$DATA/plus.parquet" --small "$DATA/small.json" \
  --output "$DATA/replication.json"
cmp "$DATA/replication.json" "$AUDIT/sources-v2.json"
```

The comparison uses raw XYWH boxes from the RefCOCO+ source, checks their top-level XYXY conversion and uses the published XYWH convention for RefCOCOs. Two distinct boxes must have zero intersection area, and at least two descriptions must differ after normalization. A shared edge is allowed. The area check uses 9,216 original square pixels. No semantic eligibility or reader performance follows from these counts. The geometry screen cannot release scoring or fitting.

## File checks

| File | SHA-256 |
| --- | --- |
| Aggregate JSON | `6804a4fc27cdf632f5a5f296b3abade4ad8b4e225e13acefa53e6c0cb4b23f8a` |
| Figure | `9946a502bbf75e15f14af3be54938f7b1cb27f608d34fb7b5e8ffce4e822e48e` |
| [Figure source](plot_inventory.py) | `3292d3b740389e25622d1327dc799a688bc67df30963ff0410c74a6e9fe23dea` |
| [Audit CLI](tools/audit_textaware_sources.py) | `f30374ce0ec5c9e48fbed5de347ef2edda7fa9500e5dd49c0d8116538b0ef3d3` |
| [Synthetic tests](tests/test_audit_textaware_sources.py) | `247cf762fb5129f1e53a7f1bf7f90367639bf398849d423629de093b04748cfa` |

The separate [RefCOCOs split disclosure](https://openaccess.thecvf.com/content/CVPR2026/papers/Jia_Small_Object_Great_Challenge_A_Benchmark_for_Small_Object_Visual_CVPR_2026_paper.pdf#page=5) explains why training membership alone cannot certify disjoint photos. The stress test cannot substitute for the human-annotated primary.

## RefCLEF fallback screen

[The u-LLaVA authors](https://github.com/OPPOMKLab/u-LLaVA/tree/986c4fab68f94f83564bb50de7f6469b461221b8#datasets) identify a [training-only JSON export](https://huggingface.co/datasets/jinxu95/ullava/blob/d0545ae0f6a92edeb4746047497888f50f22a497/refclef_train.json). The pinned artifact contains 17,978 photo IDs and 108,652 expression occurrences, matching [their paper, page 3](https://arxiv.org/pdf/2311.05348#page=3). It lacks per-record split tags. Those totals do not independently establish the [UNC split](https://github.com/lichengunc/refer) or held-out independence. Preserve a blocked state until a trusted training-only membership list and the other checks are available.

![RefCLEF source counts and annotation discrepancies](fallback.png)

A photo can have multiple pairs but contributes to each count at most once. The raw annotation and mask screens each yield 14,041 photos. Equal totals need not identify the same cases. Requiring disjoint source boxes with both boxes exactly matching their masks yields 14,019. Requiring a distinct normalized description for each target that occurs on no other target in its photo yields 14,009. These are specification checks, without any model predictions or manual ambiguity assessment. The count is not an approved panel size.

[Aggregate screen](clef-v1.json) · [Figure source](plot_fallback.py) · [Eight synthetic tests](tests/test_audit_refclef_training.py)

From the same pinned checkout, with a new output and only the training file staged, use

```bash
PYTHONPATH="$AUDIT" uv run --no-sync python -m pytest -q "$AUDIT/tests/test_audit_refclef_training.py"
uv run --no-project --isolated --python 3.12 --with pycocotools==2.0.10 --with numpy==2.5.5 \
  python "$AUDIT/tools/audit_refclef_training.py" --train-json "$DATA/refclef_train.json" \
  --output "$DATA/clef-replication.json"
cmp "$DATA/clef-replication.json" "$AUDIT/clef-v1.json"
```

| File | SHA-256 |
| --- | --- |
| Training source | `0e58b79cdc2a557b713e934fb8d16c9671774c55f56764ac229129ce23d73756` |
| RefCLEF aggregate JSON | `50c52ef27c3a1d5b1b760be4cad7b51dcde1e3a78d609c37349ca82e8330b9ff` |
| Figure | `68dcb952255cf7bd10b8ac4cb7634251d15946ad7ae3de19700f2c35a94ddcf5` |
| [Audit CLI](tools/audit_refclef_training.py) | `a27e89cbf9f04feccbd333158a5485cec60c0c950940eed6e2b6517bc7dd8d06` |
| Tests | `be55697fba5b1c804194142514d7059cacf30ac228f1b7738ac50abbb4de5812` |

## Independent training membership check

The [three candidate digests](refclef-identity.json) describe the pinned u-LLaVA training export only. They are not an independent attestation. No images, expressions, per-photo hashes or source records are published here.

A trusted custodian of **an existing training-only UNC projection** can compare its membership without sharing rows. Use decimal image ID matching the SAIAPR file stem. Preserve integer source boxes in zero-based XYWH form and retain repeated rows. Define these three lists before hashing.

1. Images. One single-element array per unique numeric photo ID.
2. Boxes. One array of image ID, x, y, width and height per target record. Retain repetitions.
3. Expressions. Append the normalized description to the five box fields for each occurrence. Apply NFC normalization, Unicode case folding and whitespace splitting followed by joining with a single space.

Sort tuples in ascending numerical and then string order. Serialize each as a compact UTF-8 JSON array with no added spaces, no ASCII escaping and a terminating line feed. Concatenate the lines and compute SHA-256 separately for each list. The [reference implementation](tools/commit_refclef_training.py) pins the candidate file before parsing. Six tests cover reordering, identity, repetition, changed descriptions, malformed rows and split labels.

```bash
PYTHONPATH="$AUDIT" uv run --no-sync python -m pytest -q "$AUDIT/tests/test_commit_refclef_training.py"
uv run --no-sync python "$AUDIT/tools/commit_refclef_training.py" \
  --training "$DATA/refclef_train.json" --compare "$INDEPENDENT_TRAIN_RECEIPT"
```

Use a trusted independent source for the comparison. Comparing against this folder's own JSON would only reproduce its checksum. On discrepancy, investigate annotation conversion or membership without looking at held-out predictions. On agreement, still require exposure checks, image-level duplicate exclusion, review of ambiguous cases, and protected reservations before scoring.
