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
