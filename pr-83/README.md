# K72 shared-layout check

Use the [tested PR #83 revision](https://github.com/engichang1467/softwhere/tree/d8c8115c367b97a0549062e2a4bf72fb70a3fec5) and its frozen CPU environment. The [check](count_oracles.py) constructs every possible binary success pattern for two requests and four layouts. Each request can have any of 16 sets of winning layouts. It compares direct enumeration against the evaluator for all 256 combinations. No photographs enter this check.

| Condition | Possible pairs of success sets | Benefit from choosing independently |
| --- | ---: | ---: |
| Both have winners, with none shared | 50 | One additional correct request |
| At least one shared winner | 175 | None |
| Only one request has a winner | 30 | None |
| Neither request has a winner | 1 | None |

For example, if layouts A and B work for the first request and C and D work for the second, each request can succeed independently. A single layout solves only one of them. With a shared winner both can succeed using one layout.

The direct maximum and implemented count agreed in all cases. These are logical cases, without a sampling distribution. The table provides no estimate of how often question conditioning will help on actual images.

## Reproduce

From the code checkout root with `AUDIT` set to the directory containing this file, run

```bash
uv sync --frozen --extra cpu --extra textaware
export PYTHONPATH="$PWD:$PWD/lookwhere" SOFTWHERE_BACKEND=cpu
uv run --no-sync python "$AUDIT/count_oracles.py" > oracle.json
sha256sum oracle.json
```

Expected output SHA-256 is `1ce6d794dbde00a66df9e5da625ed3a287cbba89fd2b7e9bfad9c274d3dfb3ae`. The script SHA-256 is `b3cd02bceea181cfc24c2a872abcdfd82153400863c03b2a7938dd7fa5ba26e0`.
