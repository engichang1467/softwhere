"""Allow only the aggregate CPU differential checks into the engineering artifact."""

import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    totals = []
    for name, expected in (
        ("schedule-test.xml", 54),
        ("additional-cases.xml", 14),
        ("toy-control-trial.xml", 2),
    ):
        cases = ET.parse(name).findall(".//testcase")
        assert len(cases) == expected and all(not list(case) for case in cases)
        totals.append(len(cases))
    d = json.loads(Path("batch-summary.json").read_bytes())
    assert not d["accelerator_measured"] and d["synthetic_only"] and not d["training"]
    assert (
        hashlib.sha256(Path("toy-batch-results.json").read_bytes()).hexdigest()
        == d["source_sha256"]
    )
    rows = d["toy_counts"]
    assert len(rows) == 8 and sum(r["cells"] for r in rows) == 832
    counts = d["analytical_design_counts"]
    assert [r["grouped_calls"] for r in counts] == [466640, 263664, 162176, 121632]
    assert all(
        sum(int(k) * v for k, v in r["blocks"].items()) == 466640 for r in counts
    )
    proof = dict(
        synthetic_tests=sum(totals),
        real_images=False,
        training=False,
        no_input_padding=True,
        independent_sham=True,
        text_kv_cache=False,
        evaluation_mode="synthetic_CPU_no_trained_boxes",
        selected_input_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(x)
                for x in (
                    "unpadded_batch.py",
                    "test_batch_schedule.py",
                    "test_double_replay.py",
                    "test_same_prompt.py",
                    "summarize_batches.py",
                    "test_deferred.py",
                )
            )
        },
    )
    dest = Path(sys.argv[1])
    dest.mkdir(mode=0o700, exist_ok=False)
    for name in ("batch-summary.json", "batch-summary.csv", "toy-batch-results.json"):
        (dest / name).write_bytes(Path(name).read_bytes())
    (dest / "test-summary.json").write_text(
        json.dumps(proof, sort_keys=True, indent=2) + "\n"
    )
    print(
        json.dumps(
            dict(
                tests=sum(totals),
                files={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in dest.iterdir()
                },
            )
        )
    )


if __name__ == "__main__":
    main()
