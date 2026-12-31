# Issue #80 | Physical patch and prefix provenance

This is a frozen extractor diagnostic with deterministic generated patterns. It has no data reader, language model, localization score or release mechanism. No weights are optimized.

Use the pinned LookWhere teacher in the locked CPU environment. The first character in each cell selects the patch source, the second the prefix. R means recipient and D means reciprocal donor. Use RR, DR, RD and DD at one ordered recipient K72 layout. Reuse the same recipient layout in both directions of the intervention, then reverse the photograph roles and construct a new recipient layout.

Validate the actual 77-token input to the first transformer block against a reference dense patch embedding plus positional encoding. Five prefix tokens must track their own source. The other 72 must track the chosen source at the recipient sites. Check this before self-attention. Final media can mix both. The primary scientific contrast would be RR minus DR, computed over reciprocal donor blocks. The additions contrast would compare targeted with seeded random additions to the same core of 68 locations.

```bash
export PYTHONPATH="$PWD:$PWD/lookwhere" SOFTWHERE_BACKEND=cpu
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python -m tools.probe_reader_factorial --synthetic --teacher "$TEACHER"
python -m pytest -q tests/test_reader_factorial.py tests/test_variance_pilot.py
```

The probe uses three aspect ratios and both donor directions. Retain both original 19-pixel corner targets even if padding or existing coverage leaves no positive gain. Report positive overlap, shortage and saturation separately. A second, explicitly constructed control puts tiny boxes at two unused sites. It was added after observing coinciding corner layouts. Its role is to catch a broken selection path, never to replace a failure.

A real experiment still requires two qualified 4B readers, a released panel, recipient text and marker isolation, repeated scalar generation, a preregistered analysis and four passing lower bounds. A different feature tensor alone cannot prove visual dependence.
