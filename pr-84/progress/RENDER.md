# Reproduce the monitoring figure

The figure measures committed workload counts and host-observed hardware activity. See the [receipt and telemetry checks](README.md) for the source of each series. Readers do not need access to the images or any generated answers.

Use the two files from one snapshot directory. For snapshots made with the on-host renderer, run the following from that directory.

```bash
node ../../receipts.mjs checkpoint.json display.json > reproduced.svg
cmp progress.svg reproduced.svg
```

The renderer rejects mismatched timestamps, source commitments, counts or experimental state. For a live measurement, read the private frozen receipts with the pinned verifier, feed its output straight into the binning program, and pass those two outputs to this renderer. The published JSON and SVG files are checked against their original Git object IDs and against SHA-256 digests on anonymous download. No rows containing a description, a photograph, a donor identity, a label or a model output are used for plotting.

The first snapshot at 09:27 UTC on 27 December used the earlier rendering path. Subsequent snapshots use this direct rendering process. The updated chart does not imply a change in what counts as a complete receipt.
