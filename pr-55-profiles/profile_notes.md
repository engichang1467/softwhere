# Interpretation of zero-duration events and host aliases

Dec 20, 2026. This clarification accompanies the original
[trace protocol](profile_protocol.md). The first receipt check on the
archived seed 42 live replay rank 0 capture failed on duplicate process
and thread labels. The duplicates involved host-only names. No device
had a conflicting process or thread label. Host-only renaming cannot
change which TPU lanes are measured. The reader permits it and still
fails closed on ambiguous device identity, device lanes and step markers.

The same archived example had 341 TensorCore XLA Ops entries of explicit
zero duration. All 341 also had a recorded device duration of zero
picoseconds. The shortest positive XLA Ops span in that example was one
nanosecond. The original PR55 activity extractor excludes zero durations.
We retain the raw event count and report these entries separately,
outside the set of positive spans. Zero contributes zero time in a
half-open union. There is no positive-duration cutoff. Invalid durations
and empty or malformed measurement windows are rejected. This clarification
does not alter any registered PR55 result or original profile.

The next binding check found four explicit empty thread names on the
host in the same example. Counts of these metadata entries are reported.
Only explicitly empty host thread strings are accepted. A missing name,
blank device name or ambiguous device binding remains an error. No
decision depends on a host thread name. Markers require their exact
name, sequence, duration and position outside the device processes.
