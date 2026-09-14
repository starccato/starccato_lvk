# Detector pairing for the controlled model experiment

Coincident H1/L1 duty time is not required. The study evaluates synthetic
network examples rather than performing a real coincident search.

New cohorts from `studies/prepare_frozen_coherence.py` retain the host blip at
its catalogue GPS time. Other-detector and off-trigger background windows
use the requested time when available, otherwise the nearest available
interval in the saved GWOSC availability segments. Selection uses no evidence
or fitting score. Each donor covers both analysis strain and its off-source
PSD interval. The same event's two donor analysis windows cannot overlap.

Original donor bundles are saved unchanged. Analysis copies translate time
coordinates to a common synthetic epoch, preserving strain samples, sampling
intervals and PSD values exactly. Both the manifest and bundle attributes
record the original GPS, analysis GPS, shift, and source provenance/hash.
Coherent injections are added after this translation: injection and recovery
use the common analysis epoch for GMST, antenna responses and propagation
delays, the fixed sky, and the source's plus-only polarization convention.
Recovery still integrates the unknown polarization angle. Independent donor
noise does not prevent constructing a coherent injected signal.

Existing frozen cohorts retain their original policy and results. The new
`out_frozen_shifted_coherence/cohort.json` records a donor plan for the original
six catalogue draws; it is a plan, not a completed acquisition or inference
result. A missing host blip itself is still a missing real example and cannot
be repaired by substituting arbitrary noise. Detector availability flags also
cannot guarantee finite samples or successful downloads; those failures remain
visible during preparation.

```sh
uv run --no-sync python studies/prepare_frozen_coherence.py \
  --freeze-only --outdir out_frozen_shifted_coherence
```

Omit `--freeze-only` to acquire the planned sources and build injections.
`--require-coincident` opts out for a new cohort; `--known-paired` retains the
older availability-conditioned selection. Neither is necessary for the
controlled experiment. The taper issue is separate from detector pairing and
still applies to whatever strain segments are chosen.
