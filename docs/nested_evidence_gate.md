# Local evidence and speed gate

Follow-up: [integration diagnosis and final CPU profile](integration_diagnosis.md)
isolates a JAXNS anisotropy failure on an analytic Gaussian without a VAE.
The full-model production gate remains unresolved.

The paper needs reliable VAE evidence integrals and useful BCR rankings. A
posterior that looks plausible is not a substitute for an evidence check.

## Required stopping rule

`run_nested_sampling` requests `dlogZ=0.1` and no ESS stopping condition. The
constructor storage capacity and termination sample budget are identical.
Only a backend termination flag containing the remaining-evidence condition,
with finite ln Z and a finite nonnegative reported uncertainty, is accepted.
Other termination reasons raise `NestedConvergenceError`; the campaign failure
record includes its diagnostics. Reaching the resource cap is not convergence.

The dlogZ target bounds estimated remaining evidence, not total Monte Carlo
uncertainty, numerical quadrature error, or missed-mode error. These require
separate checks.

## Bounded local checks

1. Compare gradient-guided and ordinary slice NS on the same real-noise
   bundles, priors, timing windows, live-point count, and seed. Include the
   loud CCSN, loud real blip, and a noise control. Keep failed runs visible.
2. Check amplitude/time integration resolution at archived challenging
   posterior points. These points need not be valid posterior draws to test
   numerical integration. This check does not establish evidence agreement.
3. For any candidate speedup, repeat seeds and increase live points before
   choosing a production setting. Compare individual ln Z terms as well as
   ln BCR; a cancellation in the ratio is insufficient.
4. Check controlled SNR scaling and timing offsets with matched waveform,
   noise, PSD, and priors before population submission.

Initial screening tolerance for a sampler change: each evidence difference
should be below the larger of 0.5 nat or three combined reported standard
errors, with no changed ranking conclusion. Passing one pair is only a pilot;
repeated seeds are needed to assess whether reported errors describe scatter.
For likelihood quadrature, use deterministic refinement and seek <0.1 nat
changes at relevant points before trusting a 0.1-nat remaining-evidence target.
These are practical gates, not universal calibration guarantees.

## Reproduce

From the `starccato_lvk` checkout:

```sh
uv run python studies/nested_speed_check.py --outdir out_nested_speed_gate
uv run python studies/marginal_resolution_check.py
uv run pytest -q tests/test_nested_convergence.py tests/test_amplitude_quadrature.py tests/test_jim_likelihood.py
```

Use a new benchmark output directory after configuration or source changes.
No OzSTAR submission is part of these checks. Known sky, integrated
polarization, and the axisymmetric waveform family are the selected scope.

## Findings from the September 12 local audit

- The selected paper scope is known sky position with unknown polarization
  integrated over a normalized uniform prior on psi in [0, pi).
- The legacy native-sample time grid fails the deterministic resolution gate
  at archived loud-event waveform points. For three CCSN points, 16x time
  refinement changes the log likelihood marginal by approximately 32.5-35.4
  nats. Even 8x versus 16x is not stable there. This is not a measured ln Z
  shift, and the 16x grid is not certified converged. Amplitude refinement
  from 128+128 to 512+512 nodes has much smaller effects in this check.
- Therefore the old grid is retained as a diagnostic reference, not approved
  for the final loud-event analysis.
- An alternative uses continuous uniform arrival time in NS, alongside psi
  and the waveform latents. Amplitude remains numerically integrated. This
  removes time-discretization error and keeps a single coherent network time
  and independent detector-local glitch times. It is available through
  `time_marginal=True, time_method="sample", polarization_marginal=True`.
- The detector-local response now applies its requested time shift. This is
  needed for sampled time; it leaves the zero-time/grid coefficient behavior
  unchanged.
- The continuous-time amplitude likelihood now constructs exact inner-product
  coefficients from one unit waveform, avoiding repeated scaled waveform FFTs.

The fixed-polarization, old-grid CCSN comparison completed at 250 live points:

| NS proposal | Wall seconds | ln Z signal | ln BCR |
|---|---:|---:|---:|
| Gradient-guided | 672.49 | 1322.794 | 503.050 |
| Ordinary slice | 486.64 | 1323.084 | 503.403 |

All six evidence terms reached the dlogZ condition. This is a proposal
screen, not validation of the old time grid or of the expanded model. A short
resolution audit and focused tests overlapped part of the slice run, so these
are approximate desktop timings, not a precise hardware speed benchmark. The
remaining old-grid cases were stopped after the completed pair when the
resolution problem was identified.

Relevant output directories are `out_nested_speed_gate`,
`out_marginal_resolution_check`, and `out_nested_continuous_gate`. Each new
benchmark configuration must use a fresh output directory.

## Continuous model: numerical and SNR checks

The direct coefficient refactor reduced the loud CCSN's observed wall time
from 1138.3 to 373.7 seconds at 250 live points and the same seed, returning
the same ln Z signal (1375.668515) and ln BCR (547.832153) to the shown
precision. These are desktop measurements with other work overlapping, so
the approximately threefold reduction is not an isolated hardware benchmark.
The old 3.8-7.9 minute timings used a different, insufficiently checked model.

The additional compact continuous projection caches the data correlation,
uses 32x interpolation of its smooth coefficients, and evaluates the waveform
norm through an exact circulant embedding. Against direct Fourier evaluation,
the largest tested log-density errors were 5.63e-5 nat over 144 CCSN points
and 1.14e-5 nat over 48 real-blip points. Every accelerated evidence run also
checks 16 of its own posterior points and fails if the maximum error exceeds
0.01 nat. This sampled audit is not a uniform error bound over the prior.

`out_controlled_snr_gate/results.json` rescales one stored injection while
preserving the actual noise realization, PSD, epochs, sky, and priors:

| Network SNR | ln(Z signal / Z noise) | ln BCR |
|---:|---:|---:|
| 0.00 | -1.005 | -0.052 |
| 8.54 | 8.606 | 3.526 |
| 21.34 | 110.701 | 39.898 |
| 42.69 | 454.505 | 161.370 |
| 85.38 | 1375.669 | 547.832 |

The increasing trend is sensible for this controlled example. These are
noise-relative evidences, using per-detector noise-scale marginalization;
they need not follow the fixed-PSD maximum-likelihood SNR-squared relation.
This is one waveform/noise pair, not efficiency or false-alarm calibration.

## Repeatability remains a production gate

All four completed loud-CCSN runs below reached dlogZ=0.1, but their scatter
does not uniformly meet the predeclared evidence tolerance:

| Live points / proposal | Seed | ln Z signal | ln Z glitch H1 | ln Z glitch L1 | ln BCR | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 250 / ordinary slice, direct | 200000 | 1375.669 | 746.851 | 82.372 | 547.832 | 1138.3 |
| 500 / ordinary slice, direct | 200001 | 1375.219 | 744.974 | 81.951 | 549.681 | 813.2 |
| 500 / difficult slice, compact | 200003 | 1375.118 | 745.628 | 81.943 | 548.933 | 581.2 |
| 1000 / difficult slice, compact | 200002 | 1375.710 | 744.746 | 81.947 | 550.403 | 1065.6 |

For the last pair, the H1 discrepancy is 0.882 nat versus a tolerance of
0.860 nat (three combined reported errors). The earlier ordinary-slice pair
differs by 1.877 nat for H1. A very strong positive CCSN ranking survives,
but that does not make the individual evidence estimates certified accurate.
Do not promote a production profile by loosening this gate after seeing it.

The completed 500-point difficult-slice blip run exposes a larger failure:
ln Z signal = 2592.104 +/- 0.299 versus 2581.617 +/- 0.286 in the ordinary
500-point direct run. Its ln BCR changes from -13.633 to -4.308. The largest
fast-versus-direct error among its checked posterior points is 0.000169 nat.
This strongly points to inadequate mode exploration in at least one sampler
configuration, rather than the measured interpolation error. It is not proof
that the higher evidence estimate is itself fully converged. The completed
difficult-slice 500-point wall times are 581.2 s for CCSN, 620.1 s for the
blip, and 78.4 s for noise. **The production evidence gate has not passed.**

The 1000-point difficult-slice blip repeat returns ln Z signal = 2587.586 +/-
0.191, ln Z glitch L1 = 2596.208 +/- 0.172, and ln BCR = -7.479, in 989.1 s.
Against the 500-point difficult-slice run, the signal difference is 4.519 nat
(tolerance 1.064), and the L1 glitch difference is 1.335 nat (tolerance 0.876).
Both fail. The largest checked interpolation error is 0.000167 nat. Thus
simply selecting the more conservative preset has not solved repeatability.

Both three-case conservative benchmarks completed. The noise control agrees
in all three evidence terms; its ln BCR is -0.079 at 500 points and -0.094
at 1000 points (78.4 and 117.0 seconds). Across CCSN, blip, and noise, six
of nine term-by-term comparisons pass and three fail. All 18 constituent
integrations reached dlogZ and passed their projection spot checks. The
machine-readable comparison is in `out_nested_fast_1000/repeatability.json`.

The next bounded numerical investigation should use independent seeds and
inspect competing time/polarization modes, preferably with an independent
integration reference. Longer constrained-prior chains or an explicitly
prior-weighted partition of the time/polarization domain are candidates to
test; maximizing over those modes or discarding their prior mass is not an
evidence-preserving shortcut. Do not launch a population campaign simply
because every backend reports the dlogZ termination bit.

## Scope and next campaign

- Known sky, a shared geocentric time, and uniform unknown polarization are
  the coherent signal model. The decoder is axisymmetric and plus-only in
  its source frame. Integrating psi does not turn this into a general
  two-polarization CCSN model.
- The tested glitch model is the five-latent VAE `blip_o3_pca8`, trained on
  PCA8-denoised O3 blip targets; it is not a PCA-only evidence model or a
  model for every LVK glitch family. See `nested_model_provenance.json` for
  actual weight hashes and the editable-environment caveat.
- Amplitude and noise-scale integration are valid operations under their
  stated priors. Those priors, the 300-800 Hz band, the 4-second data window,
  and the +/-10 ms timing prior remain model choices requiring sensitivity
  checks. Do not use a shorter crop or narrower prior just for speed without
  rechecking evidence and timing coverage.
- Unknown polarization can suppress response in the quiet detector, so
  the old fixed-polarization blip rejection is not a result for this model.
- A loud transient itself raises raw whitened power. Its warning is not by
  itself proof of a bad PSD; use the matched noise control and residuals to
  distinguish transient power from background mismatch.

Once the repeatability gate passes, use H1, L1, and H1L1 cohorts with noise,
real incoherent blips, and coherent held-out CCSN injections. Network blips
should include both H1-hosted and L1-hosted events; simultaneous independent
blips are a useful additional stress test. Preserve paired sources/noise and
report achieved single-detector and network SNRs. A single detector tests
morphology discrimination; inter-detector coherence is tested by H1L1.
Choose BCR thresholds from held-out background, then report injection
efficiency and total wall time at those thresholds. OzSTAR is useful for
that population workload, not required for the present local sanity checks.
The paper's speed claim additionally needs a matched reference method at
comparable numerical accuracy and ranking performance. The local coefficient
refactor demonstrates a speedup within the VAE pipeline, not a measured
VAE-versus-reference end-to-end speed advantage.
This network-coherence use follows the motivation of
[Isi et al. (2018)](https://arxiv.org/abs/1803.09783); the VAE waveform priors
and CCSN/blip discrimination here still need their own empirical validation.

The runner and SLURM wrappers now expose the new controls, without changing
their historical model defaults. A **candidate only**, not an approved
submission profile, uses `SIGNAL_MODEL=ccsne`, `GLITCH_MODEL=blip_o3_pca8`,
`ANALYSIS_DURATION=4`, `TIME_MARGINAL=1`, `TIME_METHOD=sample`,
`TC_HALF_WIDTH=0.01`, `POLARIZATION_MARGINAL=1`, `CONTINUOUS_OVERSAMPLE=32`,
`NESTED_DLOGZ=0.1`, `NESTED_MAX_SAMPLES=50000`, `NESTED_PROPOSAL=slice`, and
`NESTED_DIFFICULT_MODEL=1`. Live-point count remains undecided. Freeze the
tested source, dependencies, model hashes, and priors before submission.

Validation: 88 focused tests passed, campaign CLI help loaded, and both
modified shell scripts passed `bash -n`. This is not a full-suite or cluster
validation. No campaign was submitted, and nothing was committed or pushed.
