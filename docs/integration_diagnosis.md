# Integration diagnosis and likelihood profile

This audit leaves the trained models and production likelihood unchanged.
It separates integration failures from waveform representation errors.

## Physical model

The signal remains plus-only in the source frame: h_cross=0 and the catalogue
inclination is theta=pi/2. Unknown psi rotates that linear polarization relative
to each detector; it does not introduce an independent cross waveform or sample
inclination. This agrees with Sections II and IV.1 of
[Nunes et al.](https://arxiv.org/html/2403.04938v2): their time-series injections
also randomize the detector-projection polarization angle.

The VAE output is standardized and multiplied by a separate amplitude prior;
this is not a recovered physical prior over catalogue distance and inclination.

## What has been isolated

1. **A failure with no VAE and only one mode.** The current JAXNS difficult
   slice preset (250 live points, dlogZ=0.1) was tested on a 7-dimensional
   Gaussian in a uniform unit cube. For equal widths its two errors relative
   to the exact integral are +0.344 and -0.141 nat, with quoted errors about
   0.21. With five widths 0.08 and two widths 0.001 and 0.0001, the exact lnZ
   is -22.314169. JAXNS returns -24.022881 and -26.894997, with quoted errors
   about 0.33. Both claim dlogZ termination. Thus multimodality and a defective
   VAE are not necessary to reproduce serious errors. The tested random slice
   directions do not adapt to covariance; inadequate constrained-prior mixing
   on strongly unequal scales is a demonstrated vulnerability.
2. **Conditional waveform integrals work.** Hold an archived CCSN-decoder
   latent vector fixed while fitting the real blip. Independent adaptive psi
   quadrature and midpoint time refinement give lnZ=2583.005322 (4096 time
   nodes), 2583.008955 (8192), and 2583.008956 (16384). The largest final time
   refinement is 1.33e-6 nat; the reported relative angular quadrature error
   is below 5e-7. JAXNS gives 2583.056812 +/-0.282 and 2583.134259 +/-0.281.
   Dynesty gives 2583.100386 +/-0.236 and 2583.315665 +/-0.234. These agree
   with the reference at their quoted Monte Carlo precision. This is a
   fixed-shape conditional integral, not the full VAE evidence.
3. **Uniform psi grids can be misleading.** A 512-point uniform psi rule
   still missed about 0.31 nat in this conditional integral; coarser rules
   were much worse. The adaptive reference explicitly partitions around
   detector antenna zeros. A signal-shaped transient can suppress its
   response in the quiet detector at a very narrow range of psi.
4. **The checked arithmetic errors are small.** At 24 multistart-optimized
   full signal points, raising amplitude quadrature from 256 to 1024 total
   nodes changes log density by at most 1.28e-5 nat. Promoting decoder
   inference to float64, with identical weights, changes it by at most
   2.99e-4 nat. A finite-difference check in double precision approaches the
   automatic gradient to 1.2e-5 absolute error at the best tested point.
   These sampled checks are not global bounds or a complete NUTS validation.
5. **Free latents create difficult geometry.** Multistart optimization finds
   different local solutions, with several repeats of the best one. Peaks
   are not evidence estimates. Independent posterior samples exhibit a
   covariance condition number around 27000 in prior coordinates and
   correlations up to 0.81. Arrival-time standard deviation is about 5.6 us,
   while the psi standard deviation is about 0.0011 rad. These are geometry
   diagnostics from runs whose evidence has not yet passed repeatability.

A detector-local fixed-shape time-only control also agrees: quadrature gives
691.150152, versus JAXNS 691.274738 +/-0.188 and 691.156291 +/-0.190. Its archived
latent vector is not claimed to be the best fit of the current blip decoder.

The old NUTS+Morph result is not an independent check of this continuous-time,
unknown-psi model. It used the older timing treatment; the archived signal
chains also record nine divergences and maximum R-hat around 1.031. Local
posterior diagnostics cannot establish that all evidence-relevant regions
were explored. The new tests narrow the present NS problem; they do not prove
one exclusive cause for every historical Morph failure.

## Independent sampler screen

Dynesty uses the same compact likelihood, Gaussian latent priors, log-amplitude
integration, uniform time and psi priors, and noise-scale model. The adapter
subtracts the NumPyro prior density before handing the likelihood to Dynesty,
which applies the identical prior transform. The conditional integral above
checks that convention. Its remaining-evidence criterion is checked before
adding the final live points, and budget-limited runs are not accepted.

At 250 live points, multi-ellipsoid bounds and 10 random slice updates give
lnZ=2607.197234 +/-0.341 and 2602.565258 +/-0.367 in 36.1 and 43.4 seconds for
the signal term alone. These are substantially higher than the old JAXNS
estimates, but **the two Dynesty results also disagree**. This is a faster
candidate, not a validated replacement. Larger independent repeats are
recorded separately in `out_independent_ns_1000/results.json`.

Those larger runs completed at 1000 live points and 20 slice updates:
2603.965328 +/-0.181 and 2605.095769 +/-0.177, both reaching dlogZ=0.1.
Their difference is 1.130441 nat, above the existing three-combined-error
tolerance of approximately 0.759 nat. They took 323.9 and 325.0 seconds and
about 3.7 million calls each. The cheap conditional adapter controls pass,
but the full-model repeatability gate still fails. Neither the higher lnZ
nor a plausible-looking posterior certifies the correct full-model evidence.

## Consequence

There is direct evidence for a sampler vulnerability to anisotropy, and
evidence for difficult coupled latent/time/polarization geometry. This does
not establish a single exclusive cause for all observed failures. Changing
VAE weights or its training domain is not justified by these tests. The next
targeted method change should address the integration geometry, with the
original priors and their probability mass retained: covariance-aware
constrained sampling, or an integration/reparameterization of the strongly
constrained detector-response and timing variables. A change is acceptable
only after passing both the analytic controls and independent full-model
repeats. The current production campaign remains on hold.

## Final CPU profile

The accelerated path generates the 512-sample waveform core, applies cached
detector-data projections with continuous-time interpolation and the analytic
antenna rotation, computes the norm with a small circulant FFT, and integrates
amplitude. The direct path instead transforms the padded four-second waveform
and evaluates its frequency-domain detector responses on every call.

| Operation | Direct (us/call) | Compact (us/call) | Ratio |
|---|---:|---:|---:|
| H1L1 signal log density | 121.50 | 34.93 | 3.48 |
| H1L1 signal value + gradient | 210.03 | 85.78 | 2.45 |
| L1 glitch log density | 93.04 | 24.54 | 3.79 |
| L1 glitch value + gradient | 167.54 | 48.99 | 3.42 |

The decoder core alone takes 4.88 us (signal) and 4.74 us (glitch). Standalone
component timings are not additive because JAX fuses operations. These
measurements do not justify assigning an exclusive percentage of runtime to
each component or predicting an end-to-end speedup from their subtraction.

Method: CPU, compiled serial scans, five timed repeats after warmup, device
synchronization before reading each duration. All sampled coordinates vary,
including time and psi; 1024 evaluations per repeat for values and 256 for
value-plus-gradient. JIT compilation is recorded separately. The two final
profiles ran sequentially after the NS jobs completed. They measure local
steady-state likelihood cost, not acquisition, full NS compilation, plotting,
or production hardware throughput. See `out_profile_signal_final/results.json`
and `out_profile_glitch_final/results.json`. These supersede the preliminary
profile which varied only a latent coordinate.

The number of calls remains material: the previous difficult JAXNS signal
run on the blip required 8.8 million evaluations. A faster individual call
cannot repair biased or inefficient constrained-prior exploration.

On 16 weighted posterior points from each of the four independent full NS
runs, the compact/direct and amplitude-refinement checks remain small; exact
maxima are recorded in `out_independent_ns/posterior_numerics.json`. These are
checks of the numerical likelihood, not evidence-convergence certificates.

## Reproducible artifacts

- `studies/integration_diagnosis.py`: CPU profile and fixed-shape NS/grid checks.
- `studies/fixed_shape_reference.py`: independently adapted psi quadrature.
- `studies/latent_geometry_check.py`: optimization and numerical sensitivity.
- `studies/nested_anisotropy_check.py`: exact-integral Gaussian controls.
- `studies/independent_ns_check.py`: independent full and conditional NS.
- `studies/independent_ns_audit.py`: posterior-point direct likelihood checks.

Run with `uv run python studies/<script>.py` from this checkout. The main
profile script requires a fresh `--outdir` and `--profile` and/or `--fixed-shape`;
select `--component signal` or `--component glitch_l1`. Reference and geometry
scripts consume `out_integration_signal`; independent scripts use the output
directories named above. These are local diagnostic studies, not campaign
entry points. No production default, VAE weights, or cluster jobs were changed.
