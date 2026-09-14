# Reference NS, importance sampling, and linear surrogate comparison

## Completed comparison: September 13 local time

The linear Gaussian surrogate is the strongest fast candidate in this pilot.
The short-pilot VAE importance estimator is not reliable enough to use on all
triggers. A trustworthy fast integral does not yet establish useful ranking:
both waveform families assign the loud real blip a larger lnBCR than the
moderate coherent injection.

| Method | Per-trigger local time | Outcome |
|---|---:|---|
| VAE covariance NS, 500 live points | 54-312 s | All stops/projection checks pass; evidence accuracy remains unresolved across seeds/estimators |
| VAE importance, fresh 100-live-point pilot | 30-83 s | 4/12 complete trigger repeats pass all weight/projection screens |
| VAE importance, existing 500-live-point reference pilot, pilot cost charged | 63-321 s | 4/6 pass weight/projection screens; useful normalization diagnostic, not a major speed gain |
| Linear Gaussian, analytic coefficients + NS500 | 15-25 s | 5/6 initial paired-trigger screens pass; one noise term fails by 0.005 nat beyond the fixed limit |
| Linear Gaussian, NS1000 and doubled slice steps, three refinement cases | 25-48 s | All three repeat comparisons pass; all 45 checked per-term high/high and low/high pair comparisons pass |

Times include setup and inference/pilot construction. Linear and importance
times also include numerical projection audits; the original VAE reference
timer excludes its small post-run audit overhead. Acquisition, plotting, and
reusable offline model fitting are excluded. The main method runs were
sequential. A few short mathematical/proposal checks overlapped the initial
reference run, so these are desktop latency measurements, not a precise
hardware-controlled speed ratio. Offline PCA fitting was timed separately in
`out_evidence_comparison/model_preparation.json`.

The original NS500 noise failure remains recorded. Refinement uses 1000 live
points and 20 slices per prior dimension, versus 500 and 10 initially; it does
not loosen the max(0.5 nat, three combined quoted standard errors) criterion.
The three refined cases are noise_1076, blip_0, and ccsn_618. Passing these
checks is local numerical evidence, not a global convergence proof.

Selected linear-baseline candidate values (mean of two repeats at the same
setting, with nominal Monte Carlo error of that mean):

| Trigger | lnBCR | Live points | Runtime per repeat |
|---|---:|---:|---:|
| noise_1076 | -0.199 +/- 0.070 | 1000 | 25-26 s |
| noise_618 | -0.165 +/- 0.098 | 500 | 15-16 s |
| blip_0 | 12.586 +/- 0.166 | 1000 | 45-48 s |
| blip_968 | -2.278 +/- 0.177 | 500 | 18-19 s |
| ccsn_1076 | 3.956 +/- 0.183 | 500 | about 20 s |
| ccsn_618 | 477.512 +/- 0.164 | 1000 | 41-47 s |

These are evidence ratios under the linear waveform prior, not estimates of
the VAE's evidence. They are not calibrated detection probabilities. Individual
repeats, evidence terms and flags remain in the CSV/JSON artifacts.

## What the comparison diagnoses

The two 100-live-point pilots fail catastrophically for the loud-blip signal:
one importance estimate has ESS about 1.2 out of 65536 draws. In contrast,
proposals constructed from two different 500-live-point posterior archives
give signal lnZ=2604.5353 and 2604.5334 with stable weights. The new candidate
NS reference itself gave 2602.6777. This demonstrates why neither dlogZ nor
one reference run may be treated as ground truth. The importance arithmetic
can be cheap and useful while obtaining a sufficiently covering proposal
remains expensive. Other importance runs retain tail-concentration failures.

For the loud blip, the posterior median |F_H1/F_L1| is 0.0083 (VAE) or 0.0085
(linear). About 59% of either posterior has this ratio below 0.01, compared
with 0.19% of the uniform-polarization prior. The allowed source orientation
therefore makes a coherent source nearly invisible in H1. This is consistent
with the plus-only source model; it is not evidence that cross polarization
was added. See `loud_blip_antenna_diagnostic.json`.

Recommended next development step: use the fast linear model to compare
coherent CCSN against independent CCSN-shaped transients in each detector,
alongside the blip/noise alternative. This isolates coherence from morphology
preference and tests whether the incoherent hypothesis needs broader support.
Any resulting prior/mixture choice must be frozen before held-out ranking
validation. Do not fix polarization or tune amplitude priors merely to change
the sign of this one blip. The VAE remains a model-quality comparator.

## Artifacts

- `out_evidence_comparison/baseline_trigger_candidates.csv`: one candidate row
  per trigger, both repeats, uncertainty, chosen numerical setting and status.
- `out_evidence_comparison/comparison.csv` and `comparison.json`: all methods,
  failed screens, individual evidence terms and per-term estimator comparisons.
- `out_evidence_comparison/comparison.pdf` and `comparison.png`: standalone
  plots; crosses denote failed individual-run diagnostics. Circles do not
  certify reference accuracy. Orange points include both numerical settings.
  The zero-lnBCR line is a visual reference, not a detection threshold; the
  60-second line is the proposed engineering target.
- `linear_pair_checks.json` and `linear_resolution_checks.json`: initial
  failure and subsequent unchanged-threshold refinement checks.
- `linear_math_checks.json` and `importance_math_checks.json`: analytic tests.

No production source files, model weights, dependency versions, cluster jobs,
commits or pushes were changed for this comparison. The sampler adapters are
isolated studies using private backend APIs; campaign integration is pending.

This is a six-trigger development comparison, not a population calibration or
production validation. It uses two noise segments, two real blips, and two
existing held-out CCSN injections (e1076 and e618). Inputs and source hashes
are recorded per run. The existing noise segments have unequal PSD quality;
these are numerical stress tests, not a representative background sample.

## Matched model definitions

The VAE reference and VAE importance estimator use the same shipped CCSN and
O3 PCA8-blip VAEs, latent N(0,1) prior, log-amplitude N(0,5), known sky,
psi Uniform(0,pi), and continuous arrival time within the same 20 ms window.
Source cross polarization remains zero. Amplitude and independent detector
noise scales with InvGamma(100,99) priors are integrated by the existing
likelihood. Every VAE run uses R32 compact projection and audits 16 pilot or
posterior points against the direct calculation.

Each trigger requires coherent H1L1 signal, H1 glitch and L1 glitch integrals.
Noise evidence is zero in the noise-relative convention. The same alpha=1,
beta=0.5 BCR formula is used throughout. No absolute-LnZ interpretation is
implied by a column labelled lnZ.

The reference uses the experimental covariance slice sampler with 500 live
points, ten slices per prior dimension and dlogZ=0.1. A successful stop and
projection check are labelled `valid` locally, but do not certify accuracy.
In particular, a new seed on the loud blip disagrees with earlier covariance
NS runs. The reference remains a candidate, not ground truth.

## Importance estimator

A separate 100-live-point NS pilot proposes where to sample. Its evidence is
not used in the importance estimate. The cost of that pilot is included.

Normal prior coordinates are standardized; finite uniform time/psi coordinates
are mapped through the inverse Normal CDF. A four-component Gaussian mixture
is fitted in these coordinates and converted to broadened Student-t components
with five degrees of freedom. The proposal is a normalized mixture of 95%
these components and 5% standard Normal prior draws. Independent samples are
then generated from the frozen proposal, separately from its training draws.
The density includes the coordinate Jacobian and every mixture component.

The estimator is logsumexp(log likelihood + log prior - log proposal) - log N.
The ordinary mean of the unnormalized weights estimates Z; its logarithm is
not a finite-sample unbiased estimator of lnZ. Four independent batches provide
repeatability and weight diagnostics. The initial screen requires total ESS
above 1000, maximum normalized weight below 0.01 in every batch, and batch lnZ
scatter below 0.5 nat. These diagnostics do not certify undiscovered modes.
Comparison with independent pilots and increased reference effort is separate.

A preliminary proposal-only check reuses an old 500-live-point loud-blip signal
posterior: 32768 new draws yield lnZ=2604.5353 with nominal error 0.0048 nat,
ESS=18708 and batch scatter 0.0058 nat. Proposal fitting and evaluation together
took about one second. This is NOT an end-to-end speed result: the existing
posterior cost is excluded, and a reference run overlapped this diagnostic.

## Linear Gaussian surrogate

Fit rank-eight PCA using training rows only, with the historical seed-zero
80/20 split: 1411 CCSN training waveforms and 195 O3a blips. The baseline waveform
is mean + B z, z ~ N(0,I), with B scaled by empirical training eigenvalues.
Generated waveforms are not renormalized individually, because that would make
the map nonlinear. The external amplitude prior, detector response, timing
prior and original noise-scale priors are retained. This is a different
waveform distribution from the VAE; matching their evidences is not a goal.

Conditional on amplitude, time, psi and detector noise scales, the latent
coefficients integrate analytically. If b and C are data/template and
template/template products for columns [mean,B], then

    log L_marg = b0 - C00/2 + v^T (I+C11)^(-1) v/2 - logdet(I+C11)/2
    v = b1 - C10

The remaining dimensions are sampled. To preserve the original noise-relative
normalization, the conditional ratio is averaged under eta|d,H_noise, an
InvGamma(N_bins+100, dd/2+99) density. A convenient Normal reference distribution
for log eta is exactly corrected by a log-density ratio in the likelihood.
This is a change of integration measure, not a data-dependent physical prior.
The log-eta Jacobian is included.

Detector basis correlations are precomputed by oversampled FFT and interpolated
within the same timing prior. Each likelihood evaluation needs only those
correlations and an eight-dimensional Cholesky solve. No waveform reconstruction
or full FFT is required inside the integration loop.

## Independent checks

- Twenty random low-rank Gaussian coefficient integrals agree with an
  independently constructed dense data-covariance calculation to 7e-12 nat.
- The transformed inverse-gamma density integrates to 1 within 7e-14.
- Random linear waveform projections against direct frequency-domain evaluation:
  data/template error below 5.6e-5, norm error below 8e-12 (unit amplitude).
- An analytic mixed Normal/uniform, highly anisotropic importance test has
  lnZ error -0.00137 nat with 32768 independent evaluation draws.

The baseline check initially exposed an inconsistent GMST source in the new
study implementation; it was corrected to use the likelihood's GMST before
any baseline evidence run. The production likelihood was not changed.

## Reproduction and interpretation

Use `uv run python studies/evidence_comparison.py --help` from starccato_lvk.
Choose a fresh --outdir. `--method reference --nlive 500` runs the candidate
reference; `--method importance --nlive 100` includes a fresh pilot per term.
`--model linear` selects the analytic-coefficient baseline. Default proposal
validation uses four batches of 16384 draws; seeds and slice counts are explicit.
Run `studies/check_comparison_math.py` and `studies/check_importance_math.py` for
the independent checks. `studies/summarize_evidence_comparison.py` retains failed
terms and outputs a CSV with numerical status and per-trigger lnBCR candidates.

Final decisions must use per-term agreement, independent-pilot repeatability,
per-trigger runtime including setup/pilot, and held-out ranking behavior.
A positive lnBCR for a real blip is retained, not forced to zero or negative.
An attractive ROC on six development cases is not a false-alarm calibration.
