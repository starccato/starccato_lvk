# Coherence alternative and VAE/PCA fidelity diagnostic

Completed locally on 2026-09-13. This is a development result, not production
validation or a measured population false-alarm rate.

The broadened incoherent alternative resolves the loud-blip ranking failure
in the tested linear model while retaining positive scores for all three
coherent injections. Separately, the five-dimensional CCSN VAE provides better
reconstruction than rank-five PCA, but the blip VAE offers no clear advantage
over PCA on the real O3b data-core fits. The historical blip validation split
has substantial leakage and must not support an unseen-event accuracy claim.

## Network evidence experiment

The coherent model is unchanged: rank-eight linear Gaussian CCSN waveform
prior, known sky, unknown polarization integrated over Uniform(0, pi), source
cross polarization zero, finite 20 ms arrival-time prior, log-amplitude
Normal(0,5), and independent detector noise-scale InvGamma(100,99) priors.
The band is 300–800 Hz and the strain bundles contain 4 s at 4096 Hz.

Add a detector-local CCSN-shaped transient to the incoherent alternative in
each detector. Its Gaussian waveform coefficients are integrated analytically.
It has an independent amplitude and arrival time, with the same 20 ms width
and centre shifted by the known-sky detector delay relative to the trigger
host. An equal, normalized mixture over the two waveform signs is integrated
analytically; a local waveform has no antenna factor to provide its sign.
There is no shared latent waveform, time, amplitude, or polarization across
the two independent transients.

The original per-detector alternative is 0.5 noise + 0.5 blip. The new one is
0.5 noise + 0.25 blip + 0.25 independent CCSN. These weights were fixed before
running this test. In the noise-relative evidence convention Z_N,i = 1:

    original lnBCR = ln Z_S - sum_i ln(0.5 + 0.5 Z_blip,i)
    extended lnBCR = ln Z_S - sum_i ln(0.5 + 0.25 Z_blip,i + 0.25 Z_CCSN,i)

Alpha remains one. The product of detector mixtures includes mixed cases such
as a transient in one detector and noise in the other. This is a deliberate
change of the alternative's prior, not an improvement in estimation of the
old BCR. Detector-local amplitudes have the original broad prior; they are
not exactly the antenna-scaled marginal amplitude prior of the coherent
model. Thus this is a coherent-versus-broader-independent comparison, not a
prior-independent measure of coherence.

| Case | Original lnBCR | Extended lnBCR | Nominal MC error of extended mean |
|---|---:|---:|---:|
| Loud real blip e0 | 12.586 | -3.951 | 0.171 |
| Real blip e764 | -1.649 | -1.495 | 0.119 |
| Real blip e968 | -2.278 | -2.182 | 0.159 |
| CCSN injection e1076 | 3.956 | 3.852 | 0.159 |
| CCSN injection e1106 | 2.354 | 3.642 | 0.146 |
| Loud CCSN injection e618 | 477.512 | 23.852 | 0.179 |
| Noise e1076 | -0.199 | -0.225 | 0.069 |
| Noise e1106 | 0.016 | -0.006 | 0.068 |
| Noise e618 | -0.165 | -0.161 | 0.096 |

Values are means of two repeats. Errors propagate the quoted per-term NS
Monte Carlo uncertainties; they do not include model error or undiscovered
modes. Zero is not a calibrated detection threshold. In particular, noise
 e1106 is consistent with zero, not a secure negative classification.

The loud blip's L1 evidence favors the independent CCSN-shaped transient over
the blip prior by about 17 nats. The coherent model can explain little H1
power using a near-null H1 antenna response. Giving the independent
alternative the same CCSN morphology removes the coherent preference in this
case. This supports inadequate coverage of the old alternative as part of
the failure; it does not establish that the VAE is intrinsically defective.
The coherent loud-injection score falls substantially because independent
CCSN waveforms are now credible alternatives too, but remains clearly
positive. Scores need not always decrease: allocating half of the original
blip weight to a worse-fitting CCSN transient can slightly increase a score.

There are only three real paired blips here, all L1-host events. They and the
injections/noise are selected development cases. The larger mirrored campaign
contains manifests/results but not local raw strain bundles. Its historical
scores were not used as evidence for the new hypotheses. The loud e0 bundle
also carries the existing warning that its PSD poorly describes its strain;
noise scales are integrated, but that does not certify the spectral model.

## VAE versus PCA

The shipped CCSN and blip VAEs both have five latent dimensions. For each
family, PCA5 and PCA8 are fitted only to the historical training rows. Both
models see the same standardized waveforms. Artifact checksums including dtype,
shape and array bytes reproduce all four recorded training/validation hashes
at the original float32 precision.

For VAE reconstruction, report both the deterministic encoder mean decoded
back to a waveform and latent optimization from two starts (encoder mean and
zero). PCA uses its ordinary least-squares projection. No new VAE was trained.
The outputs have different amplitude conventions: VAE output is normalized;
linear PCA reconstruction is not renormalized. The accompanying per-row
absolute overlaps provide a shape comparison insensitive to overall amplitude.

| Model/method | CCSN mean MSE, 353 rows | CCSN median absolute overlap |
|---|---:|---:|
| PCA5 | 0.296775 | 0.873598 |
| PCA8 | 0.207557 | 0.923646 |
| VAE5 encoder | 0.203730 | 0.940952 |
| VAE5 latent refit | 0.179914 | 0.947223 |

The CCSN VAE compresses this validation set more effectively at equal latent
dimension. Refitting improves over its encoder, so encoder error accounts for
some loss, but not all. These validation rows were used for checkpoint
selection, and a random waveform-row split is not a held-out progenitor-family
or independent simulation-catalogue test. Reconstruction quality does not
establish evidence accuracy, a calibrated waveform prior, or ranking utility.

### Blip validation leakage

The training NPZ has 244 rows representing 122 physical cores and their
negatives. The historical row split creates 195 training and 49 validation
rows. Of those 49 validation rows, **45 have an opposite-sign twin in
training**. There are 47 distinct physical events in validation, but only two
are absent from training. Moreover, the preprocessing PCA denoiser was fitted
on all retained cores before the train/validation split.

The raw blip mean reconstruction MSEs are 0.156562 (VAE encoder), 0.139358
(VAE latent refit), 0.099273 (PCA5), and 0.059603 (PCA8). These are recorded for
reproducibility, not interpreted as clean unseen-event performance. A corrected
training comparison must split by physical event before fitting preprocessing
or augmenting signs. Fixing only the random seed would not repair this.

## Real O3b waveform-shape comparison

Use all locally available frequency-stratified O3b sample manifests, with exact
GPS deduplication per detector: 84 distinct events, 38 H1 and 46 L1. One duplicate
manifest row is removed. These O3b events are separate from O3a training, but
are an existing development cohort rather than a pristine final evaluation
sample. All 84 events produced results; no fit failures were dropped.

Extract a 512-sample core around the whitened peak, without PCA denoising the
target. Fit both CCSN and blip families to the same observed noisy core using
its own PSD, the 300–800 Hz band, a free signed amplitude and a time shift
within +/-10 ms. The core FFT has 8 Hz spacing, so this is a compact morphology
diagnostic, not a re-evaluation of the full 4 s inference likelihood.

For each VAE, use four starts (encodings of both signs, zero, and a fixed-seed
prior draw), then joint latent/time optimization. PCA fits the span of its
mean and basis at 81 time shifts spaced by 0.25 ms, solving coefficients and
amplitude together by least squares. These fits ignore the latent prior:
PCA is a linear-span representation ceiling, and VAE optimization gives a
numerical lower bound on its best available fit. Their parameter search and
timing resolution differ, so very small fitting-factor differences should
not be interpreted as a definitive architecture ranking. All best VAE fits
reported optimizer success; that is not proof of finding the global optimum.

A fitting factor is the normalized, PSD-weighted overlap after fitting; one
means a perfect match to the observed core. Fitting factors are not evidence
ratios. The targets contain detector noise, so they are not known true glitch
waveforms and their residuals cannot be called pure surrogate error.

| Blip model | Median fit, all 84 | Median fit, 53 with peak/floor >=10 |
|---|---:|---:|
| VAE5 | 0.849595 | 0.897653 |
| PCA5 | 0.843042 | 0.900063 |
| PCA8 | 0.857506 | 0.904462 |

On the stronger in-band cores, the models perform similarly, with a small
advantage for PCA8. The whole frequency-stratified sample is not a randomly
weighted population estimate; some catalogue peaks lie outside our band.
The peak/floor subset is explicitly a stronger-in-band diagnostic, not a cut
selected by fitting outcome or a conventional network-SNR threshold.

With the VAEs, 14/84 real blips have fitting factors above 0.9 under both CCSN
and blip models. Those 14 are in the stronger 53-event subset. The CCSN VAE
fits better than the blip VAE on 17/84 overall, including 7/53 stronger cores.
These are counts of waveform-shape overlap in this cohort, **not
misclassification or false-alarm rates**. They substantiate the need for
network consistency beyond morphology.

## Numerical checks and interpretation

- 54 new NS evidence-term runs at 1000 live points, 20 slice steps per prior
  dimension, dlogZ=0.1, with a hard sample-budget failure limit. Reuse 36 prior
  term runs for the original six cases, preserving their provenance and
  originally selected settings. Each trigger has two complete sets of terms.
- All stop/projection screens pass. All 45 per-term repeat comparisons pass
  the existing max(0.5 nat, three combined quoted errors) tolerance. These
  comparisons are not 45 independent classification trials or a convergence
  proof.
- Maximum direct-versus-accelerated projection discrepancy is 0.000175 nat.
- Independent dense-covariance integration agrees with the equal-sign Gaussian
  mixture within 9.1e-13 nat over 30 random cases. Denominator normalization is
  checked when the two waveform alternatives coincide and when all Z equal 1.
- Independent recomputation of the extended score agrees within 7.2e-15 nat.
- All 504 O3b model/event fit rows are finite, unique at their intended grain,
  and have fitting factors in [0,1]. All four model-array provenance checks pass.
- The inference and fidelity processes overlapped. Runtime logs are diagnostic
  accounting, not a controlled performance benchmark. Old timings and evidence
  remain in their original output directories.

The next paper-facing steps are to retain the broader incoherent hypothesis
as a candidate, rebuild the blip split before further training, and compare
frozen VAE/PCA choices and mixture weights on a larger paired background and
injection set at fixed false-alarm rates. Do not infer that PCA is universally
better, or that accurate integration alone solves ranking calibration. No
production inference source, model weights, cluster jobs, commits or pushes
were changed by this study.

## Artifacts and reproduction

- `out_coherence_morphology/trigger_summary.csv`: all nine before/after scores.
- `out_coherence_morphology/results.json`: every term, seed, flag and provenance.
- `out_coherence_morphology/repeat_checks.json` and `validation.json`: checks.
- `out_coherence_morphology/math_checks.json`: independent Gaussian-mixture test.
- `out_coherence_morphology/coherence_fidelity.png` and `.pdf`: overview figure.
- `out_surrogate_fidelity/model_provenance.json`: artifact identity and split audit.
- `out_surrogate_fidelity/validation_rows.csv` and `validation_reconstructions.npz`:
  per-waveform results and inspectable reconstructions.
- `out_surrogate_fidelity/o3b_cohort.json`, `o3b_fits.csv`, `o3b_failures.json`,
  and `morphology_overlap.json`: full real-data cohort and fits.

From `starccato_lvk`, use fresh output directories:

```sh
uv run --no-sync python studies/coherence_morphology_check.py --outdir NEW_NETWORK_DIR
uv run --no-sync python studies/check_coherence_math.py
uv run --no-sync python studies/surrogate_fidelity_check.py --outdir NEW_FIDELITY_DIR
```

The network runner explicitly reuses the archived original-six baseline
results. `studies/summarize_coherence_fidelity.py` reads the completed default
study directories and writes the checked tables and figure. The signed-prior
option is confined to the experimental linear-study adapter; its default
preserves the previous study's Gaussian integral.
