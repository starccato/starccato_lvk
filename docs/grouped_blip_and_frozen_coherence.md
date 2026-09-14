# Corrected blip training and frozen local coherence pilot

This is a local numerical and model check, not a calibrated false-alarm rate or a production VAE evidence result.

The blip split leakage is repaired and three VAE candidates are trained. The most consequential new finding is an inadequate 10 ms FFT taper: boundary leakage inflates background power and suppresses coherent-injection scores despite successful nested-sampling diagnostics. A separately labelled 0.4 s taper sensitivity test appears at the end of this report. The original 24-case table is retained as an audit, not promoted to final campaign results.

## Training repair and VAE/PCA comparison

Physical O3a events are split before learned preprocessing and sign augmentation: 97 training events and 25 validation events (194/50 signed rows). The denoiser and conditioning scale use training events only. The fixed-split loader rejects overlapping group IDs and conflicting resplit arguments; artifacts embed split provenance. No shipped model weights or registry defaults were replaced.

Three VAE5 seeds were trained for 1000 epochs. Seed 0 was selected solely by validation encoder MSE: 0.02635, versus 0.02707 and 0.02716. PCA5 and PCA8 on the same split give 0.02325 and 0.01178. These denoised-target validation losses are not directly comparable to the old leaked split.

On the existing 84-event O3b development sample (38 H1, 46 L1), median fitting factors are VAE5 0.8286, PCA5 0.8300, PCA8 0.8401. For the 53 stronger observed cores, medians are 0.8937, 0.8920, 0.8961. These are prior-free fits to noisy data, not evidences or classification rates. O3b was not used to select the new training seed, but this sample has been examined before. There is no demonstrated VAE advantage for blips in this comparison.

For context, the saved 353-waveform CCSN validation comparison uses the unchanged shipped model (current hash matches its saved provenance). Mean standardized waveform MSE is VAE5 encoder 0.2037, VAE5 latent refit 0.1799, PCA5 0.2968 and PCA8 0.2076. This supports retaining the VAE for CCSN representation studies, but those prior-free waveform errors do not establish more accurate or faster VAE evidences. CCSN training was not repeated in this update.

## Frozen network experiment

The first six catalogue draws yielded two usable paired events; four failed acquisition because coincident data were unavailable/nonfinite. Their records remain in out_frozen_coherence. A separate six-event draw was frozen conditional on public H1/L1 data availability before its evidence evaluation. It excludes the earlier local pilot and 84-event sample; historical campaign scores were not consulted, but it is not a blind historical test set. Results from the two draws are labelled separately below.

Each usable event supplies the real trigger, a window 100 s earlier, and a raw held-out CCSN catalogue waveform injected into that earlier window. The two source draws use distinct waveforms within each draw. Known sky is fixed, polarization is integrated uniformly on [0, pi), and source cross polarization is zero. The time prior is 20 ms, log amplitude is Normal(0,5), and detector noise scales have IG(100,99) priors. The likelihood uses 300–800 Hz in 4 s at 4096 Hz.

Both waveform families use rank-8 linear Gaussian PCA surrogates. Gaussian latent integration is analytic conditional on nuisance variables; NS integrates the remaining variables. Thus total lnZ is still numerical. The incoherent mixture is fixed per detector at 0.5 noise + 0.25 blip + 0.25 independent CCSN-shaped transient, with equal independent polarity weights. In noise-normalized evidence units, lnBCR = ln(Z_signal/Z_noise_network) - sum_d ln[0.5 + 0.25 Z_blip,d/Z_noise,d + 0.25 Z_CCSN,d/Z_noise,d].

All 24 completed cases pass the selected term screens: dlogZ <= 0.1, direct-versus-accelerated projection error < 0.01, and two-seed agreement within max(0.5, 3 combined quoted errors). 2 of 120 term pairs required the prescribed NS1000/slices20 refinement from NS500/slices10. All originals are retained. These checks do not prove global evidence accuracy or quantify all numerical error.

| Draw | Event | Real blip lnBCR | Background lnBCR | Injection lnBCR | Injected H1 / L1 SNR |
|---|---|---:|---:|---:|---:|
| First | L1_791 | -0.27 | 0.04 | 8.98 | 12.65 / 9.80 |
| First | L1_322 | -2.43 | -0.18 | 24.12 | 20.66 / 24.43 |
| Availability | H1_409 | -2.81 | -0.04 | 6.50 | 5.81 / 5.50 |
| Availability | H1_838 | -2.15 | 0.35 | 1.66 | 0.87 / 15.98 |
| Availability | H1_869 | -1.87 | -0.08 | 12.20 | 25.96 / 18.71 |
| Availability | L1_1122 | -4.72 | -0.10 | 3.01 | 5.87 / 5.43 |
| Availability | L1_781 | -6.05 | -0.26 | 0.40 | 11.84 / 10.77 |
| Availability | L1_315 | -0.14 | -0.13 | 2.08 | 18.00 / 26.46 |

The CSV includes quoted Monte Carlo errors, differences between repeats, the original narrower score, and diagnostic timings. The plot error bars propagate quoted term errors to the mean of two scores; they omit model error and undiscovered modes. Zero is not a calibrated detection threshold.

## Input checks and limits

All eight injection inputs pass independent cross-detector Fourier deprojection, target-SNR, identical-PSD, shared-epoch, and bundle-hash checks. L1_791 has its strongest local in-band observed peak at -72.5 ms, outside the +/-10 ms arrival window; its score cannot establish rejection of an accurately centred blip. This peak is an annotation, not a fitted waveform centre. Other host peaks lie within 10 ms.

The 100 s offsets are real off-trigger backgrounds, not certified Gaussian noise. In particular, L1_1122 background L1 mean whitened band power is 12.1, and L1_315 background H1 mean power is 66.6 (medians 1.31 and 1.58). Follow-up time-series inspection localizes 92% and 97% of their band power to the outer 0.5 s at each edge. Increasing the taper from 0.01 s to 0.4 s reduces these means to 0.923 and 0.936 (1.055 and 1.069 after dividing by mean-square window). This strongly implicates boundary spectral leakage, which the median-only quality check and dlogZ convergence both miss. The original table remains an audit result, not a validated production preprocessing configuration. See input_caveats.pdf and taper_audit.json.

H1_838 demonstrates the geometry limitation: network SNR 16 consists of H1 SNR 0.87 and L1 SNR 15.98, producing only modest coherence support. Known sky constrains delays and antenna patterns but cannot create information in an insensitive detector. Scores at different SNRs here also use different source waveforms, skies and backgrounds, so this is not a controlled SNR curve.

Eight real blips and eight off-trigger backgrounds cannot estimate a rare-event false-alarm rate. Injections share their background windows, so the 24 cases are not 24 independent events. The eight injections use six distinct catalogue waveforms: indices 248 and 160 repeat across the two draws. L1_781 gives only lnBCR 0.40 despite balanced detector SNRs 11.84/10.77, so antenna geometry alone does not explain all weak scores. The broader hypothesis reduces morphological mismatch risk, but these results do not establish a universal misclassification rate.

## Runtime and next decision

The selected five-term, one-repeat-equivalent diagnostic runtime has median 30.7 s and range 22.6–45.5 s. This sums half the two-repeat term times, including setup, compilation and projection audits. Local jobs overlapped; downloads, all repeats/refinements and cohort orchestration are excluded. It is not an end-to-end production speed benchmark.

Use PCA8 as the fast evidence baseline and retain the corrected VAE5 as a candidate. A VAE-specific paper claim still needs a demonstrated CCSN representation or ranking benefit plus validated VAE evidence integration; this PCA result does not resolve nonlinear VAE integration. Before a large OzSTAR campaign, resolve the demonstrated taper sensitivity and define trigger timing/data-quality handling, then freeze an evaluation protocol with SNR and weaker-detector-SNR strata, held-out signal families, and enough background exposure to calibrate a threshold. Do not tune mixture weights on this pilot.

Validation: 26 scoped core tests and 15 scoped downstream tests passed (three core download tests needed an approved network-enabled rerun). Tests include fixed-split preservation, overlap rejection, and invariance of the learned denoiser to validation-only perturbations. No cluster submission, commit, push, or default-model replacement was performed.

## Reproducible artifacts

- `../blip_train_grouped/selection.json`: seed selection, trained models and hashes.
- `out_grouped_blip_fidelity/`: 84-event raw-data fidelity comparisons and split audit.
- `out_frozen_coherence/` and `out_frozen_paired_coherence/`: frozen cohorts, acquisition failures, data/model hashes, posterior samples and all original/refined evidence terms.
- `out_frozen_paired_coherence/trigger_scores.csv`, `summary.json`, `input_validation.json`: compact results and independent input checks.
- `out_frozen_paired_coherence/grouped_frozen_comparison.pdf`: figure.

Rebuild the completed-run summary with `uv run --no-sync python studies/summarize_grouped_frozen.py` from starccato_lvk.

## Matched taper sensitivity (post-hoc diagnostic)

A separate saved run repeats L1_1122, L1_781 and L1_315 backgrounds/injections with a 0.4 s taper. The two worst boundary-leakage cases and the balanced-SNR16 weak-score case were selected after inspecting the pilot. Strain, PSDs, injections and statistical priors are identical; PSDs are not manually rescaled. The noise-scale parameter can absorb the window-power change. Window-induced frequency correlations remain a Whittle-likelihood approximation, requiring explicit validation for final calibration.

| Event | Case | 0.01 s taper lnBCR | 0.4 s taper lnBCR | All selected checks pass |
|---|---|---:|---:|---|
| L1_1122 | noise | -0.10 | -0.16 | True |
| L1_1122 | inj_ccsn | 3.01 | 8.67 | True |
| L1_781 | noise | -0.26 | -0.21 | True |
| L1_781 | inj_ccsn | 0.40 | 24.20 | True |
| L1_315 | noise | -0.13 | -0.23 | True |
| L1_315 | inj_ccsn | 2.08 | 24.52 | True |

Across all 16 original off-trigger detector windows, changing the taper to 0.4 s puts window-corrected mean band power in 1.004–1.153 (the 10 ms range was 1.100–66.794). This is direct evidence for a preprocessing defect in the short-taper configuration. The six-case evidence sensitivity is not a revalidation of every real blip or the whole cohort. Production defaults remain unchanged; the next frozen evaluation should validate the longer taper and its likelihood normalization across all classes before cluster-scale calibration.
