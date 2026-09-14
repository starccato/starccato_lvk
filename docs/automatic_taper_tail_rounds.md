# Automatic taper and CCSN-tail development rounds

All three development rounds are complete: 51 model/case combinations on 24 unique data cases from eight event groups. The 0.4 s taper cures the large short-window leakage in these examples. Neither early-only nor split early/late PCA improves every ranking. Full PCA8 with the longer taper remains the working reference; late-waveform representation and timing ambiguity remain unresolved.

The same saved data and full injections are used throughout. This is a controlled model-development experiment, not a real coincident search or false-alarm calibration. New acquisition workflows permit time-shifted detector noise; no new acquisition was needed for these comparisons.

## What was tested

Round 1 repeats all 24 usable cases with a 0.4 s segment taper and tests 0.8 s on three complete real-blip/background/injection triples. Round 2 audits all 353 held-out CCSN waveforms. Round 3 compares early-only and decorrelated early/late Gaussian surrogates on H1_409, L1_781 and L1_315, representing SNR 8/16/32 and both early- and late-dominated waveforms. The initial plan and subsequent decisions are retained alongside the results.

Known sky is fixed and polarization is integrated. Source cross polarization remains zero. The 300–800 Hz band, PSDs, amplitude/time/noise-scale priors and incoherent mixture weights (0.5 noise + 0.25 blip + 0.25 independent CCSN per detector) stay fixed. No injected tail is removed or signal renormalized for an ablation.

Full uses PCA8 on the original standardized training rows. Early uses PCA8 after a gate that stays one through +10 ms from the stored alignment centre and fades to zero at +15 ms. Split uses four early and four late Gaussian coefficients, independent of one another but shared across detectors under the coherent hypothesis. Both alternate priors are fitted on training rows only, without renormalizing the gated waveforms.

Gaussian coefficient integration is analytic conditional on nuisance variables. The remaining evidence integrals use NS500 with two seeds and dlogZ=0.1, with the existing NS1000 refinement for failed term pairs. This study does not validate the nonlinear VAE evidence integral.

## Evidence checks and results

Completed cases: {'early_taper04': 9, 'full_taper04': 24, 'full_taper08': 9, 'split_taper04': 9}. All selected term checks pass: True. Refined pairs: 0. Maximum audited direct-versus-accelerated likelihood difference: 4.6e-05. These checks screen numerical failures but do not prove that every posterior mode was found.

| Event | Class | Full, 0.4 s | Full, 0.8 s | Early, 0.4 s | Split, 0.4 s |
|---|---|---:|---:|---:|---:|
| L1_791 | real_glitch | -0.08 | — | — | — |
| L1_791 | noise | 0.96 | — | — | — |
| L1_791 | inj_ccsn | 25.92 | — | — | — |
| L1_322 | real_glitch | -2.44 | — | — | — |
| L1_322 | noise | -0.14 | — | — | — |
| L1_322 | inj_ccsn | 24.04 | — | — | — |
| H1_409 | real_glitch | -2.64 | — | -2.80 | -2.73 |
| H1_409 | noise | -0.14 | — | 0.07 | -0.01 |
| H1_409 | inj_ccsn | 5.80 | — | 5.51 | 6.00 |
| H1_838 | real_glitch | -1.68 | — | — | — |
| H1_838 | noise | 0.39 | — | — | — |
| H1_838 | inj_ccsn | 1.88 | — | — | — |
| H1_869 | real_glitch | -1.54 | — | — | — |
| H1_869 | noise | -0.05 | — | — | — |
| H1_869 | inj_ccsn | 11.83 | — | — | — |
| L1_1122 | real_glitch | -13.48 | -13.67 | — | — |
| L1_1122 | noise | -0.19 | -0.17 | — | — |
| L1_1122 | inj_ccsn | 8.67 | 7.36 | — | — |
| L1_781 | real_glitch | -16.18 | -16.21 | -5.04 | -18.88 |
| L1_781 | noise | -0.21 | -0.18 | -0.07 | -0.26 |
| L1_781 | inj_ccsn | 24.24 | 24.39 | 22.65 | 24.02 |
| L1_315 | real_glitch | -2.35 | -2.72 | -1.86 | -2.46 |
| L1_315 | noise | 0.08 | -0.15 | -0.11 | -0.05 |
| L1_315 | inj_ccsn | 24.99 | 24.64 | 20.61 | 20.67 |

The CSV retains individual hypothesis log evidences relative to noise, quoted Monte Carlo errors, repeat differences and timings. An lnBCR=0 cut is not a calibrated detection threshold; a positive value in a noise example is not itself an established false-alarm rate.

## Taper diagnosis and rejected candidate

The earlier 10 ms taper let strong spectral structure spread into retained frequency bins. In the worst H1 background, 90.8% of its whitened band power lies in 450–550 Hz with a 10 ms taper; this falls to 18.1% with 0.4 s. The largest short-taper bins are near 490–500 Hz. This implicates leakage around narrow in-band structure, not simply low-frequency drift.

A sixth-order 50 Hz zero-phase high-pass filter on buffered raw strain was tested as an alternative. It preserved the full injections in band to 2.4e-9 relative norm but left the worst short-taper mean band power near 66.6. It was rejected without evidence runs. Long-taper window-corrected noise means are near unity, but finite-window Fourier-bin correlations remain a likelihood approximation. Compare both lnZ and lnBCR across taper lengths before choosing a production configuration.

## Is the tail useful?

The cited rotational-CCSN study deliberately focuses on bounce and roughly the next 10 ms, discussing increasing stochasticity afterward. That motivates this ablation; it does not show that all later GW power is useless. [Nunes et al., 2024](https://arxiv.org/html/2403.04938v1)

Of 353 validation waveforms, 121 put more than half their time-domain power outside the retained early component, and 55 peak after +15 ms. Frequency and PSD weighting matter: much of some tails is below our 300 Hz analysis cutoff. The table below therefore measures early-component SNR using each injection's actual detector PSDs, masks and antenna weights.

| Event | Full injected SNR | Early-component SNR |
|---|---:|---:|
| L1_322 | 32.00 | 28.79 |
| L1_791 | 16.00 | 2.00 |
| H1_409 | 8.00 | 7.98 |
| H1_838 | 16.00 | 15.98 |
| H1_869 | 32.00 | 31.85 |
| L1_1122 | 8.00 | 7.98 |
| L1_315 | 32.00 | 28.70 |
| L1_781 | 16.00 | 1.98 |

The early and late band powers have cross terms, so their squared SNR ratios need not sum to one. The early-component SNR is not the result of injecting a renormalized early-only signal.

A stochastic astrophysical waveform is still shared across detectors after the sky-dependent response and delay. Treating late waveform coefficients as uncertain is therefore different from treating each detector tail as independent noise. Split tests the former. It is a finite-rank Gaussian approximation, not a demonstrated physical stochastic-process model.

The cached 1764-row CCSN archive stores arrays without per-waveform physical labels or bounce-time metadata. The gate uses its existing alignment convention. These tests cannot establish which rotation/EOS families generate each late-dominated example or provide a held-out-family validation. A bounce-only paper scope should use an explicitly defined physical catalogue selection rather than silently discarding tails from every signal.

## VAE versus PCA and runtime

The saved full-waveform CCSN reconstruction comparison favours the VAE mainly in the early region: latent-refit VAE early MSE 0.0946 versus PCA8 0.1345. Late-region errors are much closer, 0.2917 versus 0.3039. The encoder-only VAE late error is 0.3377. These are standardized waveform errors, not noise-weighted evidences, and no new VAE training was performed in these rounds.

Median one-pass-equivalent five-term diagnostic seconds: {'early_taper04': 36.3617759164772, 'full_taper04': 35.26056159425934, 'full_taper08': 37.13100491699879, 'split_taper04': 33.81263027052046}. Timings include setup/compilation/audits, average two selected repeats, and may include reused-term recorded times. Concurrent local jobs contended for resources. They exclude acquisition and the cost of discarded/refined runs; they are not an end-to-end production benchmark.

## Files and reproduction

- `out_auto_rounds/all_scores.csv` and `all_term_checks.csv`: complete per-case numerical audit.
- `out_auto_rounds/changes_from_full_taper04.csv`: matched changes and quoted error screens.
- `out_auto_rounds/tail_validation.csv`, `tail_injected_snr.csv`, `tail_summary.json`: information and reconstruction audits.
- `out_auto_rounds/conditioned_data_audit.json`, `taper_spectrum.json`: retained rejected-candidate and spectral checks.
- Each run directory contains configuration/source hashes, original/refined term results and posterior samples.

Run `uv run --no-sync python studies/summarize_auto_rounds.py --require-complete` from starccato_lvk to verify and rebuild this report. No default models, production preprocessing settings, commits, pushes or cluster jobs are changed by this study.

## Fixed early/full mixture diagnostic

Combine numerical evidences as Z_signal = (Z_full + Z_early)/2, and apply the same mixture to each independent-CCSN alternative. This preserves the outer noise/blip/CCSN weights. The coherent hypothesis shares its model branch across detectors; the incoherent hypothesis allows each detector its own branch. The blip hypothesis uses its original full-run evidence, since it is unchanged. These are not averages of lnBCR. Weights were fixed equally before the late-dominated early-model injection results were examined.

| Event | Class | Mixture lnBCR | P(full branch given signal,data) |
|---|---|---:|---:|
| H1_409 | inj_ccsn | 5.69 | 0.667 |
| H1_409 | noise | -0.04 | 0.453 |
| H1_409 | real_glitch | -2.65 | 0.632 |
| L1_315 | inj_ccsn | 25.65 | 1.000 |
| L1_315 | noise | 0.01 | 0.528 |
| L1_315 | real_glitch | -2.03 | 0.308 |
| L1_781 | inj_ccsn | 24.42 | 1.000 |
| L1_781 | noise | -0.14 | 0.475 |
| L1_781 | real_glitch | -5.06 | 0.000 |

The mixture costs both component evidence calculations in deployment; assembling this diagnostic from saved runs costs no new sampling. Branch probabilities are conditional on the signal hypothesis, not astrophysical detection probabilities. Selecting this or another model from these cases still requires a subsequent frozen evaluation.

## Residual taper dependence

Of 9 matched 0.4-to-0.8 s comparisons, 1 exceeds the diagnostic screen max(1 lnBCR unit, three combined quoted errors).
The exception is L1_1122_inj_ccsn: delta lnBCR = -1.311, combined quoted error 0.267.

The large short-taper problem is resolved in these examples, but exact taper independence is not established. Individual noise-relative lnZ values can change more than lnBCR because some effects cancel between hypotheses. No exact finite-window covariance validation has been completed.

## Timing and conditional-evidence diagnosis

Posterior time offsets below are relative to the actual injected template reference. They are not inferred physical bounce times, since the cached catalogue lacks that metadata.

| Event | Model | Median reference-time offset (ms) | 5–95% interval (ms) |
|---|---|---:|---:|
| H1_409 | full_taper04 | -0.017 | -0.110 to 0.073 |
| L1_781 | full_taper04 | 6.041 | 5.979 to 6.107 |
| L1_315 | full_taper04 | -0.752 | -0.771 to -0.732 |
| H1_409 | early_taper04 | -0.020 | -0.116 to 0.074 |
| L1_781 | early_taper04 | 8.659 | 8.591 to 8.794 |
| L1_315 | early_taper04 | -0.002 | -0.050 to 0.047 |
| H1_409 | split_taper04 | -0.019 | -0.113 to 0.071 |
| L1_781 | split_taper04 | 5.074 | 5.016 to 5.132 |
| L1_315 | split_taper04 | -0.779 | -0.797 to -0.759 |

A follow-up fixes time to the known injected reference and integrates the remaining signal parameters, including polarization. The uniform time-prior density is removed when conditioning. This changes the signal hypothesis and is not a replacement lnBCR: its denominator has not been recomputed.

| Injection | Model | Time-marginal signal ln(Z/Z_noise) | Fixed-reference signal ln(Z/Z_noise) |
|---|---|---:|---:|
| H1_409 | full | 27.669 | 32.592 |
| H1_409 | early | 26.971 | 31.952 |
| L1_781 | full | 32.801 | 0.527 |
| L1_781 | early | 22.222 | 0.151 |

All eight conditional-evidence runs reach dlogZ=0.1 and pass the selected repeat/projection screens. The bounce-dominated control has strong evidence at the correct reference time. For L1_781, both fixed-time evidences are near noise, while the time-marginal fits shift several milliseconds and rank strongly. The data support a coherent transient, but these surrogates do not faithfully recover its injected morphology and reference time. This is evidence of model mismatch/time ambiguity, not evidence of a new timestamp or integration bug.

## Fits optimized in the actual likelihood band

A further diagnostic optimizes the noiseless injected shape using the actual 300–800 Hz masks, PSDs and antenna weights. It permits a free signed amplitude. VAE5 uses four latent starts at fixed reference time and eight with time free within ±10 ms. PCA uses an unconstrained mean-plus-basis span and a 0.25 ms grid for free time. These prior-free fitting factors measure achievable representation in this bounded optimization, not evidence, posterior probability, or certified global optima.

| Injection | Model | Fixed-reference fitting factor | Free-time fitting factor | Free-time offset (ms) |
|---|---|---:|---:|---:|
| H1_409 | vae5 | 0.992 | 0.995 | -0.042 |
| H1_409 | full | 0.988 | 0.988 | 0.000 |
| H1_409 | early | 0.995 | 0.995 | 0.000 |
| H1_409 | split | 0.983 | 0.983 | 0.000 |
| L1_781 | vae5 | 0.365 | 0.644 | 0.399 |
| L1_781 | full | 0.509 | 0.782 | 6.000 |
| L1_781 | early | 0.169 | 0.690 | 9.750 |
| L1_781 | split | 0.638 | 0.775 | 5.000 |
| L1_315 | vae5 | 0.901 | 0.903 | 0.023 |
| L1_315 | full | 0.881 | 0.909 | 0.250 |
| L1_315 | early | 0.866 | 0.866 | 0.000 |
| L1_315 | split | 0.863 | 0.863 | 0.000 |

For the hard L1_781 example, the best located VAE fixed-time fit has latent norm 8.72, and its free-time fit has norm 5.16. Such excursions are strongly penalized by a standard Gaussian latent prior. Thus even these fitting factors do not imply a successful VAE evidence calculation. Full-waveform reconstruction MSE alone misses this in-band failure. No VAE was retrained in this study.

## Decision after these rounds

Keep the full PCA8 model and 0.4 s taper as the current comparison baseline, with 0.8 s retained as a sensitivity check. Do not adopt a universal early-time cutoff: the L1_781 injection has full network SNR 16 but only about 2 in its early component, and the early-only model weakens real-blip rejection from lnBCR -16.18 to -5.04. The split model also has no consistent advantage; at SNR 32 its injection lnBCR is about 20.67 versus 24.99 for full PCA8. The fixed early/full mixture inherits weaker blip rejection in this example and costs both models.

A defensible narrower bounce-focused scope needs physical catalogue metadata and an explicit source selection. For a broader CCSN scope, prioritize training/validation in the actual likelihood band, adequate coverage of late-dominated shapes, and a coherent uncertain-tail model. A frequency-domain decoder architecture alone would not address the demonstrated representation/prior mismatch. Preserve the current analytical Gaussian integration path as a reference for any new nonlinear VAE estimator.

These are development results on eight event groups, not a frozen estimate of misclassification rates or a globally best model. No large OzSTAR campaign or default replacement is justified by these checks alone. The new time and shape diagnostics are saved in injection_time_audit.csv, fixed_time/results.json and noise_weighted_shapes.csv under out_auto_rounds.
