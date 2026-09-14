# Finish plan: which evidence ratio is useful for burst candidates?

Scope frozen 14 September 2026 after the request to finish the project. This
supersedes the broader cWB and four-model training plans. The main experiment is
one confirmation cohort with unchanged PCA models. There is no open-ended model
search, no new VAE training and no requirement to beat a search pipeline.

## The paper's message

Provisional message to test, not a conclusion to force:

> For CCSN-like burst candidates, signal-versus-noise evidence measures excess
> signal support but does not by itself reject loud glitches. Comparing coherent
> signal evidence with explicit incoherent alternatives gives useful ranking,
> with a measurable trade-off between glitch rejection, weak-signal recovery and
> computational cost. Compact waveform surrogates make this study practical.

Use **evidence ratios**, not raw lnZ across different data stretches. A raw data
normalization/PSD change can alter absolute lnZ without altering the meaningful
signal-versus-alternative odds. Current saved logZ terms are already relative to
the noise reference.

The general usefulness of Bayesian evidence ratios for bursts is not new:
BayesWave already demonstrates it. Our contribution must be the concrete,
reproducible study of source-specific CCSN/glitch surrogates, the choice of
alternative hypotheses, numerical reliability and cost. Do not claim the first
Bayesian burst-ranking method or a demonstration for all burst morphologies.

Working title: **Evidence ratios for CCSN burst candidates: coherence, glitch
models and computational cost**. VAE performance is a secondary comparison.
No claim that the VAE must win, or that "fast" has already been established.

## Three questions

1. **Which alternative hypothesis makes evidence useful for ranking?** Compare
   recovered SNR, a simple fitted-coherence statistic, signal/noise Bayes factor,
   coherent/independent-CCSN Bayes factor, signal/blip-noise mixture odds and the
   current extended lnBCR. Weights stay at existing fixed values. Report signal
   versus real blips and signal versus ordinary background separately.
2. **What changes when a second detector contributes information?** Compare H1
   and L1 morphology odds with H1L1 coherent odds using the same detector strains.
   Report signal strength and weaker-detector SNR. Single-detector odds use the
   saved detector-local amplitude/shape priors and have no inter-detector
   coherence interpretation. Do not claim they are a newly matched physical
   source-prior inference calculation.
3. **Are the evidence estimates sufficiently stable, and what do they cost?**
   Repeat seeds, compare with higher-live-point runs on preselected cases, audit
   accelerated projections against direct calculations, and report accuracy,
   availability, failed attempts and hardware-dependent runtime.

## What is already done, and what it does not establish

The first real-data cohort has 98 available groups x three classes x two CCSN
surrogates. It has passing configured sampler/repeat/projection checks and a
recovered coherent-SNR baseline. It is development evidence, not untouched final
validation. Signal and noise cases share their background; uncertainty must
resample whole groups. The catalogue blips have a different loudness distribution
from the injections. This is a candidate classification experiment, not a FAR.

The current VAE comparison changes the CCSN surrogate while retaining a PCA blip
model. It shows no established network-ranking advantage at about three times the
validated analysis cost. It does not prove that VAE glitches cannot help. The
smaller glitch reconstruction study also found no advantage. Resolving every
possible ML improvement is unnecessary for the present evidence-ranking paper.

The prior numerical work repaired important timing, taper and sampler issues.
Use the current frozen implementation; do not combine old results from different
likelihoods into a purported runtime improvement. Analytic integration of Gaussian
PCA coefficients is conditional on nuisance parameters: total evidence is still
numerical. A dlogZ stop is not a certificate against missed modes or shared bias.

## Experiments, kept deliberately short

### E1. Saved-score decomposition — completed

`studies/burst_score_ablation.py` reuses all saved terms and SNR scores. It forms
nonlinear mixtures within each sampler repeat before averaging, reproducing all
588 archived scores exactly. It computes paired group-bootstrap AUC intervals
and exports H1/L1 morphology scores. No sampling or training was required.

Preliminary PCA AUC (signal/blip, signal/background):

- Recovered coherent SNR: 0.5270, 0.9975.
- Signal/noise evidence: 0.5151, 0.9924.
- Simple coherent-minus-independent maximized log likelihood: 0.7463, 0.5248.
- Coherent/independent CCSN evidence: 0.9425, 0.8222.
- Signal/blip-noise mixture odds: 0.9428, 0.9499.
- Extended lnBCR: 0.9645, 0.8976.

These results motivate the provisional message and expose a real trade-off:
adding independent CCSN-shaped alternatives improves rejection of some blips but
can reduce ordinary-background discrimination. Do not hide that trade-off or tune
weights to make every curve improve. Simple SNR uses a nine-column PCA subspace
with fixed PSD, while evidence uses probabilistic priors/noise treatment; this is
not an experiment isolating marginalization as the sole causal difference.

Artifacts: `out_burst_score_ablation/report.md`, `summary.json`, `scores.csv`.
All new comparisons on these examined data remain exploratory.

### E2. One fixed confirmation cohort — completed

- 100 new groups: 50 H1-host and 50 L1-host blips, with one real blip, ordinary
  background and CCSN injection per group: 300 cases.
- Signal and noise use identical background pairs. Noncoincident/time-shifted
  donor data remain allowed, with full source provenance.
- Every source epoch is separated by at least 70 seconds from the first ROC
  cohort and from other new episodes in the same detector.
- 100 waveform rows not injected in the original ROC cohort; same previously
  examined catalogue. This is new-background/unused-row confirmation, **not**
  an unseen-family or fully blind waveform-generalization test.
- Injected network SNR 4, 6, 8, 12, 16, balanced across detector hosts, to include
  the detection transition rather than only loud recoverable signals.
- Same fixed PCA8 CCSN and blip models, source h_cross=0, known sky, unknown psi,
  300–800 Hz band, 0.4-second taper, amplitude/time/noise priors and mixture weights.
- Primary NS500/slices10, two seeds; existing prescribed failed-pair refinement
  to NS1000/slices20. Preserve original failures. No score-based replacements.
- Calculate recovered H1, L1 and coherent H1L1 SNR with direct-response audits.
  Derive single-detector evidence morphology odds from the already computed
  detector-local terms; no separate expensive single-detector campaign.
- Report empirical ROCs, paired uncertainty and a moderate 10% background
  operating point. Test-set ROC thresholds are descriptive, not calibrated
  prospective search thresholds; no rare-event or livetime claim.

Frozen manifest: `out_burst_confirmation/cohort.json`, SHA256
`e8a42077deda9e7b2b69e82da9ce1c4483ce019fe988ad964b77b4d91dfc9191`.
Driver: `studies/burst_confirmation.py`; deployment uses the existing Fred area
`/fred/oz303/avajpeyi/results/roc100_20260913` and unchanged base snapshot code/models.

### E3. Numerical gate — part of E2, not another population campaign

Before the remaining 96 groups are acquired/ranked, test four preselected groups
(indices 0,4,50,54), covering both hosts and SNR extremes. All three classes give
12 cases. Compare primary runs to NS1000/slices20 with independent seeds, retaining
prescribed refinement if its own repeat check fails. Audit all 60 evidence terms.
Require mean-logZ differences <=max(0.5 nat, three combined reported standard
errors), plus the original dlogZ/repeat checks and <0.01 direct-projection/SNR
errors. `studies/burst_confirmation_gate.py` records failures and blocks expansion.
This is a bounded accuracy screen, not a proof of global evidence correctness.

Execution result, 14 September 2026: the amended reference selection passed all
60 term comparisons, with maximum absolute mean-logZ difference 0.4328 nat.
The direct-projection checks also passed. The remaining cohort was released by
the successful gate; all 285 available population cases subsequently passed
their configured numerical checks. The full reference checks
are saved in `out_burst_confirmation/reference_gate.json`.

### E4. Write-up and figures — generated from the frozen results

Completed 14 September 2026: four figures, the compact-output audit and the
initial eight-page manuscript are available. See `out_burst_confirmation/assessment.md`
for findings and limits. The active paper is `../manuscript/ms.tex`; the prior
working draft and uncommitted edits are preserved in its `archive/` directory.

Required figures: (1) score comparison ROC panels for H1/L1/H1L1 and both negative
classes; (2) evidence repeat/reference stability with runtime and failure counts;
(3) detection efficiency/score behavior versus signal strength and detector
imbalance. Keep the existing PCA/VAE fidelity and cost comparison as a compact
secondary result or appendix. Record the finite background precision.

The summary jobs must report data availability and numerical failures before any
conditional ROC. `studies/burst_confirmation_summary.py` generates the result
bundle and a result note; the final manuscript narrative follows those results.
Manuscript drafting is authorized after the experiments have been assessed, not
as a way to pre-commit to a positive result.

## Explicitly off the critical path

- cWB comparisons, all-sky searches, search FAR calibration and external-search
  trigger generation.
- New VAE architectures, frequency-domain training, flows, coefficient-mixture
  priors, or the previously proposed four-way CCSN/glitch model campaign.
- A full BayesWave ROC. The already launched pilot may supply a few reconstruction
  examples if usable. Do not expand it, make its convergence the paper's finish
  criterion, or claim its different priors/band define identical evidence.
- A new catalogue/family-generalization campaign. Restrict the scientific scope
  honestly instead of promising performance for all CCSNe and all glitches.

BayesWave waveform agreement is illustrative and cannot certify evidence
accuracy. Injections provide waveform truth; real blips do not. Use coherent
reconstructions for signals and glitch reconstructions for glitches. Keep a
short optional reconstruction appendix if the pilot is usable without further
method development.

## Stop rules and honest outcomes

Finish after one frozen confirmation cohort and its bounded numerical gate.
Repair concrete correctness/acquisition defects if necessary, but do not add a
new model search because a curve is disappointing. Report missing cases rather
than silently replacing them. If the reference gate fails, diagnose that failure
before expansion; never keep changing seeds until a desired score appears.

Availability amendment: group 54 (L1_937) was absent from both the mirror and
GWOSC and remains an unavailable population member. Before computing replacement
scores, `reference_protocol.json` selects group 59, the next existing cohort
member with the same host/SNR and declared host-window availability, for the
numerical gate only. The cohort and its hash are unchanged. Preserve both failed
acquisition logs and the original reference selection.

If confirmation supports the provisional message, write a focused evidence-ratio
benchmark for the specified source family. If the gain shrinks, or a simpler
statistic performs similarly, report that limit and its computational implication.
If evidence accuracy cannot be demonstrated, the paper cannot claim reliable
ranking. We cannot guarantee publishability merely by completing more runs.

Related work: https://arxiv.org/abs/1511.08752 (BayesWave burst discrimination),
https://arxiv.org/abs/1410.3835 (BayesWave), https://arxiv.org/abs/1709.00955
(SMEE), https://arxiv.org/abs/1803.09783 (BCR).
