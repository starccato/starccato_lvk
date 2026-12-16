# Latent size for directly whitened O3 Blips

16 December 2026 (NZDT) · `blip_direct_20261216_r1` · 32/32 reconstruction comparisons complete

## Question and protocol

How much does increasing latent size improve reconstruction, and how strongly do
coordinates correlate across events? We use the **direct** arm of the
[Blip shape study](../README.md) throughout. No low-rank projection precedes
training. We extend the saved sweep with sizes 4 and 32 and repeat sizes 8
and 16. We restore the existing models at 2, 3, 5 and 12.

The 1,000 training events comprise 355 O3a and 645 O3b Blips. The 150 loud
O3a validation events comprise 73 H1 and 77 L1 triggers with SNR ≥ 25.
Each event supplies a peak-aligned, directly whitened 512-sample core at
4,096 Hz. We check membership and cores against the event records before
using the prepared arrays. Including both polarities after the split gives
2,000 training rows and 300 validation rows.

At each size, we compare exact PCA from a single training-only SVD with three
capacity VAEs (seeds 0–2). We use least-squares PCA coefficients and VAE
encoder means. Reconstructions pass through the event-specific 300–800 Hz
mask on the four-second grid before cropping and standardization. We average
squared differences against the original noisy target over samples, both
signs, then events. For each latent pair we compute Pearson correlation
across 150 positive-peak encodings, retaining the sign in the pair table.
We average absolute correlations over distinct pairs within each fit.

## Results

| Size | PCA MSE | VAE MSE | PCA mean abs. r | VAE mean abs. r |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.17296 | 0.15134 | 0.03488 | 0.06155 |
| 3 | 0.15268 | 0.15140 | 0.18907 | 0.16022 |
| 4 | 0.14365 | 0.14582 | 0.15422 | 0.26420 |
| 5 | 0.14193 | 0.14475 | 0.13960 | 0.22019 |
| 8 | 0.13647 | 0.14441 | 0.11269 | 0.26409 |
| 12 | 0.13055 | 0.14303 | 0.10590 | 0.28503 |
| 16 | 0.12520 | 0.14428 | 0.09046 | 0.34995 |
| 32 | 0.10629 | 0.14514 | 0.08477 | 0.38070 |

[Per-fit results](../../../docs/science/figures/blip.csv) ·
[Signed pairs](../../../docs/science/figures/blip-pairs.csv) ·
[Validation, identities and cost](validation.csv)

[Reconstruction](../../../docs/science/figures/blip-mse.svg) and
[latent correlations](../../../docs/science/figures/blip-latent.svg) use the same
150 validation events. VAE points show three-seed means and bars show the range.
This range describes training variation only.

VAE has the smaller mean error at 2 and 3 dimensions. PCA wins at all six
larger sizes. VAE error reaches its minimum at 12 while PCA keeps improving
through 32. At size 32 the strongest VAE pair reaches |r| = 0.972 in seed 1.
Some coordinates vary little across these peak-aligned events. The validation
table counts coordinates with standard deviation below 0.1.

## Numerical checks and limitations

All 12 training attempts, 12 checkpoint replays and eight PCA projections
completed. We verified all 24 selected epochs and restored losses. All 18
overlapping VAEs reproduced the archived event errors exactly. For six
overlapping PCA ranks the largest absolute discrepancy was below 4 × 10⁻¹⁵.
An initial signed-matrix check flagged opposite SVD axis signs at rank 8.
Allowing whole-axis flips reconciled the matrices. Absolute correlations
and reconstructions are invariant. We checked all 2,920 pairs against
SciPy and reproduced the tables in a second scoring pass.

The validation set guided checkpoint selection and overrepresents loud events.
The noisy targets reward fitting some noise. Prior draws illustrate morphology
only. Across-event correlations cannot determine within-event posterior
geometry or sampling cost. No inference, evidence or ROC runs were attempted.
Retain exact PCA as a baseline. A claim about sampling efficiency requires
matched injections and convergence and cost measurements.

## Reproduction

Use the [training driver](../dimensions.py) and [scorer](../score_dimensions.py)
with the private input snapshot under `$RUN/input`. They check the dataset,
split and reference sweep hashes. The drivers use Python 3.12, the study
build of starccato-jax 0.5.0, JAX 0.6.2, Flax 0.10.6 and NumPy 2.3.5.
The archived VAE5 configuration fixes all training settings apart from
size, seed and data location. Training used up to 1,000 epochs with batch
size 64 and patience 200. The concurrent refits took 873.3 summed fit-seconds.
Scoring all models took 2.6 s including PCA. Blank time fields denote reused
weights or the shared SVD. Blank archive differences denote new sizes.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MPLBACKEND=Agg
RUN=out_blip_direct_20261216_r1
for seed in 0 1 2; do
  uv run --no-project --python "$RUN/env/bin/python" python studies/blip_shapes/dimensions.py "$RUN" "$seed"
done
uv run --no-project --python "$RUN/env/bin/python" python studies/blip_shapes/score_dimensions.py "$RUN" "$RUN/results"
```
