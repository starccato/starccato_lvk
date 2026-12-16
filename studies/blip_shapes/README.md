# Blip shapes on a common whitened target

Does a nonlinear model learn more Blip morphology if we remove the low-rank
projection that defines its training target? A rank-eight target may favor an
eight-component linear model by construction. Compare **direct** with **white8**
to change that projection without also changing waveform domain. Use PCA5 as a
latent-dimension control for VAE5 and PCA8 as a wider linear baseline.

Motivation: Merritt et al., [Transient glitch mitigation in Advanced LIGO data
with *glitschen*](https://doi.org/10.1103/PhysRevD.104.102004), Phys. Rev. D 104,
102004 (2021), [arXiv:2108.12044](https://arxiv.org/abs/2108.12044). The paper
models glitch populations using probabilistic PCA in the **frequency domain**,
including a noise model. Here we fit ordinary PCA by SVD and a VAE to short
**time-domain** waveforms. FFTs handle conditioning and comparison, not latent
inference. This is neither a reproduction nor a port of *glitschen*.

## Offline quick start

Run from `studies/blip_shapes`. Use a separate Python 3.12 environment; this
study does not import the LVK package or change its dependencies. The following
standalone package versions passed the synthetic test and saved-model replay:

```sh
run=$(mktemp -d)
python3.12 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install starccato-jax==0.4.0 jax==0.6.2 flax==0.10.6 \
    numpy==2.3.5 h5py==3.16.0 matplotlib==3.11.2
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true MPLBACKEND=Agg
python test_study.py -v
python -c 'import numpy as np, sys; from test_study import fixture; np.savez(sys.argv[1], **vars(fixture()))' "$run/sample.npz"
python study.py fit --inputs "$run/sample.npz" --workspace "$run/direct" --epochs 2
python study.py score --inputs "$run/sample.npz" --models "$run/direct"
```

The fixture has 32 training and 16 validation pulses. Two epochs exercise the
interface, not convergence. Each `fit` requires a **new** directory. Keep all
outputs private and outside the checkout: they include signed samples, groups,
model weights, training plots and metadata. Use `score` to read existing fits;
it never trains, repairs or appends. Score output is aggregate JSON on stdout.
The original candidate environment used a development build labeled 0.5.0;
the public package above is a standalone replay option, not a claim of
identical retraining across library builds or hardware.

## Data boundary

Supply one NPZ with these keys (no pickled arrays). Put training events first,
then validation. Do not supply signed copies or projected targets.

| Key | Contents |
| --- | --- |
| `cores` | Float64 `(events, 512)` noisy whitened cores, positive peak at index 256, 4096 Hz |
| `psd` | Float64 `(events, 8193)` one-sided likelihood PSD on the four-second rFFT grid, 0.25 Hz spacing; positive finite in-band, `+inf` elsewhere including notches; retain >1800 bins within 300–800 Hz |
| `groups` | Unique nonempty Unicode labels, one per physical event, in row order |
| `n_train` | Scalar integer count before augmentation; at least 32 for fitting |

Alternatively use `--inputs "$split" --checks "$checks"` on a completed
snapshot. The JSON has `train` and `val` lists. Each row gives `part`,
`event_id`, `era`, `ifo`, `row` and `check` (SHA-256 of the check JSON).
`{era}_{ifo}_{row}.json` must match the event, report `status: pass` and give
`core_sha256` for the same-stem NPZ containing `core` and `psd`. The original
model bindings also require the exact split file digest. These files are
**not** distributed. Only read trusted, finished snapshots.

The upstream bridge is the caller's responsibility: select and vet catalog
events, exclude protected data and overlapping signal/PSD windows across
detectors, fix groups before training, and apply quality cuts. For the study
convention, estimate a PSD from 64 s off source ending 0.5 s before analysis,
demean and taper the 4 s strain segment, mask the band and lines, then use
`irfft(dt * rfft(windowed_strain) / sqrt(psd / (4 * df)))`. Align at the
absolute peak within ±250 ms, cut 512 samples and flip the whole core if needed.
This code starts **after** those steps. It checks array shape, polarity, mask,
group uniqueness and available bindings, not catalog labels, acquisition,
physical independence, strain quality or the original exclusion history.

## Fitting and replay

```sh
for arm in direct white8 rank8 rank24; do
    python study.py fit --inputs "$sample" --workspace "$out/$arm" --arm "$arm"
done
python study.py score --inputs "$sample" --models "$out/direct" "$out/white8" \
    "$out/rank8" "$out/rank24" > "$out/report.json"
python curves.py "$small/report.json" "$out/report.json" \
    --cohort 'Shared validation' --output "$out/curve.png"
```

Set `sample` to a prepared NPZ, `out` to a fresh location and `small` to
another run with fewer training events but the **same ordered validation**.
The plot checks target and PSD digests and a single training seed. Check group
identity and nested training membership separately before interpreting a curve.
For an archived comparison add `--reference "$scores"` to `score` to check
ordered `event_ids` and every `{arm}_{model}_mse` vector in a reference NPZ
(absolute tolerance 1e-10). This option expects rendered white scores, **not**
native strain or projected-target scores.

- `direct`: train directly on the whitened cores. `white8`: first project onto
  the top eight centered, training-only white components. `rank8` and `rank24`:
  project in white space, color with the event PSD and crop back to 512 samples.
- Divide by a training-only scalar, then center and standardize each row to
  unit RMS. The scalar cancels. Add adjacent opposite polarities **within**
  partitions. PCA5, PCA8 and VAE5 share the same arrays. A scoped loader
  override prevents the trainer from shuffling signs across partitions.
- PCA uses the training mean and singular vectors scaled by sample standard
  deviation. VAE5 uses a normalized decoder, `--seed 0`, batch size 64,
  `--epochs 1000` and trainer early stopping (patience 200). Replay checks
  artifact and partition hashes and the checkpoint's native validation loss.
- Feed unprojected noisy inputs in each model's own domain. Compare least-squares
  PCA coefficients with VAE posterior-mean encoding. Pad predictions to 4 s,
  remask white outputs or whiten strain outputs with the same event PSD, crop
  and standardize. Score against the standardized **original white** core.
  Average signs within each event before averaging events. Positive VAE5 minus
  PCA8 MSE favors PCA8.

## Interpretation

This is a **development shape diagnostic**, not evidence, detection efficiency
or an ROC. Noisy targets reward fitting noise. Validation selects checkpoints;
signs are not independent samples. Loud-only validation says little about weak
events or other observing periods. Training composition can change with size.
The strain controls also incur coloring, masking and cropping losses; their
gap does not isolate projection. Normalization removes physical amplitude.
The crop is not a lossless inverse or an inference adapter. A future strain
bridge needs a test-detector PSD, full-length tails, a single analysis taper,
time shifts, explicit amplitude/prior conventions and independent calibration.
No model is registered, promoted or passed to a production launcher here.
