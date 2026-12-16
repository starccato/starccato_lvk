# Building the science pages

Run from the repository root. The site uses checked-in SVGs and CSVs and
needs only Sphinx and Furo.

```sh
uv run --no-project --python 3.12 --with-requirements docs/science/requirements.txt \
  sphinx-build -W -b html docs/science docs/science/_build/html
```

## Figure sources

The optional renderers require the local research archives and their Python
environment. Raw strain, model checkpoints, posterior samples and study
adapters are outside the published site. Neither renderer trains a model
or runs a sampler.

* `figures.py` uses `out_development_dimensions_20261023_r1` and
  `out_faithful_pca_vae` for CCSNe. It checks 16 median MSEs against
  `reconstruction_grid.csv` using the 194 evidence-validation waveforms,
  separate from the 177 checkpoint-validation waveforms.
* The [Blip sweep](../../../studies/blip_shapes/direct_20261216_r1/REPORT.md)
  produces `out_blip_direct_20261216_r1/results`. Run it first to regenerate
  the Blip panels. The 150 validation events also guide checkpoint selection.
  MSE averages both signs per event. Correlations use one positive-peak
  waveform per event.
* Both pair tables give signed Pearson correlations between columns of
  VAE encoder means or least-squares PCA scores, indexed from one.
  Summary CSVs include mean and maximum absolute correlations for each fit.
  Gallery draws use size 4, VAE seed 0 and NumPy RNG 42.
* `posterior.py` uses `out_three_case_jaxns_20261102_r1` and the original
  adapters in `studies/three_case_jaxns_20261102` and
  `studies/wgd_inference_20261012`. It checks geometry, injection and
  posterior hashes and the target fingerprints before plotting. Each
  model uses two 512-live-point fits with 2,048 weighted resamples each.
  Amplitudes are drawn conditionally. Latent correlations use all original
  posterior samples weighted by normalized JAXNS weights within each run,
  giving each run equal weight before computing the pooled covariance. The corners use observable summaries
  because catalogue injections have no known VAE or PCA coordinates.
  The waveform bands exclude new noise. These fixed-geometry examples
  do not validate evidence or population coverage.
* The ROC SVGs and paired bootstrap intervals come from the 95-group
  comparison in commit `120b78b`. Those fits use PCA8 or VAE5 for both
  populations, independently of the reconstruction grid and injection plots.

```sh
uv run --no-sync python docs/science/tools/figures.py
PYTHONPATH=../../wdm/wdm_transform/src uv run --no-sync python docs/science/tools/posterior.py
```

## Catalogue counts

Use the four [Gravity Spy release files](https://zenodo.org/records/5649212)
with the published MD5 checksums. Count rows before filtering or removing
duplicate events. Only the exact Blip label contributes to the Blip count.

```sh
uv run --no-sync python - <<'PY'
from pathlib import Path
import pandas as pd
for path in sorted(Path("src/starccato_lvk/acquisition/io/data").glob("[HL]1_O3[ab].csv")):
    label = pd.read_csv(path, usecols=["ml_label"]).ml_label
    print(path.stem, len(label), (label == "Blip").sum(), (label == "No_Glitch").sum())
PY
```
