"""Quantify retained information and representation error before tail ablation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ccsn_tail_models import TailSurrogate, early_gate
from starccato_jax.data import TrainValData

out = Path('out_auto_rounds'); out.mkdir(exist_ok=True)
data = TrainValData.load(source='ccsne', seed=0)
train, val = np.asarray(data.train), np.asarray(data.val)
gate = early_gate()
times = (np.arange(512) - 256) / 4096 * 1000
models = {v: TailSurrogate(v) for v in ['full', 'early', 'split']}
rows = []
freq = np.fft.rfftfreq(512, 1 / 4096)
band = (freq >= 300) & (freq <= 800)
for i, x in enumerate(val):
    spec = np.fft.rfft(x)[band]
    early_spec = np.fft.rfft(x * gate)[band]
    late_spec = np.fft.rfft(x * (1 - gate))[band]
    norm = float(np.vdot(spec, spec).real)
    row = {'validation_index': i, 'peak_time_ms': float(times[np.argmax(abs(x))]),
           'early_td_power_ratio': float(np.sum((x * gate) ** 2) / np.sum(x ** 2)),
           'early_band_norm_ratio': float(np.vdot(early_spec, early_spec).real / norm),
           'late_band_norm_ratio': float(np.vdot(late_spec, late_spec).real / norm),
           'early_full_band_overlap': float(abs(np.vdot(early_spec, spec).real) / np.sqrt(np.vdot(early_spec, early_spec).real * norm))}
    for name, model in models.items():
        # Prior-free span fit includes mean with an unconstrained coefficient.
        design = np.column_stack([model.mean, model.basis])
        spectrum = np.fft.rfft(design, axis=0)[band]
        a = np.vstack([spectrum.real, spectrum.imag])
        b = np.r_[spec.real, spec.imag]
        coefficient = np.linalg.lstsq(a, b, rcond=1e-10)[0]
        residual = b - a @ coefficient
        row[name + '_band_fitting_factor'] = float(np.sqrt(max(0, 1 - np.dot(residual, residual) / norm)))
        z = np.linalg.lstsq(model.basis, x - model.mean, rcond=1e-10)[0]
        pred = model.mean + model.basis @ z
        row[name + '_mse_full'] = float(np.mean((x - pred) ** 2))
        row[name + '_mse_early'] = float(np.sum(((x - pred) * gate) ** 2) / np.sum(gate ** 2))
        row[name + '_mse_late'] = float(np.sum(((x - pred) * (1 - gate)) ** 2) / np.sum((1 - gate) ** 2))
    rows.append(row)
frame = pd.DataFrame(rows); frame.to_csv(out / 'tail_validation.csv', index=False)
summary = {'n_validation': len(val), 'peak_after_15ms': int(np.sum(frame.peak_time_ms > 15)),
           'early_td_power_below_half': int(np.sum(frame.early_td_power_ratio < .5)),
           'median_early_power_ratio': float(frame.early_td_power_ratio.median()),
           'median_band_fitting_factor': {v: float(frame[v + '_band_fitting_factor'].median()) for v in models},
           'mean_mse_full': {v: float(frame[v + '_mse_full'].mean()) for v in models},
           'scope': 'Stored-alignment early/late ablation; flat 300-800 Hz weight, no PSD/time optimization, no physical stochasticity estimate. Gated band norm ratios need not sum to one because of cross terms.',
           'models': {k: v.metadata for k, v in models.items()}}
with np.load('out_surrogate_fidelity/validation_reconstructions.npz') as saved:
    np.testing.assert_allclose(saved['ccsne_truth'], val, atol=3e-7)
    summary['saved_vae_pca_region_mse'] = {}
    for method in ['vae_encoder', 'vae_refit', 'pca5', 'pca8']:
        residual = val - saved['ccsne_' + method]
        summary['saved_vae_pca_region_mse'][method] = {
            region: float(np.mean(np.sum((residual * w) ** 2, axis=1) / np.sum(w ** 2)))
            for region, w in [('early', gate), ('late', 1 - gate)]}
    summary['saved_comparison_scope'] = 'Region audit of previously saved full-waveform fits; no new VAE training or evidence result'
(out / 'tail_summary.json').write_text(json.dumps(summary, indent=2))
plt.rcdefaults(); plt.rcParams.update({'font.size': 10})
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
for i, ax in zip([21, 92, 248, 160], axes.flat):
    ax.plot(times, val[i], label='Full held-out waveform', lw=1)
    ax.plot(times, val[i] * gate, label='Early component', lw=1)
    ax.axvspan(10, 15, color='.5', alpha=.2)
    ax.set(xlim=(-10, 60), xlabel='Time from stored alignment centre (ms)', ylabel='Standardized strain',
           title=f'Validation {i}: early power {frame.iloc[i].early_td_power_ratio:.1%}')
    ax.spines[['top', 'right']].set_visible(False)
axes[0, 0].legend(fontsize=8)
fig.savefig(out / 'ccsn_early_late.png', dpi=170)
fig.savefig(out / 'ccsn_early_late.pdf')
print(json.dumps({k: v for k, v in summary.items() if k != 'models'}, indent=2))
