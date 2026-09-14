"""Plot retained timing/background caveats without adjusting the frozen cases."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data

root = Path(__file__).resolve().parents[1]
out = root / 'out_frozen_paired_coherence'
cases = [('out_frozen_coherence', 'L1_791', 'real_glitch'),
         ('out_frozen_paired_coherence', 'L1_1122', 'noise'),
         ('out_frozen_paired_coherence', 'L1_315', 'noise')]
plt.rcdefaults()
plt.rcParams.update({'font.size': 9})
fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout='constrained')
rows = []
for row, (cohort, event, category) in enumerate(cases):
    manifest = json.loads((root / cohort / 'data' / event / 'manifest.json').read_text())
    prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths=manifest['bundles'][category], flow=300, fmax=800)
    for detector, color in [('H1', '#be493e'), ('L1', '#1678a3')]:
        data = prep.detector_data[detector]
        psd = np.asarray(data.psd_likelihood)
        good = np.asarray(data.band_mask) & np.isfinite(psd) & (psd > 0)
        weight = np.zeros_like(psd)
        weight[good] = 1 / np.sqrt(psd[good])
        white = np.fft.irfft(np.fft.rfft(data.windowed_strain) * weight, n=len(data.time))
        central = abs(data.time) < 1.5
        scale = np.median(abs(white[central] - np.median(white[central]))) / .67448975
        white /= scale
        indices = np.arange(len(data.time))
        peak = indices[np.argmax(abs(white[indices]))]
        rows.append({'event': event, 'category': category, 'detector': detector,
                     'peak_time_seconds': float(data.time[peak]), 'robust_scaled_peak': float(abs(white[peak]))})
        for column in [0, 1]:
            axes[row, column].plot(data.time, white, color=color, lw=.55, alpha=.8, label=detector)
    for column, limit in enumerate([2., .15]):
        ax = axes[row, column]
        ax.set_xlim(-limit, limit)
        if column == 1:
            # Local scaling exposes whether the excess is inside the arrival window.
            lines = ax.get_lines()
            extent = max(np.max(abs(line.get_ydata()[abs(line.get_xdata()) < limit])) for line in lines)
            ax.set_ylim(-extent * 1.1, extent * 1.1)
        ax.axvspan(-.01, .01, color='.5', alpha=.18)
        ax.set_title(f'{event}: {"real blip" if category == "real_glitch" else "off-trigger background"}')
        ax.set_xlabel('Time from catalogue / offset centre (s)')
        ax.set_ylabel('Whitened strain / robust scale')
        ax.spines[['top', 'right']].set_visible(False)
axes[0, 0].legend(loc='upper right')
fig.savefig(out / 'input_caveats.png', dpi=160)
fig.savefig(out / 'input_caveats.pdf')
(out / 'input_caveat_peaks.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
