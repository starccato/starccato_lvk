"""Locate the short-taper excess in frequency, using identical PSDs and strain."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data

plt.rcdefaults(); plt.rcParams.update({'font.size': 10})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
rows = []
for ax, (event, detector) in zip(axes, [('L1_1122', 'L1'), ('L1_781', 'H1'), ('L1_315', 'H1')]):
    m = json.loads((Path('out_frozen_paired_coherence/data') / event / 'manifest.json').read_text())
    for taper in [.01, .4, .8]:
        prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths=m['bundles']['noise'], flow=300, fmax=800, roll_off=taper)
        data = prep.detector_data[detector]
        power = 2 * abs(data.data_fd_likelihood) ** 2 * data.df / data.psd_likelihood
        correction = np.mean(np.asarray(data.data.window) ** 2)
        rows.append({'event': event, 'detector': detector, 'taper': taper,
                     'power_fraction_450_550Hz': float(power[(data.frequency >= 450) & (data.frequency < 550)].sum() / power.sum()),
                     'largest_bin_frequency': float(data.frequency[np.argmax(power)]),
                     'largest_bin_power': float(power.max())})
        edges = np.arange(300, 801, 5)
        binned = [np.mean(power[(data.frequency >= a) & (data.frequency < b) & data.band_mask]) / correction
                  for a, b in zip(edges[:-1], edges[1:])]
        ax.plot((edges[:-1] + edges[1:]) / 2, binned, label=f'{taper:g} s')
    ax.set(xlabel='Frequency (Hz)', ylabel='Mean band power / window power', yscale='log', title=f'{event}, {detector}')
    ax.axhline(1, color='.5', ls=':', lw=1)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(title='Taper', fontsize=8)
fig.savefig('out_auto_rounds/taper_spectrum.png', dpi=170)
fig.savefig('out_auto_rounds/taper_spectrum.pdf')
Path('out_auto_rounds/taper_spectrum.json').write_text(json.dumps(rows, indent=2))
