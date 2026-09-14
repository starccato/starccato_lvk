"""Matched input-only taper audit; retains original frozen inference unchanged."""
import json
from pathlib import Path
import numpy as np
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data, whitened_band_power

root = Path(__file__).resolve().parents[1]
rows = []
for cohort in ['out_frozen_coherence', 'out_frozen_paired_coherence']:
    for path in sorted((root / cohort / 'data').glob('*/manifest.json')):
        manifest = json.loads(path.read_text())
        for taper in [.01, .1, .2, .4]:
            prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths=manifest['bundles']['noise'],
                                               flow=300, fmax=800, roll_off=taper)
            for name, data in prep.detector_data.items():
                psd = np.asarray(data.psd_likelihood)
                weight = np.zeros_like(psd)
                good = np.asarray(data.band_mask) & np.isfinite(psd) & (psd > 0)
                weight[good] = 1 / np.sqrt(psd[good])
                white = np.fft.irfft(np.fft.rfft(data.windowed_strain) * weight, n=len(data.time))
                power = whitened_band_power(data)
                window_power = float(np.mean(np.asarray(data.data.window) ** 2))
                rows.append({'event': path.parent.name, 'detector': name, 'roll_off': taper,
                             **power, 'window_mean_square': window_power,
                             'window_corrected_mean': power['mean'] / window_power,
                             'edge_power_fraction': float(np.sum(white[abs(data.time) > 1.5] ** 2) / np.sum(white ** 2))})
(root / 'out_frozen_paired_coherence/taper_audit.json').write_text(json.dumps(rows, indent=2))
for r in rows:
    if (r['event'], r['detector']) in [('L1_1122', 'L1'), ('L1_315', 'H1')]:
        print(r)
