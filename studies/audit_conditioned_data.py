"""Input-only buffered high-pass diagnostic on identical saved data."""
import json
from pathlib import Path
import numpy as np
from conditioned_data import conditioned_prepare, inband_filter_error, filtered_chunk
from starccato_lvk.analysis.multidet_data_prep import whitened_band_power

rows = []; injection_checks = []
for cohort in ['out_frozen_coherence', 'out_frozen_paired_coherence']:
    for path in sorted((Path(cohort) / 'data').glob('*/manifest.json')):
        m = json.loads(path.read_text())
        for taper in [.01, .4, .8]:
            prep = conditioned_prepare(['H1', 'L1'], bundle_paths=m['bundles']['noise'], flow=300, fmax=800, roll_off=taper)
            for detector, data in prep.detector_data.items():
                power = whitened_band_power(data)
                rows.append({'event': path.parent.name, 'detector': detector, 'roll_off': taper,
                             **power, 'window_corrected_mean': power['mean'] / float(np.mean(np.asarray(data.data.window) ** 2))})
        for detector in ['H1', 'L1']:
            import h5py
            with h5py.File(m['bundles']['noise'][detector]) as noise, h5py.File(m['bundles']['inj_ccsn'][detector]) as inj:
                expected = inj['strain/values'][:] - noise['strain/values'][:]
            actual = filtered_chunk(m['bundles']['inj_ccsn'][detector]) - filtered_chunk(m['bundles']['noise'][detector])
            frequency = np.fft.rfftfreq(len(actual), 1 / 4096)
            band = (frequency >= 300) & (frequency <= 800)
            h, hp = np.fft.rfft(expected)[band], np.fft.rfft(actual)[band]
            error = float(np.linalg.norm(hp - h) / np.linalg.norm(h))
            assert error < 1e-6
            injection_checks.append({'event': path.parent.name, 'detector': detector, 'relative_band_error': error})
Path('out_auto_rounds/conditioned_data_audit.json').write_text(json.dumps({'rows': rows, 'injection_checks': injection_checks,
    'maximum_theoretical_inband_filter_amplitude_error': inband_filter_error()}, indent=2))
for taper in [.01, .4, .8]:
    values = [r['window_corrected_mean'] for r in rows if r['roll_off'] == taper]
    print(taper, min(values), max(values))
print('All injected signals preserved in band; max relative error', max(r['relative_band_error'] for r in injection_checks))
