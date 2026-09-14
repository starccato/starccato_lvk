"""Early-component signal power in each actual detector PSD and analysis band."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ccsn_tail_models import early_gate
from starccato_jax.data import TrainValData
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data

val = np.asarray(TrainValData.load(source='ccsne', seed=0).val)
saved = np.load('out_surrogate_fidelity/validation_reconstructions.npz')
np.testing.assert_allclose(saved['ccsne_truth'], val, atol=3e-7)
rows = []
for cohort in ['out_frozen_coherence', 'out_frozen_paired_coherence']:
    for path in sorted((Path(cohort) / 'data').glob('*/manifest.json')):
        m = json.loads(path.read_text()); x = val[m['injection']['validation_index']]
        prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths=m['bundles']['noise'], flow=300, fmax=800, roll_off=.4)
        n = len(prep.window); weight = np.zeros(n // 2 + 1)
        for detector in prep.detectors:
            fplus = float(detector.antenna_pattern(m['sky']['ra'], m['sky']['dec'], m['sky']['psi'], prep.gmst)['p'])
            psd = np.asarray(prep.detector_data[detector.name].psd_likelihood)
            weight += fplus ** 2 / psd
        signals = []
        for core in [x, x * early_gate()]:
            padded = np.zeros(n); padded[n // 2 - 256:n // 2 + 256] = core
            signals.append(np.fft.rfft(padded))
        full, early = signals
        fullnorm = np.sum(abs(full) ** 2 * weight)
        earlynorm = np.sum(abs(early) ** 2 * weight)
        overlap = float(abs(np.vdot(early * weight, full).real) / np.sqrt(fullnorm * earlynorm))
        ratio = float(earlynorm / fullnorm)
        fidelity = {}
        for method in ['vae_encoder', 'vae_refit', 'pca8']:
            core = saved['ccsne_' + method][m['injection']['validation_index']]
            padded = np.zeros(n); padded[n // 2 - 256:n // 2 + 256] = core
            predicted = np.fft.rfft(padded)
            fidelity[method + '_overlap_at_true_time'] = float(abs(np.vdot(predicted * weight, full).real) /
                np.sqrt(fullnorm * np.sum(abs(predicted) ** 2 * weight)))
        rows.append({'event': path.parent.name, 'validation_index': m['injection']['validation_index'],
                     'full_network_snr': m['snr']['inj_ccsn'], 'early_squared_snr_ratio': ratio,
                     'early_component_snr': float(m['snr']['inj_ccsn'] * np.sqrt(ratio)),
                     'early_full_noise_weighted_overlap': overlap,
                     **fidelity,
                     'scope': 'Full injection unchanged; ratio uses actual detector PSDs/masks/antenna weights; components have cross terms'})
pd.DataFrame(rows).to_csv('out_auto_rounds/tail_injected_snr.csv', index=False)
print(pd.DataFrame(rows).drop(columns='scope').to_string(index=False))
