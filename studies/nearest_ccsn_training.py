"""H1 morphology diagnostic for the saved H1_1173 PCA reconstruction.

Run from starccato_lvk with uv run python studies/nearest_ccsn_training.py.
Ranks actual model-training rows, not PCA reconstructions of those rows.
This is a match to the pointwise posterior median, not a network refit or
an inference of simulation parameters. Row IDs are zero-based archive IDs.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from starccato_jax.data import TrainValData
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data
from weighted_surrogate_models import array_hash

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'starccato_lvk/out_burst_confirmation'
OUT = BASE / 'nearest_training'


def main():
    plan = json.loads((ROOT/'starccato_lvk/out_weighted_surrogate_comparison/plan.json').read_text())
    cohort = json.loads((BASE/'cohort.json').read_text())
    original = np.asarray(TrainValData.load(source='ccsne', seed=0).train, dtype=np.float64)
    assert array_hash(original) == plan['original_train_hash']
    train_indices = np.asarray(plan['train_indices'])
    train = original[train_indices]
    assert array_hash(train) == plan['train_hash']
    raw_ids = np.arange(1764)
    np.random.RandomState(0).shuffle(raw_ids)
    raw_ids = raw_ids[train_indices]
    model_path = ROOT / cohort['models']['pca']['path']
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == cohort['models']['pca']['sha256']
    prediction_path = BASE/'figures/burst_posterior_reconstruction.npz'
    with np.load(prediction_path) as a:
        time = a['real_glitch_H1_time_ms']
        band = a['real_glitch_H1_signal']
    prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths={
        d: BASE/f'data/H1_1173/realg/{d}.hdf5' for d in ['H1', 'L1']},
        flow=300., fmax=800., roll_off=cohort['roll_off'])
    d = prep.detector_data['H1']
    np.testing.assert_allclose(time, np.asarray(d.time)*1000)
    psd = np.asarray(d.psd.values)
    n, dt = len(time), float(d.dt)
    freq = np.fft.rfftfreq(n, dt)
    pad_left = (n-train.shape[1])//2
    padded = np.pad(train, ((0,0),(pad_left,n-train.shape[1]-pad_left)))
    padded *= np.asarray(prep.window)
    # Central compact waveforms remain within the flat taper for +/-10 ms.
    assert np.all(np.asarray(prep.window)[pad_left-42:pad_left+512+42] == 1)
    templates = np.fft.rfft(padded, axis=1)/np.sqrt(psd)
    target = band[1]
    target_fd = np.fft.rfft(target)
    norms = np.sum(np.fft.irfft(templates, n=n, axis=1)**2, axis=1)
    target_norm = target @ target
    lags = np.arange(-int(.01/dt), int(.01/dt)+1)
    correlations = np.fft.irfft(target_fd[None,:]*templates.conj(),n=n,axis=1)
    peak = np.argmax(np.abs(correlations[:,lags % n]), axis=1)
    # Refine the sample-grid peak continuously, allowing a signed amplitude.
    records, best_waves = [], []
    for i in range(len(train)):
        cross = target_fd*templates[i].conj()
        def dot(delay):
            return float(2*np.real(np.sum(cross*np.exp(2j*np.pi*freq*delay)))/n)
        centre = lags[peak[i]]*dt
        result = minimize_scalar(lambda s: -dot(s)**2, bounds=(max(-.01,centre-dt),min(.01,centre+dt)), method='bounded', options={'xatol':1e-12})
        delay = float(result.x)
        product = dot(delay)
        amplitude = product/norms[i]
        match = abs(product)/np.sqrt(norms[i]*target_norm)
        records.append(dict(training_index=int(train_indices[i]), archive_row=int(raw_ids[i]), match=float(match), shift_ms=delay*1000, residual_power_fraction=float(1-match**2)))
        best_waves.append((delay,amplitude))
    order = np.argsort([-r['match'] for r in records])
    OUT.mkdir(exist_ok=True)
    with (OUT/'ranking.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader()
        writer.writerows([records[i] for i in order])
    overlays = []
    for i in order[:3]:
        delay, amplitude = best_waves[i]
        wave = amplitude*np.fft.irfft(templates[i]*np.exp(-2j*np.pi*freq*delay),n=n)
        measured = 1-np.sum((target-wave)**2)/target_norm
        np.testing.assert_allclose(measured,records[i]['match']**2,atol=1e-10)
        overlays.append(wave)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig, axes = plt.subplots(3,1,figsize=(9,8),sharex=True,sharey=True)
    keep = np.abs(time)<=40
    for ax, i, wave in zip(axes,order[:3],overlays):
        ax.fill_between(time[keep],band[0,keep],band[2,keep],color='#0072B2',alpha=.18)
        ax.plot(time[keep],target[keep],color='#0072B2',label='CCSN PCA fit: median and 90% band')
        ax.plot(time[keep],wave[keep],color='#D55E00',ls='--',label='Individual training waveform')
        ax.set_title(f"Archive row {raw_ids[i]}  |  normalized overlap {records[i]['match']:.4f}",loc='left')
        ax.set_ylabel('Whitened strain')
    axes[0].legend(frameon=False,fontsize=10)
    axes[-1].set_xlabel('Time from trigger [ms]')
    axes[-1].set_xlim(-40,40)
    fig.suptitle('Closest supernova training waveforms to the real H1 glitch fit',fontsize=14)
    fig.text(.5,.015,'H1 only; event PSD; 300–800 Hz; signed amplitude and ±10 ms time shift optimized.\nRanking uses the full segment; archive row IDs are zero-based. No simulation parameters inferred.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.065,1,.97))
    for ext in ['png','pdf']: fig.savefig(OUT/f'nearest_training.{ext}',dpi=180)
    plt.close(fig)
    np.savez_compressed(OUT/'overlays.npz',time_ms=time,posterior_band=band,nearest_whitened=overlays,nearest_raw_standardized=train[order[:3]],archive_rows=raw_ids[order[:3]])
    report = dict(event='H1_1173',model=str(model_path),training_rows=len(train),top_three=[records[i] for i in order[:3]],
        method='Full-segment normalized H1 overlap with pointwise posterior median; fixed event PSD and 300-800 Hz mask; maximize signed amplitude and continuous time shift within +/-10 ms. No time stretching.',
        limitations='Morphology diagnostic only, not a network likelihood or posterior parameter attribution. Pointwise median need not be a model draw. Physical simulation metadata is absent from local aligned archive.',
        training_hash=plan['train_hash'],prediction_sha256=hashlib.sha256(prediction_path.read_bytes()).hexdigest())
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
