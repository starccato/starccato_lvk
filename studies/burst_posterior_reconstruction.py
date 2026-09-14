"""Reconstruct conditional PCA waveform posteriors from the frozen NS runs.

Example selection: first available group in frozen order with target SNR 16,
chosen before viewing posterior reconstructions. No evidence is recomputed.
Saved NS draws describe nuisance parameters; Gaussian PCA coefficients must
be drawn conditionally, rather than fixed at zero or redrawn from their prior.
"""
import json
from pathlib import Path
import hashlib
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import evidence_comparison_models as em
from weighted_surrogate_models import WeightedLinear
from run_frozen_coherence import SavedLinear
from starccato_lvk.analysis.post_proc.jim_plots import _whiten

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'starccato_lvk/out_burst_confirmation'
OUT = DATA/'figures'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    jax.config.update('jax_enable_x64', True)
    plan = read(DATA/'cohort.json')
    event = next(e for e in plan['events'] if e['target_network_snr'] == 16
                 and (DATA/'data'/e['id']/'manifest.json').exists())
    event_dir = DATA/'data'/event['id']
    manifest = read(event_dir/'manifest.json')
    hashes = {}
    for rel, expected in manifest['bundle_sha256'].items():
        hashes[rel] = sha(ROOT/rel)
        assert hashes[rel] == expected
    for kind in ['pca', 'blip']:
        spec = plan['models'][kind]
        assert sha(ROOT/spec['path']) == spec['sha256']
    models = {'signal': WeightedLinear(ROOT/plan['models']['pca']['path']),
              'glitch': SavedLinear(ROOT/plan['models']['blip']['path'])}
    prepare = em.am.prepare_multi_detector_data
    em.am.prepare_multi_detector_data = lambda *a, **kw: prepare(*a, **{**kw, 'roll_off': plan['roll_off']})
    noise = em.am.prepare_multi_detector_data(['H1', 'L1'],
                bundle_paths=em._local_bundles(event_dir, 'noise'), flow=300., fmax=800.)
    rng = np.random.default_rng(2026091417)
    predictions, checks = {}, []
    for category in ['real_glitch', 'inj_ccsn']:
        case = event['id']+'_'+category
        record = read(DATA/'analysis/pca'/f'{case}.json')
        assert record['all_term_checks_passed']
        em.CASES[case] = (str(event_dir.relative_to(ROOT)), category)
        prep = em.am.prepare_multi_detector_data(['H1', 'L1'],
                    bundle_paths=em._local_bundles(event_dir, category), flow=300., fmax=800.)
        for term in ['signal', 'glitch_h1', 'glitch_l1']:
            surrogate = models['signal' if term == 'signal' else 'glitch']
            like, wf, fixed, kwargs, provenance = em.setup(case, term, surrogate)
            np.testing.assert_allclose(kwargs['tc_centre'], record['terms'][term][0]['provenance']['centre'], atol=1e-12)
            target, names, *_, coefficients = em.linear_model(like, wf, fixed, kwargs)
            samples, origins = [], []
            for run in record['terms'][term]:
                path = DATA/'analysis/pca'/f"{case}_{term}_{run['seed']}_{run['nlive']}.npz"
                hashes[str(path.relative_to(ROOT))] = sha(path)
                with np.load(path) as a:
                    ix = rng.choice(len(a[names[0]]), 512, replace=False)
                    samples.append({k: np.asarray(a[k])[ix] for k in names})
                origins.append(dict(seed=run['seed'], nlive=run['nlive'], draws=512))
            samples = {k: jnp.asarray(np.concatenate([s[k] for s in samples])) for k in names}
            projection_error = float(np.max(np.abs(jax.jit(jax.vmap(target.projection_error))({k: s[:32] for k,s in samples.items()}))))
            assert projection_error < .01

            def conditional(s):
                b, c = coefficients(s['t_c'], s.get('psi', 0.))
                inveta = jnp.exp(-jnp.array([s[f'log_eta_{i}'] for i in range(len(like.detectors))]))
                a = jnp.exp(s['log_amp'])
                b = jnp.sum(b*(a*inveta)[:, None], axis=0)
                c = jnp.sum(c*(a*a*inveta)[:, None, None], axis=0)
                k = jnp.eye(surrogate.latent_dim)+c[1:, 1:]
                v = b[1:]-c[1:, 0]
                return jnp.linalg.solve(k, v), jnp.linalg.cholesky(k), b, c

            means, chol, bs, cs = map(np.asarray, jax.jit(jax.vmap(conditional))(samples))
            # L L^T = precision; L^{-T} epsilon has covariance precision^{-1}.
            z = means+np.linalg.solve(chol.swapaxes(-1, -2), rng.normal(size=means.shape)[..., None])[..., 0]
            params = {**samples, **{f'z_{i}': jnp.asarray(z[:, i]) for i in range(z.shape[1])}}
            freq = jnp.asarray(like.frequencies)
            df = float(freq[1]-freq[0])
            direct_error = []
            # Independently compare the conditional quadratic to direct waveform
            # likelihood ratios, including amplitude, response, time and PSD scales.
            for j in range(8):
                s = {**fixed, **{k: v[j] for k,v in params.items()}, 'gmst': like.gmst}
                full = np.r_[1., z[j]]
                quadratic = float(bs[j]@full-.5*full@cs[j]@full)
                direct = 0.
                sky = wf(freq, s)
                for i, (det, band) in enumerate(zip(like.detectors, like.bands)):
                    h = np.asarray(band.response(det, sky, s))
                    d, psd = np.asarray(band.fd_data), np.asarray(band.psd)
                    direct += 4*df*np.real(np.sum((np.conj(d)*h-.5*np.conj(h)*h)/psd))/np.exp(float(s[f'log_eta_{i}']))
                direct_error.append(abs(quadratic-direct))
            assert max(direct_error) < .01
            for det in like.detectors:
                d = prep.detector_data[det.name]
                n, dt = len(d.time), float(d.dt)
                psd = np.asarray(d.psd.values)
                # Fixed off-source PSD whitening for every draw, with unit
                # variance for ideal band-limited noise in this FFT convention.
                scale = 2*np.sqrt(np.isfinite(psd).sum())/n
                def predict(s):
                    p = {**fixed, **s, 'gmst': like.gmst}
                    h = det.fd_response(freq, wf(freq, p), p)
                    return jnp.fft.irfft(h/jnp.sqrt(jnp.asarray(psd)/(4*df)), n=n)/scale
                waves = np.asarray(jax.jit(jax.vmap(predict))(params))
                band = np.percentile(waves, [5, 50, 95], axis=0)
                key = category+'_'+det.name
                entry = predictions.setdefault(key, {})
                entry[term.split('_')[0]] = band
                entry['time_ms'] = np.asarray(d.time)*1000
                entry['data'] = _whiten(np.asarray(d.windowed_strain), psd, dt)/scale
                dd = 4*df*np.sum(np.abs(np.fft.rfft(np.asarray(d.windowed_strain))*dt)**2/psd)
                np.testing.assert_allclose(np.mean(entry['data']**2), dd/(2*np.isfinite(psd).sum()), rtol=1e-12)
                if category == 'inj_ccsn':
                    nd = noise.detector_data[det.name]
                    np.testing.assert_array_equal(psd, np.asarray(nd.psd.values))
                    np.testing.assert_array_equal(d.time, nd.time)
                    truth = np.asarray(d.windowed_strain)-np.asarray(nd.windowed_strain)
                    entry['truth'] = _whiten(truth, psd, dt)/scale
            checks.append(dict(case=case, term=term, posterior_sources=origins,
                               projection_error=projection_error, conditional_direct_error=max(direct_error)))
            print('RECONSTRUCTED', case, term, checks[-1], flush=True)
            jax.clear_caches()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'burst_posterior_reconstruction.npz',
                        **{f'{k}_{s}': v for k,d in predictions.items() for s,v in d.items()})
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.grid':False, 'pdf.fonttype':42})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True)
    for row, cat in enumerate(['real_glitch', 'inj_ccsn']):
        for col, detector in enumerate(['H1', 'L1']):
            ax = axes[row, col]; p = predictions[cat+'_'+detector]
            t = p['time_ms']; keep = np.abs(t) <= 40
            ax.plot(t[keep], p['data'][keep], color='.7', lw=.65, label='Detector data')
            for k,color,label in [('signal','#0072B2','Coherent CCSN model'),('glitch','#D55E00','Independent blip model')]:
                lo,med,hi = p[k][:,keep]
                ax.fill_between(t[keep],lo,hi,color=color,alpha=.2,lw=0)
                ax.plot(t[keep],med,color=color,lw=1.2,label=label)
            if 'truth' in p:
                ax.plot(t[keep],p['truth'][keep],color='.15',lw=.9,ls='--',label='Injected waveform')
            ax.set_xlim(-40,40)
            if row == 0: ax.set_title(detector)
            if col == 0: ax.set_ylabel(('Real H1 blip' if row == 0 else 'CCSN injection, SNR 16')+'\nWhitened strain')
            if row == 1: ax.set_xlabel('Time from trigger [ms]')
    fig.legend(*axes[1,0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5,-.04))
    fig.tight_layout(rect=(0,.04,1,1))
    for ext in ['pdf','png']: fig.savefig(OUT/f'burst_posterior_reconstruction.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    report = dict(event=event, selection='First available SNR-16 group in frozen cohort order, chosen before viewing reconstructions.',
                  meaning='Pointwise 90% conditional waveform credible bands; nuisance draws pooled equally across two valid NS seeds, with conditional Gaussian coefficient draws. No future detector noise added.',
                  whitening='Fixed event off-source PSD, same finite-bin mask as likelihood; unit theoretical band-limited noise variance. No per-draw alignment or normalization.',
                  checks=checks, source_sha256=hashes, generator_sha256=sha(Path(__file__)))
    (OUT/'posterior_reconstruction_audit.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
