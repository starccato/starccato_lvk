"""Bounded paired VAE objective experiment; no shipped model changes."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState
from starccato_jax.data import TrainValData
from starccato_jax.vae.core.model import VAE
from starccato_jax.vae.core.io import save_model
from starccato_jax.vae.core.data_containers import TrainValMetrics
from starccato_jax.vae.config import Config
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data
from weighted_surrogate_models import array_hash, weighted_pca

OUT = Path('out_weighted_surrogate_comparison')


def make_metric(train):
    weights, sources = [], []
    for event in ['H1_409', 'L1_781', 'L1_315']:
        path = Path('out_frozen_paired_coherence/data') / event / 'manifest.json'
        manifest = json.loads(path.read_text())
        prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths=manifest['bundles']['noise'], flow=300, fmax=800, roll_off=.4)
        n = len(prep.window); freq = np.fft.rfftfreq(n, 1 / 4096)
        for det in prep.detectors:
            psd = np.asarray(prep.detector_data[det.name].psd_likelihood)
            inv = np.where(np.isfinite(psd), 1 / psd, 0.)
            inv = gaussian_filter1d(inv, 16 / (freq[1] - freq[0]))
            inv[(freq < 300) | (freq > 800)] = 0
            weights.append(inv / inv.max())
        sources.append({'manifest': str(path), 'bundles': manifest['bundles']['noise']})
    weight = np.mean(weights, axis=0)
    keep = weight > 0
    # A waveform translated within the flat central window has the same Gram matrix.
    h = np.fft.rfft(np.eye(512), n=n, axis=0)[keep]
    gram = np.real(h.conj().T @ (weight[keep, None] * h))
    gram /= np.mean(np.einsum('ni,ij,nj->n', train, gram, train))
    metric = .1 * np.eye(512) / 512 + .9 * gram
    return metric, gram, freq, weight, sources


def main():
    p = argparse.ArgumentParser(); p.add_argument('--epochs', type=int, default=300)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    data = TrainValData.load(source='ccsne', seed=0)
    original = np.asarray(data.train, dtype=np.float64)
    ix = np.random.default_rng(20260913).permutation(len(original))
    nval = len(original) // 5
    dev, train = original[ix[:nval]], original[ix[nval:]]
    metric, band, frequency, weight, sources = make_metric(train)
    plan = {'epochs': args.epochs, 'seeds': [0, 1], 'objectives': ['time', 'weighted'],
            'architecture': 'fresh VAE5, existing architecture, normalized decoder; identical paired initializations',
            'training_rows': len(train), 'development_rows': len(dev), 'evaluation_rows': len(data.val),
            'split_seed': 20260913, 'train_indices': ix[nval:].tolist(), 'development_indices': ix[:nval].tolist(),
            'original_train_hash': array_hash(original), 'train_hash': array_hash(train), 'dev_hash': array_hash(dev),
            'evaluation_hash': array_hash(np.asarray(data.val)), 'metric_hash': array_hash(metric),
            'objective': 'weighted = 0.1 time MSE + 0.9 band error normalized by mean training band power; 16Hz Gaussian smoothing of normalized inverse PSDs',
            'noise_weight_sources': sources, 'capacity_nats': 12, 'capacity_warmup_epochs': 150,
            'selection': 'checkpoint and seed minimize internal development weighted error for both objectives; evaluation rows and event rankings never select candidates',
            'scope': 'development cohort already examined in earlier studies; 353 rows historically used to select shipped VAE, not a pristine final test',
            'ranking_gate': 'weighted PCA8 versus matched time PCA8 on the same nine cases; VAE must improve median and 90th percentile held-out weighted error against paired time objective before expensive nonlinear evidence follow-up',
            'production_validated': False}
    if (OUT / 'plan.json').exists():
        assert json.loads((OUT / 'plan.json').read_text()) == plan
    else:
        (OUT / 'plan.json').write_text(json.dumps(plan, indent=2))
    np.savez(OUT / 'metric.npz', metric=metric, band=band, frequency=frequency, weight=weight)
    for objective, matrix in [('time', np.eye(512)/512), ('weighted', metric)]:
        for rank in [5, 8]:
            mean, basis = weighted_pca(train, matrix, rank)
            np.savez(OUT / f'pca_{objective}{rank}.npz', mean=mean, basis=basis)
    # Float32 training; all later inference/evidence calculations use existing float64 environment.
    trainj, devj = jnp.asarray(train, dtype=jnp.float32), jnp.asarray(dev, dtype=jnp.float32)
    root = jnp.asarray(np.linalg.cholesky(metric), dtype=jnp.float32)
    model = VAE(5, data_dim=512, normalize_decoder_output=True)
    results = []
    for seed in [0, 1]:
        for objective in ['time', 'weighted']:
            target = OUT / f'vae_{objective}_seed{seed}'
            if (target / 'result.json').exists():
                results.append(json.loads((target / 'result.json').read_text())); continue
            target.mkdir(exist_ok=True)
            rng = jax.random.PRNGKey(seed)
            params = model.init(rng, trainj[:1], rng, True)['params']
            steps = int(np.ceil(len(train) / 64))
            schedule = optax.cosine_decay_schedule(3e-4, args.epochs * steps, alpha=.1)
            state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.chain(optax.clip_by_global_norm(1.), optax.adam(schedule)))
            def loss(params, x, key, capacity):
                rec, mu, logvar = model.apply({'params': params}, x, key, False, rngs={'dropout': key})
                residual = rec - x
                recon = jnp.mean(jnp.sum((residual @ root)**2, axis=1)) if objective == 'weighted' else jnp.mean(residual**2)
                kl = jnp.mean(-.5 * jnp.sum(1 + logvar - mu**2 - jnp.exp(logvar), axis=1))
                return recon + 5 * jnp.maximum(kl - capacity, 0)
            @jax.jit
            def step(state, x, key, capacity):
                value, grad = jax.value_and_grad(loss)(state.params, x, key, capacity)
                return state.apply_gradients(grads=grad), value
            @jax.jit
            def validation(params):
                rec, mu, logvar = model.apply({'params': params}, devj, method=model.reconstruct_from_mean)
                residual = rec - devj
                return jnp.mean(jnp.sum((residual @ root)**2, axis=1)), jnp.mean(residual**2), jnp.mean(-.5*jnp.sum(1+logvar-mu**2-jnp.exp(logvar),axis=1))
            best = np.inf; best_params = None; history = []; start = time.perf_counter()
            for epoch in range(args.epochs):
                rng, shuffle = jax.random.split(rng)
                permutation = np.asarray(jax.random.permutation(shuffle, len(train)))
                for batch_indices in np.array_split(permutation, steps):
                    rng, use = jax.random.split(rng)
                    state, value = step(state, trainj[batch_indices], use, min(12., 12.*epoch/149))
                weighted, mse, kl = map(float, validation(state.params))
                history.append({'epoch': epoch+1, 'dev_weighted_error': weighted, 'dev_mse': mse, 'dev_kl': kl})
                if weighted < best:
                    best = weighted; best_params = state.params; best_epoch = epoch+1
                if (epoch+1) % 25 == 0:
                    pd.DataFrame(history).to_csv(target / 'history.csv', index=False)
                    print('TRAIN', objective, seed, epoch+1, weighted, mse, kl, flush=True)
            config = Config(epochs=args.epochs, seed=seed, latent_dim=5, capacity_warmup_epochs=150)
            save_model(state.replace(params=best_params), config, TrainValMetrics.for_epochs(0), str(target),
                       artifact_metadata={'study_plan': str((OUT/'plan.json').resolve()), 'objective': objective,
                                          'train_hash': plan['train_hash'], 'dev_hash': plan['dev_hash'], 'metric_hash': plan['metric_hash'],
                                          'best_epoch': best_epoch, 'fresh_training': True})
            result = {'objective': objective, 'seed': seed, 'path': str(target.resolve()), 'best_epoch': best_epoch,
                      'dev_weighted_error': best, 'seconds': time.perf_counter()-start}
            (target / 'result.json').write_text(json.dumps(result, indent=2)); results.append(result)
            (OUT / 'training_results.json').write_text(json.dumps(results, indent=2))
            print('DONE', result, flush=True)
            jax.clear_caches()
    selection = {obj: min([r for r in results if r['objective'] == obj], key=lambda r:r['dev_weighted_error']) for obj in ['time','weighted']}
    (OUT / 'selection.json').write_text(json.dumps(selection, indent=2))
    print('COMPLETE', selection, flush=True)


if __name__ == '__main__':
    main()
