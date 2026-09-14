"""Prior-free shape fits in the actual likelihood band, at fixed/free time.

This separates training/reconstruction objective mismatch from decoder capacity.
It is not evidence or a certified global maximum of the VAE objective.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from starccato_jax.data import TrainValData
from starccato_jax.waveforms import get_model
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data
from weighted_surrogate_models import WeightedLinear
from starccato_jax.vae import StarccatoVAE
import argparse
from evidence_comparison_models import sha

parser = argparse.ArgumentParser(); parser.add_argument('--objective', choices=['time', 'weighted'], required=True)
args = parser.parse_args()
root = Path('out_weighted_surrogate_comparison')
selection = json.loads((root/'selection.json').read_text())[args.objective]
out = root / ('shape_' + args.objective); out.mkdir(exist_ok=True)
vae = StarccatoVAE(selection['path']); val = np.asarray(TrainValData.load(source='ccsne', seed=0).val)
pcas = {f'pca{rank}': WeightedLinear(root/f'pca_{args.objective}{rank}.npz') for rank in [5, 8]}
rows = []; rng = np.random.default_rng(991001)
model_path = Path(vae.model_dir) / 'model.h5'
plan = {'events': ['H1_409', 'L1_781', 'L1_315'], 'model_sha256': sha(model_path),
        'source_sha256': sha(Path(__file__)), 'objective': 'prior-free noise-weighted overlap with complete noiseless injected shape; optimize latent and optional +/-10ms time, free signed amplitude',
        'starts': 'encoder of +/-target, zero, seeded random; free-time additionally -9,-5,+5,+9ms encoder starts',
        'pca': 'unconstrained mean+basis span; fixed time or 0.25ms grid; no Gaussian-prior penalty',
        'scope': 'examined development diagnostic cases; newly trained candidates, no evidence inference', 'objective': args.objective}
(out / 'weighted_shape_plan.json').write_text(json.dumps(plan, indent=2))
for event in plan['events']:
    m = json.loads((Path('out_frozen_paired_coherence/data') / event / 'manifest.json').read_text())
    x = val[m['injection']['validation_index']]
    prep = prepare_multi_detector_data(['H1', 'L1'], bundle_paths=m['bundles']['noise'], flow=300, fmax=800, roll_off=.4)
    n = len(prep.window); start = n // 2 - 256
    frequency = np.fft.rfftfreq(n, 1 / 4096); weight = np.zeros_like(frequency)
    for det in prep.detectors:
        f = float(det.antenna_pattern(m['sky']['ra'], m['sky']['dec'], m['sky']['psi'], prep.gmst)['p'])
        weight += f ** 2 / np.asarray(prep.detector_data[det.name].psd_likelihood)
    keep = weight > 0; weight = weight[keep]; weight /= weight.mean()
    def spectrum(core):
        return np.fft.rfft(np.pad(core, (start, n - start - 512)))[keep]
    target = spectrum(x); dd = float(np.vdot(target * weight, target).real)
    f_j, w_j, target_j = jnp.asarray(frequency[keep]), jnp.asarray(weight), jnp.asarray(target)
    def loss(parameters):
        core = vae.generate(parameters[:-1][None, :])[0]
        h = jnp.fft.rfft(jnp.pad(core, (start, n - start - 512)))[keep]
        h = h * jnp.exp(-2j * jnp.pi * f_j * parameters[-1] * .001)
        dot = jnp.real(jnp.vdot(h * w_j, target_j))
        norm = jnp.real(jnp.vdot(h * w_j, h))
        return 1 - dot ** 2 / jnp.maximum(norm * dd, 1e-30)
    objective = jax.jit(jax.value_and_grad(loss))
    z0 = np.asarray(vae.encode_mean(jnp.asarray(x)[None, :]))[0]
    zm = np.asarray(vae.encode_mean(jnp.asarray(-x)[None, :]))[0]
    for free_time in [False, True]:
        starts = [np.r_[z, 0.] for z in [z0, zm, np.zeros(vae.latent_dim), rng.normal(size=vae.latent_dim)]]
        if free_time:
            starts += [np.r_[z0, t] for t in [-9, -5, 5, 9]]
        best = None; trials = []
        for initial in starts:
            def scipy_objective(parameters):
                v, g = objective(jnp.asarray(parameters))
                return float(v), np.asarray(g, dtype=float)
            fit = minimize(scipy_objective, initial, jac=True, method='L-BFGS-B',
                           bounds=[(None, None)] * vae.latent_dim + [(-10, 10) if free_time else (0, 0)],
                           options={'maxiter': 250, 'ftol': 1e-11, 'gtol': 1e-7, 'maxls': 35})
            initial_loss = scipy_objective(initial)[0]
            solution = fit.x if fit.fun <= initial_loss else initial
            value = min(float(fit.fun), initial_loss)
            trials.append({'loss': value, 'success': bool(fit.success), 'iterations': int(fit.nit)})
            if best is None or value < best[0]:
                best = (value, solution, bool(fit.success))
        rows.append({'event': event, 'model': 'vae5', 'free_time': free_time,
                     'fitting_factor': float(np.sqrt(max(0, 1 - best[0]))), 'time_ms': float(best[1][-1]),
                     'latent_norm': float(np.linalg.norm(best[1][:-1])), 'optimizer_best_success': best[2], 'trials': json.dumps(trials)})
        for name, model in pcas.items():
            h = np.column_stack([spectrum(c) for c in np.column_stack([model.mean, model.basis]).T])
            bestpc = (-np.inf, 0.)
            for shift in np.linspace(-10, 10, 81) if free_time else [0.]:
                shifted = h * np.exp(-2j * np.pi * frequency[keep] * shift * .001)[:, None]
                a = np.vstack([shifted.real * np.sqrt(weight)[:, None], shifted.imag * np.sqrt(weight)[:, None]])
                b = np.r_[target.real * np.sqrt(weight), target.imag * np.sqrt(weight)]
                residual = b - a @ np.linalg.lstsq(a, b, rcond=1e-10)[0]
                ff = float(np.sqrt(max(0, 1 - np.dot(residual, residual) / dd)))
                if ff > bestpc[0]:
                    bestpc = (ff, shift)
            rows.append({'event': event, 'model': name, 'free_time': free_time, 'fitting_factor': bestpc[0],
                         'time_ms': bestpc[1], 'latent_norm': None, 'optimizer_best_success': True, 'trials': None})
    pd.DataFrame(rows).to_csv(out / 'noise_weighted_shapes.csv', index=False)
    print('DONE', event, flush=True)
    jax.clear_caches()
print(pd.DataFrame(rows).drop(columns='trials').to_string(index=False))
