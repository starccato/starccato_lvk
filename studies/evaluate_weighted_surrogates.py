"""Frozen post-training fidelity comparisons; no selection on these rows."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import jax.numpy as jnp
from starccato_jax.data import TrainValData
from starccato_jax.vae import StarccatoVAE
from starccato_jax.waveforms import get_model
from weighted_surrogate_models import WeightedLinear

OUT = Path('out_weighted_surrogate_comparison')
selection = json.loads((OUT/'selection.json').read_text())
plan = json.loads((OUT/'plan.json').read_text())
x = np.asarray(TrainValData.load(source='ccsne',seed=0).val,dtype=float)
with np.load(OUT/'metric.npz') as a: metric, band = a['metric'], a['band']
models = {'vae_shipped': get_model('ccsne')}
for obj in ['time','weighted']:
    for seed in [0,1]: models[f'vae_{obj}_seed{seed}'] = StarccatoVAE(str(OUT/f'vae_{obj}_seed{seed}'))
    for rank in [5,8]: models[f'pca_{obj}{rank}'] = WeightedLinear(OUT/f'pca_{obj}{rank}.npz')
rows=[]
for name, model in models.items():
    if name.startswith('vae'):
        z = np.asarray(model.encode_mean(jnp.asarray(x)))
        rec = np.asarray(model.generate(jnp.asarray(z)))
        norms = np.linalg.norm(z,axis=1)
    else:
        fitmetric = np.eye(512)/512 if '_time' in name else metric
        coefficients = (x-model.mean)@fitmetric@model.basis@np.linalg.inv(model.basis.T@fitmetric@model.basis)
        rec = model.mean+coefficients@model.basis.T
        norms = np.linalg.norm(coefficients,axis=1)
    residual=x-rec
    weighted=np.einsum('ni,ij,nj->n',residual,metric,residual)
    xx=np.einsum('ni,ij,nj->n',x,band,x)
    hh=np.einsum('ni,ij,nj->n',rec,band,rec)
    xh=np.einsum('ni,ij,nj->n',x,band,rec)
    ff=np.abs(xh)/np.sqrt(np.maximum(xx*hh,1e-30))
    for i in range(len(x)):
        rows.append({'model':name,'validation_index':i,'weighted_error':weighted[i], 'mse':np.mean(residual[i]**2),
                     'band_fitting_factor':ff[i],'encoder_or_pca_coefficient_norm':norms[i]})
frame=pd.DataFrame(rows);frame.to_csv(OUT/'fidelity.csv',index=False)
summary={}
for name,g in frame.groupby('model',sort=False):
    summary[name]={'mean_weighted_error':float(g.weighted_error.mean()),'median_weighted_error':float(g.weighted_error.median()),
                   'p90_weighted_error':float(g.weighted_error.quantile(.9)), 'mean_mse':float(g.mse.mean()),
                   'median_band_ff':float(g.band_fitting_factor.median()), 'p10_band_ff':float(g.band_fitting_factor.quantile(.1))}
a=summary[f"vae_time_seed{selection['time']['seed']}"]
b=summary[f"vae_weighted_seed{selection['weighted']['seed']}"]
gate={'selected_time_seed':selection['time']['seed'],'selected_weighted_seed':selection['weighted']['seed'],
      'passes_fidelity_screen': bool(b['median_weighted_error']<a['median_weighted_error'] and b['p90_weighted_error']<a['p90_weighted_error']),
      'scope':'screen for further integration testing only; does not validate evidence or final ranking generalization'}
(OUT/'fidelity_summary.json').write_text(json.dumps({'models':summary,'gate':gate},indent=2))
print(pd.DataFrame(summary).T.to_string());print(gate)
