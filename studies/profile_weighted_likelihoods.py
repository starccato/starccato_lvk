"""Warm scalar/batched density evaluation; not an end-to-end sampler speedup."""
import json,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import evidence_comparison_models as em
from weighted_surrogate_models import WeightedLinear
from weighted_vae_ranking import SignedVAE,build
from starccato_jax.vae import StarccatoVAE
from starccato_lvk.analysis import jim_likelihood as jl
ROOT=Path('out_weighted_surrogate_comparison')
selection=json.loads((ROOT/'selection.json').read_text())
case='L1_781_inj_ccsn'
manifest=Path('out_frozen_paired_coherence/data/L1_781/manifest.json').resolve()
em.CASES[case]=(str(manifest.parent.relative_to(em.WORKSPACE)),'inj_ccsn')
original=em.am.prepare_multi_detector_data
em.am.prepare_multi_detector_data=lambda *a,**kw:original(*a,**{**kw,'roll_off':.4})
rows=[]
for objective in ['time','weighted']:
 for family in ['pca','vae']:
  start=time.perf_counter()
  if family=='pca':
   model=WeightedLinear(ROOT/f'pca_{objective}8.npz')
   like,wf,fixed,kw,_=em.setup(case,'signal',model)
   target,names,*_=em.linear_model(like,wf,fixed,kw)
   posterior=next((ROOT/f'ranking_{objective}').glob(case+'_signal_905000*.npz'))
  else:
   model=StarccatoVAE(selection[objective]['path'])
   target,names,_=build(case,'signal',model,{},32)
   posterior=ROOT/f'vae_ranking_{objective}'/f'{case}_signal_930000.npz'
  fn=jl.build_log_density_fn(target,{})
  setup_seconds=time.perf_counter()-start
  with np.load(posterior) as a:samples={n:jnp.asarray(a[n][:128]) for n in names}
  for size in [1,128]:
   inputs={n:s[:size] for n,s in samples.items()}
   evaluate=jax.jit(jax.vmap(fn))
   start=time.perf_counter();evaluate(inputs).block_until_ready();compile_seconds=time.perf_counter()-start
   elapsed=[]
   for _ in range(12):
    start=time.perf_counter();evaluate(inputs).block_until_ready();elapsed.append(time.perf_counter()-start)
   rows.append({'family':family,'objective':objective,'batch_size':size,'setup_seconds':setup_seconds,
                'compile_plus_first_seconds':compile_seconds,'median_warm_microseconds_per_evaluation':1e6*np.median(elapsed)/size,
                'scope':'CPU, other local NS jobs active; blocked timings; batch throughput is not achieved end-to-end speedup'})
  jax.clear_caches()
(ROOT/'likelihood_profile.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
