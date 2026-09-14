"""Isolated component timings; fusion means costs are not additive."""
import json,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import evidence_comparison_models as em
from weighted_vae_ranking import SignedVAE,build
from starccato_jax.vae import StarccatoVAE
from starccato_lvk.analysis import jim_likelihood as jl
root=Path('out_weighted_surrogate_comparison')
selection=json.loads((root/'selection.json').read_text())['weighted']
model=StarccatoVAE(selection['path'])
case='L1_781_inj_ccsn';manifest=Path('out_frozen_paired_coherence/data/L1_781/manifest.json').resolve()
em.CASES[case]=(str(manifest.parent.relative_to(em.WORKSPACE)),'inj_ccsn')
original=em.am.prepare_multi_detector_data
em.am.prepare_multi_detector_data=lambda *a,**kw:original(*a,**{**kw,'roll_off':.4})
like,wf,fixed,kw,_=em.setup(case,'signal',SignedVAE(model))
target,names,*_=em.vae_model(like,wf,fixed,kw)
full=jl.build_log_density_fn(target,{})
n=2*(len(like.frequencies)-1)
coeff=jl._coefficient_fn(like,fixed,np.array([0]),n,float(like.frequencies[1]-like.frequencies[0]),False,True,32)
with np.load(root/'vae_ranking_weighted'/f'{case}_signal_930000.npz') as a:s={k:jnp.asarray(a[k][:128]) for k in names}
z=jnp.stack([s[k] for k in wf.latent_names],axis=1)
functions={'decoder_only':(jax.jit(model.generate),z),
           'decoder_plus_detector_projections':(jax.jit(jax.vmap(coeff)),s),
           'complete_marginalized_density':(jax.jit(jax.vmap(full)),s)}
rows=[]
for name,(fn,x) in functions.items():
 start=time.perf_counter();jax.block_until_ready(fn(x));compile=time.perf_counter()-start
 times=[]
 for i in range(12):
  start=time.perf_counter();jax.block_until_ready(fn(x));times.append(time.perf_counter()-start)
 rows.append({'component':name,'batch_size':128,'warm_microseconds_per_evaluation':1e6*np.median(times)/128,'compile_plus_first_seconds':compile,
              'scope':'isolated timings are not additive; concurrent CPU workloads; no sampler speedup claimed'})
(root/'vae_component_profile.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
