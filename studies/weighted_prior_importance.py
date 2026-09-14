"""Prior-importance diagnostic against the same VAE targets; never replaces NS."""
import json,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import logsumexp
from starccato_jax.vae import StarccatoVAE
from starccato_lvk.analysis import jim_likelihood as jl
import evidence_comparison_models as em
from weighted_vae_ranking import SignedVAE,build
root=Path('out_weighted_surrogate_comparison')
selection=json.loads((root/'selection.json').read_text())
plan={'method':'plain Monte Carlo from exact normalized latent/time/polarization prior; amplitude/noise scales integrated as in NS target',
      'batches':4,'draws_per_batch':8192,'seed':20260913,'chunk':128,
      'screen':'ESS >= 5% of total draws; max normalized weight < 0.01; four logZ batch range < max(0.1, 5 estimated logZ SE)',
      'scope':'diagnostic compared with separately running NS; no estimator substitutes in ranking tables; finite-sample screens do not exclude missed rare modes'}
(root/'prior_importance_plan.json').write_text(json.dumps(plan,indent=2))
original=em.am.prepare_multi_detector_data
em.am.prepare_multi_detector_data=lambda *a,**kw:original(*a,**{**kw,'roll_off':.4})
manifest=Path('out_frozen_paired_coherence/data/L1_781/manifest.json').resolve()
rows=[]
for objective in ['time','weighted']:
 model=StarccatoVAE(selection[objective]['path'])
 for ci,category in enumerate(['noise','inj_ccsn','real_glitch']):
  case='L1_781_'+category
  em.CASES[case]=(str(manifest.parent.relative_to(em.WORKSPACE)),category)
  like,_,fixed,kw,_=em.setup(case,'signal',SignedVAE(model))
  shifts={d.name:kw['tc_centre']+float(d.delay_from_geocenter(fixed['ra'],fixed['dec'],like.gmst)) for d in like.detectors}
  for ti,term in enumerate(['signal','independent_ccsn_h1','independent_ccsn_l1']):
   start=time.perf_counter()
   target,names,provenance=build(case,term,model,shifts,32)
   logdensity=jl.build_log_density_fn(target,{})
   z_names=[n for n in names if n.startswith('z_')]
   def logweight(s):
    prior=-.5*sum(s[k]**2 for k in z_names)-.5*len(z_names)*jnp.log(2*jnp.pi)+jnp.log(50.)
    if 'psi' in names:prior=prior-jnp.log(jnp.pi)
    return logdensity(s)-prior
   evaluate=jax.jit(jax.vmap(logweight))
   centre=kw['tc_centre'] if term=='signal' else shifts[term[-2:].upper()]
   rng=np.random.default_rng(plan['seed']+ci*100+ti)
   weights=[];batches=[]
   setup_seconds=time.perf_counter()-start;start_eval=time.perf_counter()
   for batch in range(4):
    p={name:rng.normal(size=8192) for name in z_names}
    p['t_c']=rng.uniform(centre-.01,centre+.01,8192)
    if 'psi' in names:p['psi']=rng.uniform(0,np.pi,8192)
    w=np.concatenate([np.asarray(evaluate({k:jnp.asarray(v[i:i+128]) for k,v in p.items()})) for i in range(0,8192,128)])
    assert np.isfinite(w).all()
    weights.append(w);batches.append(float(logsumexp(w)-np.log(len(w))))
   w=np.concatenate(weights);norm=logsumexp(w)
   ess=float(np.exp(2*norm-logsumexp(2*w)));maxweight=float(np.exp(w.max()-norm))
   se=float(np.sqrt(max(0,1/ess-1/len(w))*len(w)/(len(w)-1)))
   row={'objective':objective,'case':case,'term':term,'logZ':float(norm-np.log(len(w))),
        'ess':ess,'max_normalized_weight':maxweight,'estimated_logZ_se':se,'batch_logZ':batches,
        'screen_passed':bool(ess>=.05*len(w) and maxweight<.01 and np.ptp(batches)<max(.1,5*se)),
        'setup_seconds':setup_seconds,'evaluation_including_compile_seconds':time.perf_counter()-start_eval,'provenance':provenance}
   rows.append(row);(root/'prior_importance_results.json').write_text(json.dumps(rows,indent=2))
   print('DONE',objective,case,term,row['logZ'],ess,row['screen_passed'],flush=True)
   jax.clear_caches()
(root/'prior_importance_complete.json').write_text(json.dumps({'terms':len(rows)}))
