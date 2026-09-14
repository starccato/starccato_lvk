"""Checkpointed PCA/VAE lnBCR calculation for one frozen ROC case."""
import argparse
import json
import time
from pathlib import Path
import importlib.metadata

import numpy as np
import jax
import jax.numpy as jnp
from starccato_jax.vae import StarccatoVAE
from starccato_lvk.analysis import jim_likelihood as jl
import evidence_comparison_models as em
import run_frozen_coherence as runner
from weighted_surrogate_models import WeightedLinear
from weighted_vae_ranking import SignedVAE, build
from evidence_comparison import run_ns
from coherence_morphology_check import TERMS, scores
from roc_campaign import ROOT, OUT, freeze, sha, save


def vae_term(case, term, model, shifts, seed, nlive, slices, out):
    start = time.perf_counter()
    target, names, provenance = build(case,term,model,shifts,32)
    direct, _, _ = build(case,term,model,shifts,0)
    fastfn, directfn = jl.build_log_density_fn(target,{}), jl.build_log_density_fn(direct,{})
    diag, samples = run_ns(target,seed,nlive,slices)
    audit = {k:jnp.asarray(samples[k][:32]) for k in names}
    delta = float(np.max(np.abs(np.asarray(jax.jit(jax.vmap(fastfn))(audit)-jax.jit(jax.vmap(directfn))(audit)))))
    np.savez(out/f'{case}_{term}_{seed}_{nlive}.npz',**samples)
    return dict(logZ=diag['logZ'],error=diag['logZ_err'],diagnostics=diag,
        projection_max_error=delta,valid=bool(diag['converged'] and delta < .01),
        seed=seed,nlive=nlive,slices=slices,seconds_including_audit=time.perf_counter()-start,provenance=provenance)


def run(index, kind, *, base_nlive=500, base_slices=10, analysis_directory=None, seed_offset=0):
    plan = freeze(); ei, ci = divmod(index,3)
    e = plan['events'][ei]; category = plan['classes'][ci]; case = e['id']+'_'+category
    manifest = OUT/'data'/e['id']/'manifest.json'
    m = json.loads(manifest.read_text())
    assert m['cohort_sha256'] == sha(OUT/'cohort.json')
    for p,h in m['bundle_sha256'].items():
        assert sha(ROOT/p) == h, p
    for spec in plan['models'].values():
        assert sha(ROOT/spec['path']) == spec['sha256']
    em.CASES[case] = (str(manifest.parent.relative_to(ROOT)),category)
    original = em.am.prepare_multi_detector_data
    em.am.prepare_multi_detector_data = lambda *a,**kw: original(*a,**{**kw,'roll_off':plan['roll_off']})
    out = (Path(analysis_directory) if analysis_directory is not None else OUT/'analysis')/kind
    out.mkdir(parents=True,exist_ok=True); runner.OUT = out
    models = dict(ccsne=WeightedLinear(ROOT/plan['models']['pca']['path']),
                  blip=runner.SavedLinear(ROOT/plan['models']['blip']['path']))
    vae = StarccatoVAE(str((ROOT/plan['models']['vae']['path']).parent)) if kind == 'vae' else None
    ccsn = SignedVAE(vae) if vae else models['ccsne']
    like,_,fixed,kw,_ = em.setup(case,'signal',ccsn)
    shifts = {d.name:kw['tc_centre']+float(d.delay_from_geocenter(fixed['ra'],fixed['dec'],like.gmst)) for d in like.detectors}
    path = out/f'{case}.json'
    row = json.loads(path.read_text()) if path.exists() else dict(case=case,event=e,category=category,
        model=kind,cohort_sha256=sha(OUT/'cohort.json'),manifest_sha256=sha(manifest),terms={},original_terms={},
        versions={p:importlib.metadata.version(p) for p in ['jax','jaxlib','jaxns','numpyro','numpy','scipy']})
    assert row['manifest_sha256'] == sha(manifest)
    for ti,term in enumerate(TERMS):
        if term in row['terms']:
            continue
        if kind == 'vae' and term.startswith('glitch_'):
            previous = json.loads((OUT/'analysis/pca'/f'{case}.json').read_text())
            assert previous['manifest_sha256'] == row['manifest_sha256']
            row['terms'][term] = previous['terms'][term]
            row.setdefault('reused_common_terms',[]).append(term)
            save(path,row)
            continue
        base = 2000000+index*1000+ti*10+(10000000 if kind == 'vae' else 0)+seed_offset
        pairs = []
        for level,(nlive,slices) in enumerate([(base_nlive,base_slices),(2*base_nlive,2*base_slices)]):
            pair = []
            for repeat in range(2):
                seed = base+repeat+level*1000000
                checkpoint = out/f'{case}_{term}_{seed}_{nlive}.json'
                if checkpoint.exists():
                    r = json.loads(checkpoint.read_text())
                else:
                    print('START',kind,case,term,seed,nlive,flush=True)
                    try:
                        r = (vae_term(case,term,vae,shifts,seed,nlive,slices,out) if vae else
                             runner.run_term(case,term,models,shifts,seed,nlive,slices))
                    except Exception as exc:
                        r = dict(valid=False,error_message=repr(exc),seed=seed,nlive=nlive,slices=slices)
                    save(checkpoint,r)
                    print('DONE',kind,case,term,{k:r[k] for k in ['logZ','valid','error_message'] if k in r},flush=True)
                pair.append(r)
            pairs.append(pair)
            if runner.pair_ok(pair):
                break
            print('FAILED_PAIR',kind,case,term,nlive,flush=True)
        row['original_terms'][term] = pairs[0]
        row['terms'][term] = pairs[-1]
        save(path,row); jax.clear_caches()
    row['all_term_checks_passed'] = bool(all(runner.pair_ok(row['terms'][t]) for t in TERMS))
    row['complete'] = True
    if all('logZ' in r for t in TERMS for r in row['terms'][t]):
        row['score_repeats'] = [scores({t:row['terms'][t][i] for t in TERMS}) for i in [0,1]]
        row['extended_lnBCR'] = float(np.mean([r['extended_lnBCR'] for r in row['score_repeats']]))
    save(path,row)
    print('CASE',case,kind,row.get('extended_lnBCR'),row['all_term_checks_passed'],flush=True)
    # A failed scientific gate is a completed diagnostic, not a successful ranking.
    return row['all_term_checks_passed']


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--model',choices=['pca','vae'],required=True)
    a=p.parse_args()
    run(a.index,a.model)
