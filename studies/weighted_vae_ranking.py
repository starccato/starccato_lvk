"""Bounded nonlinear VAE evidence screen and ranking, retaining failed repeats."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from starccato_jax.vae import StarccatoVAE
import evidence_comparison_models as em
from evidence_comparison import run_ns
from run_frozen_coherence import pair_ok
from coherence_morphology_check import TERMS, scores
from starccato_lvk.analysis import jim_likelihood as jl

ROOT = Path('out_weighted_surrogate_comparison')


class SignedVAE:
    def __init__(self, model, sign=1):
        self.base = model; self.sign = sign; self.latent_dim = model.latent_dim
        self.metadata = {'family':'ccsne','path':str(Path(model.model_dir)/'model.h5'),
                         'sha256':em.sha(Path(model.model_dir)/'model.h5'),'sign':sign,
                         'prior':'standard Gaussian latent, normalized decoder; independent hypothesis includes equal +/- polarity mixture'}
    def generate(self, *args, **kwargs):
        return self.sign * self.base.generate(*args, **kwargs)


def combine_polarities(positive, negative, names, loc, scale, uniform):
    """Combine normalized joint densities once; both components share priors."""
    pos = jl.build_log_density_fn(positive,{})
    neg = jl.build_log_density_fn(negative,{})
    def model():
        s = {}; prior = 0.
        for name, l, sc, u in zip(names, loc, scale, uniform):
            distribution = dist.Uniform(l,l+sc) if u else dist.Normal(l,sc)
            s[name] = numpyro.sample(name, distribution)
            prior = prior + distribution.log_prob(s[name])
        # Nested density evaluations must not expose their sample sites to
        # the enclosing NumPyro trace.
        with numpyro.handlers.block():
            joint = jnp.logaddexp(pos(s),neg(s))-jnp.log(2.)
        numpyro.factor('polarity_marginal_likelihood',joint-prior)
    return model


def build(case, term, model, shifts, oversample):
    independent = term.startswith('independent')
    base = 'glitch_'+term[-2:] if independent else term
    like, wf, fixed, kw, provenance = em.setup(case,base,SignedVAE(model))
    if independent: kw['tc_centre'] = shifts[term[-2:].upper()]
    positive,names,loc,scale,uniform = em.vae_model(like,wf,fixed,kw)
    if oversample != 32:
        positive,_,_ = jl._build_numpyro_model(like,wf.latent_names,1.,5.,fixed,continuous_oversample=oversample,**kw)
    if independent:
        like2,wf2,_,_,_ = em.setup(case,base,SignedVAE(model,-1))
        negative,_,_ = jl._build_numpyro_model(like2,wf2.latent_names,1.,5.,fixed,continuous_oversample=oversample,**kw)
        positive = combine_polarities(positive,negative,names,loc,scale,uniform)
    return positive,names,provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--objective',choices=['time','weighted'],required=True)
    parser.add_argument('--screen-only',action='store_true')
    args = parser.parse_args()
    selection=json.loads((ROOT/'selection.json').read_text())[args.objective]
    model=StarccatoVAE(selection['path'])
    screen=ROOT/f'vae_ranking_{args.objective}'
    out=screen if args.screen_only else ROOT/f'vae_ranking_{args.objective}_full'
    out.mkdir(exist_ok=True)
    original_prepare=em.am.prepare_multi_detector_data
    em.am.prepare_multi_detector_data=lambda *a,**kw:original_prepare(*a,**{**kw,'roll_off':.4})
    manifest=Path('out_frozen_paired_coherence/data/L1_781/manifest.json').resolve()
    config={'objective':args.objective,'model':SignedVAE(model).metadata,'manifest_sha256':em.sha(manifest),
            'categories':['inj_ccsn','real_glitch','noise'],'roll_off':.4,'dlogz':.1,'nlive':500,'slices':10,'repeats':2,
            'weights':{'noise':.5,'blip':.25,'independent_ccsn':.25},
            'gate':'first test paired signal integral on hard injection; stop if selected repeat/projection/dlogZ screen fails; no automatic refinement in this bounded VAE experiment',
            'source_sha256':em.sha(Path(__file__))}
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config
    else:(out/'config.json').write_text(json.dumps(config,indent=2))
    allrows=[]
    for ci,category in enumerate(config['categories']):
        case='L1_781_'+category
        em.CASES[case]=(str(manifest.parent.relative_to(em.WORKSPACE)),category)
        like,_,fixed,kw,_=em.setup(case,'signal',SignedVAE(model))
        shifts={d.name:kw['tc_centre']+float(d.delay_from_geocenter(fixed['ra'],fixed['dec'],like.gmst)) for d in like.detectors}
        path=out/f'{case}.json'
        row=json.loads(path.read_text()) if path.exists() else {'case':case,'category':category,'manifest_sha256':em.sha(manifest),'terms':{}}
        terms=['signal'] if args.screen_only else TERMS
        for ti,term in enumerate(terms):
            if term in row['terms']:continue
            if not args.screen_only and ci == 0 and term == 'signal':
                previous_config=json.loads((screen/'config.json').read_text())
                for key in ['model','manifest_sha256','roll_off','dlogz','nlive','slices','weights']:
                    assert previous_config[key] == config[key]
                previous=json.loads((screen/f'{case}.json').read_text())
                if not pair_ok(previous['terms']['signal']):
                    (out/'stopped.json').write_text(json.dumps({'case':case,'term':term,'reason':'initial paired signal screen failed'}))
                    return
                row['terms'][term]=[{**r,'reused_from':str(screen/f'{case}.json')} for r in previous['terms']['signal']]
                path.write_text(json.dumps(row,indent=2));continue
            if term.startswith('glitch_'):
                previous=json.loads((Path('out_auto_rounds/full_taper04')/f'{case}.json').read_text())
                assert previous['manifest_sha256']==config['manifest_sha256'] and pair_ok(previous['terms'][term])
                row['terms'][term]=previous['terms'][term]
                path.write_text(json.dumps(row,indent=2));continue
            target,names,provenance=build(case,term,model,shifts,32)
            direct,_,_=build(case,term,model,shifts,0)
            fastfn=jl.build_log_density_fn(target,{});directfn=jl.build_log_density_fn(direct,{})
            pair=[]
            for repeat in [0,1]:
                seed=930000+ci*1000+ti*100+repeat
                print('START',case,term,args.objective,seed,flush=True)
                start=time.perf_counter()
                diag,samples=run_ns(target,seed,500,10)
                audit={k:jnp.asarray(samples[k][:32]) for k in names}
                delta=float(np.max(np.abs(np.asarray(jax.jit(jax.vmap(fastfn))(audit)-jax.jit(jax.vmap(directfn))(audit)))))
                result={'logZ':diag['logZ'],'error':diag['logZ_err'],'diagnostics':diag,'projection_max_error':delta,
                        'valid':bool(diag['converged'] and delta<.01),'seed':seed,'seconds_including_audit':time.perf_counter()-start,
                        'provenance':provenance}
                np.savez(out/f'{case}_{term}_{seed}.npz',**samples)
                pair.append(result)
                (out/f'{case}_{term}_partial.json').write_text(json.dumps(pair,indent=2))
                print('DONE',case,term,{k:result[k] for k in ['logZ','error','valid','seconds_including_audit']},flush=True)
            row['terms'][term]=pair;path.write_text(json.dumps(row,indent=2))
            jax.clear_caches()
            if not pair_ok(pair):
                (out/'stopped.json').write_text(json.dumps({'case':case,'term':term,'reason':'failed paired evidence screen; no validated ranking for this case'},indent=2))
                print('STOP_FAILED_SCREEN',case,term,flush=True);return
        if args.screen_only:
            (out/'screen_complete.json').write_text(json.dumps({'passed':bool(pair_ok(row['terms']['signal']))}));return
        row['all_term_checks_passed']=all(pair_ok(row['terms'][t]) for t in TERMS)
        row['extended_lnBCR']=float(np.mean([scores({t:row['terms'][t][i] for t in TERMS})['extended_lnBCR'] for i in [0,1]]))
        path.write_text(json.dumps(row,indent=2));allrows.append(row)
        print('CASE',case,row['extended_lnBCR'],flush=True)
    (out/'complete.json').write_text(json.dumps({'cases':len(allrows),'all_checks_passed':all(r['all_term_checks_passed'] for r in allrows)}))


if __name__=='__main__':main()
