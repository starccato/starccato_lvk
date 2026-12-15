"""Bounded, isolated evidence pilot. Never writes to source/data folders."""
import argparse
import itertools
from datetime import datetime, timezone
from time import monotonic
import os
import json
from pathlib import Path
import importlib.metadata as md

import jax
import jax.numpy as jnp
import numpy as np

import evidence_comparison_models as em
import roc_rank as rr
import run_frozen_coherence as rf
from roc_campaign import save
from starccato_jax.vae import StarccatoVAE
from weighted_surrogate_models import WeightedLinear
from policy import QUALIFIED, fit_seed, model_pins, package_hashes

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ['STAR_DATA']).resolve()
ASSETS = Path(os.environ['STAR_ASSETS']).resolve()
RUN = Path(os.environ['STAR_RUN']).resolve()
PLAN = Path(os.environ['STAR_DATA']).absolute().parent / 'cohort.json'
INVENTORY = json.loads((RUN/'inventory.json').read_text())
GROUPS = tuple(INVENTORY['groups'])
KINDS = ('pca', 'vae')
COHORT = json.loads(PLAN.read_text())
WEIGHTS = COHORT['weights']
assert WEIGHTS == {'noise': .5, 'blip': .25, 'independent_ccsn': .25}

def group_is_verified(group):
    manifest = DATA / group / 'manifest.json'
    assert em.sha(manifest) == INVENTORY['manifests'][group]
    d = json.loads(manifest.read_text())
    assert d['cohort_sha256'] == em.sha(PLAN)
    for name, checksum in d['bundle_sha256'].items():
        p = DATA / group / Path(*Path(name).parts[-2:])
        assert not (p.parent / p.stem).exists(), 'Alternate bundle directory'
        assert em.sha(p) == checksum, p
    return d

def combine(terms, ccsne, blip):
    return float(np.mean([
        rr.scores({t: terms[ccsne if t == 'signal' or t.startswith('independent') else blip][t][i]
                   for t in rr.TERMS})['extended_lnBCR']
        for i in (0, 1)]))

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--mode', choices=('preflight','first-term','pilot'), required=True)
    cli.add_argument('--case')
    args=cli.parse_args()
    mode=args.mode
    assert args.case in INVENTORY['cases'], args.case
    p = ASSETS / 'priors'
    fixture = INVENTORY['fixture']
    assert em.sha(PLAN) == INVENTORY['cohort_sha256']
    if fixture:
        assert em.sha(PLAN) == QUALIFIED['cohort']
    elif mode != 'preflight':
        from production import checked_groups
        checked_groups(RUN)
    hashes = model_pins(ASSETS, COHORT, fixture)
    pca = {'ccsne': WeightedLinear(p/'ccsne-pca8.npz'), 'blip': rf.SavedLinear(p/'blip-pca8.npz')}
    vae = {family: StarccatoVAE(str(ASSETS/'models'/f'{family}-vae')) for family in ('ccsne', 'blip')}
    original = em.am.prepare_multi_detector_data
    em.am.prepare_multi_detector_data = lambda *a, **k: original(*a, **{**k, 'roll_off':COHORT['roll_off']})
    sources = {Path(m.__file__).name:em.sha(m.__file__) for m in (em,rf,rr,rr.jl)}
    config = dict(priors=hashes,cohort=em.sha(PLAN),groups=list(GROUPS), inventory=em.sha(RUN/'inventory.json'), source_sha256=sources,
                  driver=em.sha(__file__),weights=WEIGHTS,band=COHORT['band'],roll_off=COHORT['roll_off'],
                  versions={p:md.version(p) for p in ('jax','jaxlib','jaxns','numpyro','numpy','scipy','h5py')})
    qualified=QUALIFIED
    assert config['versions']==qualified['versions'], 'Dependency versions differ from Mac qualification; pin versions or requalify Linux in isolation'
    assert config['source_sha256']==qualified['source_sha256'], 'Inference sources differ from qualified campaign'
    if not fixture:
        assert md.version('starccato-jax') == '0.5.0'
        config.update(package=package_hashes(), starccato_jax='0.5.0', scope=COHORT['scope'])
    config_path=RUN/'config.json'
    if config_path.exists():
        assert config == json.loads(config_path.read_text()), 'Frozen run config changed'
    elif mode == 'preflight':
        save(config_path,config)
    else:
        raise RuntimeError('Run serial preflight before launching array')
    for family in pca:
        for label, model in [('pca', pca[family]),('vae',vae[family])]:
            y=np.asarray(model.generate(z=jnp.zeros((1,model.latent_dim))))
            assert np.isfinite(y).all() and y.shape[-1]>16
            print('Loaded',family,label,model.latent_dim,y.shape,flush=True)
    if mode=='preflight':
        for group in GROUPS:
           if not args.case.startswith(group+'_'): continue
           group_is_verified(group)
           for cat in COHORT['classes']:
               case=f'{group}_{cat}'
               em.CASES[case]=(str(DATA/group),cat)
               like,*_=em.setup(case,'signal',pca['ccsne'])
               assert len(like.detectors)==2
        print('All three paired cases passed preflight',flush=True)
        return
    for gi,group in enumerate(GROUPS):
        if not args.case.startswith(group+'_'): continue
        group_is_verified(group)
        for ci,cat in enumerate(COHORT['classes']):
            if mode=='first-term' and (gi or cat!='real_glitch'): continue
            case=f'{group}_{cat}'
            if case != args.case: continue
            em.CASES[case]=(str(DATA/group),cat)
            path=RUN/'results'/f'{case}.json'
            data=json.loads(path.read_text()) if path.exists() else {'case':case,'terms':{kind:{} for kind in KINDS}}
            like,_,fixed,kw,_=em.setup(case,'signal',pca['ccsne'])
            shift={d.name:kw['tc_centre']+float(d.delay_from_geocenter(fixed['ra'],fixed['dec'],like.gmst)) for d in like.detectors}
            for ki,ti in itertools.product(range(2),range(len(rr.TERMS))):
                kind=KINDS[ki]; term=rr.TERMS[ti]
                if mode=='first-term' and not (kind=='vae' and term=='glitch_h1'): continue
                family='blip' if term.startswith('glitch') else 'ccsne'
                if term in data['terms'][kind] and rf.pair_ok(data['terms'][kind][term]): continue
                out=RUN/'checkpoints'/kind/case;out.mkdir(parents=True,exist_ok=True);rf.OUT=out
                for refinement,(nlive,slices) in enumerate(((500,10),(1000,20))):
                    pair=[]
                    for repeat in range(2):
                        seed=fit_seed(gi,ci,ki,ti,repeat,refinement)
                        check=out/f'{term}-{seed}.json'
                        started = monotonic()
                        if check.exists(): row=json.loads(check.read_text())
                        else:
                            print(datetime.now(timezone.utc).isoformat(timespec='seconds'), 'FIT START',kind,case,term,seed,nlive,flush=True)
                            row=(rf.run_term(case,term,pca,shift,seed,nlive,slices) if kind=='pca'
                                 else rr.vae_term(case,term,vae[family],shift,seed,nlive,slices,out))
                            row['model_sha256']=hashes[{('pca','ccsne'):'ccsne-pca8.npz',('pca','blip'):'blip-pca8.npz',('vae','ccsne'):'ccsne-vae-seed1.h5',('vae','blip'):'blip-vae5-seed0.h5'}[kind,family]]
                            save(check,row)
                        pair.append(row)
                        print(datetime.now(timezone.utc).isoformat(timespec='seconds'), 'FIT DONE',kind,case,term,seed,
                              f'{monotonic()-started:.1f}s',row['logZ'],row['error'],row['valid'],flush=True)
                    data['terms'][kind][term]=pair
                    save(path,data)
                    if rf.pair_ok(pair): break
                else:
                    raise RuntimeError(f'Numerical gate failed: {case} {kind} {term}. Results retained.')
                jax.clear_caches()
            if mode=='pilot':
                data['scores']={f'{c}-{b}':combine(data['terms'],c,b) for c,b in itertools.product(KINDS,repeat=2)}
                save(path,data)

if __name__ == '__main__':
    main()
