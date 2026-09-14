"""Run the fixed grouped-PCA8 hypothesis on the frozen paired cohort.

Two NS500 repeats are required per term. Any term failing the original screen
or repeat tolerance is rerun twice at NS1000/slices20; original results remain.
No mixture weights, waveform priors, or cohort membership adapt to scores.
"""
import hashlib
import argparse
import json
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from evidence_comparison import run_ns
from evidence_comparison_models import LinearSurrogate,CASES,setup,linear_model,sha,WORKSPACE
from coherence_morphology_check import TERMS,scores

ROOT=WORKSPACE/'starccato_lvk/out_frozen_coherence'
OUT=ROOT/'analysis'

class SavedLinear:
    def __init__(self,path):
        with np.load(path) as a:self.mean=a['mean'];self.basis=a['basis']
        self.latent_dim=self.basis.shape[1]
        self.metadata={'family':'blip','rank':self.latent_dim,'path':str(path),'sha256':sha(path),
                       'prior':'training-only Gaussian PCA coefficients; grouped preprocessing; no waveform renormalization'}
    def generate(self,z=None,rng=None,n=1):
        if z is None:z=jax.random.normal(jax.random.PRNGKey(0) if rng is None else rng,(n,self.latent_dim))
        return jnp.asarray(self.mean)+jnp.asarray(z)@jnp.asarray(self.basis.T)

def pair_ok(pair):
    if len(pair)!=2 or any(not r.get('valid',False) for r in pair):return False
    return abs(pair[0]['logZ']-pair[1]['logZ'])<=max(.5,3*np.hypot(pair[0]['error'],pair[1]['error']))

def run_term(case,term,models,shift,seed,nlive,slices):
    start=time.perf_counter();independent=term.startswith('independent')
    family='ccsne' if term=='signal' or independent else 'blip'
    base='glitch_'+term[-2:] if independent else term
    like,wf,fixed,kwargs,provenance=setup(case,base,models[family])
    if independent:kwargs['tc_centre']=shift[term[-2:].upper()]
    model,names,*_=linear_model(like,wf,fixed,kwargs,polarity_mixture=independent)
    diag,samples=run_ns(model,seed,nlive,slices)
    audit={k:jnp.asarray(samples[k][:32]) for k in names}
    delta=float(np.max(np.abs(np.asarray(jax.jit(jax.vmap(model.projection_error))(audit)))))
    np.savez(OUT/f'{case}_{term}_{seed}_{nlive}.npz',**samples)
    return {'logZ':diag['logZ'],'error':diag['logZ_err'],'valid':bool(diag['converged'] and delta<.01),
            'projection_max_error':delta,'diagnostics':diag,'provenance':provenance,
            'seed':seed,'nlive':nlive,'slices':slices,'seconds_including_audit':time.perf_counter()-start}

def main():
    global ROOT,OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort-dir',type=Path,default=ROOT)
    parser.add_argument('--wait-for-preparation',action='store_true')
    args=parser.parse_args();ROOT=args.cohort_dir.resolve();OUT=ROOT/'analysis'
    OUT.mkdir(parents=True,exist_ok=True)
    cohort=json.loads((ROOT/'cohort.json').read_text());selection=WORKSPACE/'blip_train_grouped/selection.json'
    assert selection.exists()
    models={'ccsne':LinearSurrogate('ccsne'),'blip':SavedLinear(WORKSPACE/'blip_train_grouped/pca8.npz')}
    plan={'cohort_sha256':sha(ROOT/'cohort.json'),'selection_sha256':sha(selection),
          'models':{f:m.metadata for f,m in models.items()},'weights':cohort['weights'],
          'nlive':500,'slices':10,'seeds':[770000,770001], 'dlogz':.1,
          'refinement':'only failed terms: two NS1000/slices20 repeats at fixed new seeds; same tolerance',
          'source_hashes':{str(p):sha(p) for p in [Path(__file__),Path('studies/evidence_comparison_models.py'),Path('studies/evidence_comparison.py'),Path('studies/coherence_morphology_check.py')]}}
    config=OUT/'config.json'
    if config.exists():assert json.loads(config.read_text())==plan,'Configuration changed; use a fresh study directory'
    else:config.write_text(json.dumps(plan,indent=2))
    allrows=[];unavailable=[]
    for ei,event in enumerate(cohort['events']):
        manifest=ROOT/'data'/event['id']/'manifest.json'
        if args.wait_for_preparation and not manifest.exists():
            print('WAIT FOR DATA',event['id'],flush=True);deadline=time.monotonic()+1800
            while not manifest.exists() and time.monotonic()<deadline:
                status=ROOT/'preparation_status.json'
                if status.exists() and any(r['event']==event['id'] and not r['prepared'] for r in json.loads(status.read_text())):break
                time.sleep(5)
        if not manifest.exists():
            unavailable.append({'event':event['id'],'reason':'paired preparation unavailable; retained in cohort denominator'});continue
        for ci,category in enumerate(cohort['classes']):
            case=event['id']+'_'+category;CASES[case]=(str(manifest.parent.relative_to(WORKSPACE)),category)
            path=OUT/f'{case}.json'
            if path.exists():row=json.loads(path.read_text())
            else:row={'case':case,'event':event,'category':category,'terms':{},'original_terms':{},'production_validated':False}
            like,_,fixed,kw,_=setup(case,'signal',models['ccsne'])
            shift={d.name:kw['tc_centre']+float(d.delay_from_geocenter(fixed['ra'],fixed['dec'],like.gmst)) for d in like.detectors}
            for ti,term in enumerate(TERMS):
                if term in row['terms']:continue
                base=770000+ei*10000+ci*1000+ti*100
                pair=[]
                for repeat in [0,1]:
                    seed=base+repeat;print('START',case,term,seed,500,flush=True)
                    try:r=run_term(case,term,models,shift,seed,500,10)
                    except Exception as exc:r={'valid':False,'error_message':repr(exc),'seed':seed}
                    pair.append(r);print('DONE',case,term,{k:v for k,v in r.items() if k in ['logZ','error','valid','seconds_including_audit','error_message']},flush=True)
                row['original_terms'][term]=pair
                if not pair_ok(pair):
                    print('REFINE',case,term,flush=True);pair=[]
                    for repeat in [0,1]:
                        seed=base+1000000+repeat
                        try:r=run_term(case,term,models,shift,seed,1000,20)
                        except Exception as exc:r={'valid':False,'error_message':repr(exc),'seed':seed}
                        pair.append(r)
                row['terms'][term]=pair;path.write_text(json.dumps(row,indent=2))
                jax.clear_caches()
            row['all_term_checks_passed']=all(pair_ok(row['terms'][t]) for t in TERMS)
            if all(all('logZ' in r for r in row['terms'][t]) for t in TERMS):
                repeats=[scores({t:row['terms'][t][i] for t in TERMS}) for i in [0,1]]
                row['score_repeats']=repeats
                row['extended_lnBCR']=float(np.mean([r['extended_lnBCR'] for r in repeats]))
                row['original_lnBCR']=float(np.mean([r['original_lnBCR'] for r in repeats]))
            path.write_text(json.dumps(row,indent=2));allrows.append(row)
            (OUT/'results.json').write_text(json.dumps(allrows,indent=2))
            print('CASE',case,row.get('extended_lnBCR'),row['all_term_checks_passed'],flush=True)
    (OUT/'unavailable.json').write_text(json.dumps(unavailable,indent=2))

if __name__=='__main__':main()
