"""Local diagnostic: broaden the incoherent waveform alternative before calibration.

Run from starccato_lvk with uv run --no-sync python studies/coherence_morphology_check.py.
The frozen weights are N=.5, blip=.25, independent CCSN=.25 per detector.
Original scores are retained. These are development cases, not an estimated FAR.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import logsumexp
from evidence_comparison import run_ns
from evidence_comparison_models import CASES, LinearSurrogate, setup, linear_model, sha

EXTRA = {
    'blip_764': ('local_ppc_v044_glitch/rn_H1_L1/e764', 'real_glitch'),
    'noise_1106': ('local_ppc_v044_mismatch/rn_H1_L1/e1106', 'noise'),
    'ccsn_1106': ('local_ppc_v044_mismatch/rn_H1_L1/e1106', 'inj_ccsn'),
}
TERMS = ['signal', 'glitch_h1', 'glitch_l1', 'independent_ccsn_h1', 'independent_ccsn_l1']


def scores(terms):
    s = terms['signal']['logZ']
    b = np.array([terms['glitch_' + d]['logZ'] for d in ['h1', 'l1']])
    c = np.array([terms['independent_ccsn_' + d]['logZ'] for d in ['h1', 'l1']])
    original = np.logaddexp(np.log(.5), np.log(.5) + b)
    extended = logsumexp(np.stack([np.full(2, np.log(.5)), np.log(.25) + b, np.log(.25) + c]), axis=0)
    return {'original_lnBCR': float(s-original.sum()),
            'extended_lnBCR': float(s-extended.sum()),
            'ccsn_noise_lnBCR': float(s-np.logaddexp(np.log(.5), np.log(.5)+c).sum()),
            'coherent_vs_independent_ccsn': float(s-c.sum()),
            'host_morphology_lnB': {d:float(b[i]-c[i]) for i,d in enumerate(['h1','l1'])}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--nlive', type=int, default=1000)
    p.add_argument('--slices', type=int, default=20)
    p.add_argument('--seeds', type=int, nargs='+', default=[740000, 740001])
    p.add_argument('--cases', nargs='+')
    args=p.parse_args(); args.outdir.mkdir(parents=True, exist_ok=False)
    original_cases=set(CASES); CASES.update(EXTRA)
    cases=args.cases or list(CASES)
    models={f:LinearSurrogate(f) for f in ['ccsne','blip']}
    archives={}
    for path in [Path('out_comparison_linear_reference500/results.json'),Path('out_comparison_linear_reference1000/results.json')]:
        for row in json.loads(path.read_text()):
            archives.setdefault((path.parent.name,row['case']),[]).append(row)
    config={'cases':{k:CASES[k] for k in cases}, 'seeds':args.seeds, 'nlive':args.nlive,
            'slices':args.slices, 'dlogz':.1, 'weights':{'noise':.5,'blip':.25,'independent_ccsn':.25},
            'independent_ccsn_polarity_prior':[.5,.5], 'independent_ccsn_time':'20 ms detector-local window, centre shifted by known-sky delay relative to host',
            'amplitude_prior':'log_amp Normal(0,5); coherent response supplies F+, independent amplitudes are detector-local',
            'models':{f:m.metadata for f,m in models.items()},
            'source_hashes':{str(q):sha(q) for q in [Path(__file__),Path('studies/evidence_comparison_models.py'),Path('studies/evidence_comparison.py')]},
            'selection':'Original six development cases plus remaining paired real blip and held-out injection/noise e1106; no selection on new scores',
            'production_validated':False}
    (args.outdir/'config.json').write_text(json.dumps(config,indent=2))
    allrows=[]
    for case in cases:
        for ri,seed in enumerate(args.seeds):
            row={'case':case,'seed':seed,'terms':{},'production_validated':False}
            if case in original_cases:
                directory='out_comparison_linear_reference1000' if case in ['noise_1076','blip_0','ccsn_618'] else 'out_comparison_linear_reference500'
                previous=sorted(archives[(directory,case)],key=lambda x:x['seed'])[ri]
                for term in TERMS[:3]:
                    row['terms'][term]={**previous['terms'][term], 'reused_from':directory, 'original_seed':previous['seed']}
            # Get the coherent arrival window before changing to detector-local response.
            netlike, _, fixed, kw, _=setup(case,'signal',models['ccsne'])
            shifts={d.name:kw['tc_centre']+float(d.delay_from_geocenter(fixed['ra'],fixed['dec'],netlike.gmst)) for d in netlike.detectors}
            for ti,term in enumerate(TERMS):
                if term in row['terms']:continue
                t0=time.perf_counter(); print('START',case,seed,term,flush=True)
                try:
                    independent=term.startswith('independent')
                    family='ccsne' if term=='signal' or independent else 'blip'
                    base_term='glitch_'+term[-2:] if independent else term
                    like,wf,fixed,kwargs,prov=setup(case,base_term,models[family])
                    if independent:kwargs['tc_centre']=shifts[term[-2:].upper()]
                    prov.update(hypothesis=term, tc_centre=kwargs['tc_centre'], polarity_mixture=independent)
                    model,names,*_=linear_model(like,wf,fixed,kwargs,polarity_mixture=independent)
                    setup_seconds=time.perf_counter()-t0
                    diag,samples=run_ns(model,seed+ti*100,args.nlive,args.slices)
                    audit={k:jnp.asarray(samples[k][:32]) for k in names}
                    error=float(np.max(np.abs(np.asarray(jax.jit(jax.vmap(model.projection_error))(audit)))))
                    result={'logZ':diag['logZ'],'error':diag['logZ_err'],'diagnostics':diag,
                            'projection_max_error':error,'valid':bool(diag['converged'] and error<.01),
                            'setup_seconds':setup_seconds,'wall_seconds_including_audit':time.perf_counter()-t0,'provenance':prov}
                    np.savez(args.outdir/f'{case}_{term}_{seed}.npz',**samples)
                    row['terms'][term]=result
                    print('DONE',case,seed,term,result['logZ'],result['error'],result['valid'],result['wall_seconds_including_audit'],flush=True)
                except Exception as exc:
                    row['terms'][term]={'valid':False,'failed':True,'error_message':repr(exc)}
                    print('FAILED',case,term,repr(exc),flush=True)
                (args.outdir/f'{case}_{seed}.json').write_text(json.dumps(row,indent=2))
            if all('logZ' in t for t in row['terms'].values()):row.update(scores(row['terms']))
            row['all_term_screens_passed']=all(t.get('valid',False) for t in row['terms'].values())
            allrows.append(row)
            (args.outdir/'results.json').write_text(json.dumps(allrows,indent=2))
            print('SCORES',case,seed,{k:v for k,v in row.items() if k!='terms'},flush=True)
            jax.clear_caches()
    checks=[]
    for case in cases:
        rows=[r for r in allrows if r['case']==case]
        if len(rows)<2:continue
        for term in TERMS:
            a,b=[r['terms'][term] for r in rows[:2]]
            if 'logZ' not in a or 'logZ' not in b:continue
            delta=abs(a['logZ']-b['logZ']); tol=max(.5,3*np.hypot(a['error'],b['error']))
            checks.append({'case':case,'term':term,'delta':delta,'tolerance':tol,'passed':bool(delta<=tol and a['valid'] and b['valid'])})
    (args.outdir/'repeat_checks.json').write_text(json.dumps(checks,indent=2))

if __name__=='__main__':main()
