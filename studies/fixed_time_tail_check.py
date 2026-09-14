"""Conditional signal-evidence diagnostic at the injected reference time.

This changes the time assumption and is not a new lnBCR ranking statistic.
"""
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from fixed_time_utils import fix_time
import evidence_comparison_models as em
from evidence_comparison import run_ns
from ccsn_tail_models import TailSurrogate
from run_frozen_coherence import pair_ok

out = Path('out_auto_rounds/fixed_time'); out.mkdir(exist_ok=True)
original = em.am.prepare_multi_detector_data
em.am.prepare_multi_detector_data = lambda *a, **kw: original(*a, **{**kw, 'roll_off': .4})
plan = {'cases': ['H1_409', 'L1_781'], 'variants': ['full', 'early'], 'roll_off': .4,
        'scope': 'conditional signal evidence at known injected time; no ranking denominator',
        'source_sha256': em.sha(Path(__file__)), 'helper_sha256': em.sha(Path('studies/fixed_time_utils.py'))}
path = out / 'config.json'
if path.exists():
    assert json.loads(path.read_text()) == plan
else:
    path.write_text(json.dumps(plan, indent=2))
rows = []
for ci, event in enumerate(plan['cases']):
    case = event + '_inj_ccsn'
    em.CASES[case] = ('starccato_lvk/out_frozen_paired_coherence/data/' + event, 'inj_ccsn')
    for vi, variant in enumerate(plan['variants']):
        like, wf, fixed, kwargs, provenance = em.setup(case, 'signal', TailSurrogate(variant))
        base, names, *_ = em.linear_model(like, wf, fixed, kwargs)
        time = kwargs['tc_centre']
        model = fix_time(base, time)
        row = {'case': case, 'variant': variant, 'provenance': provenance, 'terms': []}
        for repeat in [0, 1]:
            seed = 980000 + ci * 1000 + vi * 100 + repeat
            print('START', case, variant, seed, flush=True)
            diagnostic, samples = run_ns(model, seed, 500, 10)
            assert 't_c' not in samples
            audit = {k: jnp.asarray(v[:32]) for k, v in samples.items()}
            error = float(np.max(abs(np.asarray(jax.jit(jax.vmap(lambda s: base.projection_error({**s, 't_c': time})))(audit)))))
            row['terms'].append({'logZ': diagnostic['logZ'], 'error': diagnostic['logZ_err'],
                                  'valid': bool(diagnostic['converged'] and error < .01),
                                  'diagnostics': diagnostic, 'projection_max_error': error})
            np.savez(out / f'{case}_{variant}_{seed}.npz', **samples)
            print('DONE', case, variant, diagnostic['logZ'], flush=True)
        row['passed'] = bool(pair_ok(row['terms']))
        rows.append(row); (out / 'results.json').write_text(json.dumps(rows, indent=2))
        jax.clear_caches()
(out / 'complete.json').write_text(json.dumps({'pairs': len(rows), 'all_checks_passed': all(r['passed'] for r in rows)}))
