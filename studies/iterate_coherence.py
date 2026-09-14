"""Bounded, resumable evidence comparison; frozen inputs and explicit variants."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import evidence_comparison_models as em
import run_frozen_coherence as runner
from ccsn_tail_models import TailSurrogate
from weighted_surrogate_models import WeightedLinear
from coherence_morphology_check import TERMS, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, required=True)
    p.add_argument('--variant', choices=['full', 'early', 'split'], default='full')
    p.add_argument('--roll-off', type=float, default=.4)
    p.add_argument('--events', nargs='+')
    p.add_argument('--classes', nargs='+', default=['real_glitch', 'noise', 'inj_ccsn'])
    p.add_argument('--reuse-blip-from', type=Path)
    p.add_argument('--ccsn-linear-path', type=Path,
                   help='Study-only saved mean/basis; overrides full tail model')
    args = p.parse_args()
    out = args.outdir.resolve(); out.mkdir(parents=True, exist_ok=True)
    runner.OUT = out
    original_prepare = em.am.prepare_multi_detector_data
    em.am.prepare_multi_detector_data = lambda *a, **kw: original_prepare(*a, **{**kw, 'roll_off': args.roll_off})
    if args.ccsn_linear_path and args.variant != 'full':
        p.error('--ccsn-linear-path requires --variant full')
    models = {'ccsne': WeightedLinear(args.ccsn_linear_path.resolve()) if args.ccsn_linear_path else TailSurrogate(args.variant),
              'blip': runner.SavedLinear(em.WORKSPACE / 'blip_train_grouped/pca8.npz')}
    cases = []
    for cohort_name in ['out_frozen_coherence', 'out_frozen_paired_coherence']:
        cohort = Path(cohort_name)
        plan = json.loads((cohort / 'cohort.json').read_text())
        for event in plan['events']:
            manifest = (cohort / 'data' / event['id'] / 'manifest.json').resolve()
            if not manifest.exists() or (args.events and event['id'] not in args.events):
                continue
            for category in args.classes:
                case = event['id'] + '_' + category
                em.CASES[case] = (str(manifest.parent.relative_to(em.WORKSPACE)), category)
                cases.append({'case': case, 'event': event, 'category': category,
                              'manifest': str(manifest), 'manifest_sha256': em.sha(manifest)})
    config = {'variant': args.variant, 'roll_off': args.roll_off, 'cases': cases,
              'models': {k: v.metadata for k, v in models.items()}, 'dlogz': .1,
              'weights': {'noise': .5, 'blip': .25, 'independent_ccsn': .25},
              'ns': 'two NS500/slices10 seeds; failed pairs refined to NS1000/slices20',
              'reuse_blip_from': str(args.reuse_blip_from.resolve()) if args.reuse_blip_from else None,
              'source_hashes': {str(q): em.sha(q) for q in [Path(__file__), Path('studies/ccsn_tail_models.py'),
                  Path('studies/evidence_comparison_models.py'), Path('studies/run_frozen_coherence.py'),
                  Path('src/starccato_lvk/analysis/multidet_data_prep.py'), Path('studies/weighted_surrogate_models.py')]}}
    path = out / 'config.json'
    if path.exists():
        assert json.loads(path.read_text()) == config, 'Changed configuration; use a new directory'
    else:
        path.write_text(json.dumps(config, indent=2))
    reuse_config = json.loads((args.reuse_blip_from / 'config.json').read_text()) if args.reuse_blip_from else None
    if reuse_config:
        assert reuse_config['roll_off'] == args.roll_off and reuse_config['models']['blip'] == config['models']['blip']
    results = []
    for ci, caseinfo in enumerate(cases):
        case = caseinfo['case']; path = out / f'{case}.json'
        row = json.loads(path.read_text()) if path.exists() else {**caseinfo, 'terms': {}, 'original_terms': {}}
        like, _, fixed, kw, _ = em.setup(case, 'signal', models['ccsne'])
        shifts = {d.name: kw['tc_centre'] + float(d.delay_from_geocenter(fixed['ra'], fixed['dec'], like.gmst)) for d in like.detectors}
        for ti, term in enumerate(TERMS):
            if term in row['terms']:
                continue
            if reuse_config and term.startswith('glitch_'):
                previous = json.loads((args.reuse_blip_from / f'{case}.json').read_text())
                assert previous['manifest_sha256'] == caseinfo['manifest_sha256']
                assert runner.pair_ok(previous['terms'][term])
                row['terms'][term] = [{**r, 'reused_from': str(args.reuse_blip_from / f'{case}.json')} for r in previous['terms'][term]]
                path.write_text(json.dumps(row, indent=2))
                continue
            seed = 900000 + ci * 1000 + ti * 100
            pair = []
            for repeat in [0, 1]:
                print('START', case, term, args.variant, args.roll_off, seed + repeat, flush=True)
                r = runner.run_term(case, term, models, shifts, seed + repeat, 500, 10)
                pair.append(r)
                print('DONE', case, term, r['logZ'], r['valid'], flush=True)
            row['original_terms'][term] = pair
            if not runner.pair_ok(pair):
                print('REFINE', case, term, flush=True)
                pair = [runner.run_term(case, term, models, shifts, seed + 1000000 + i, 1000, 20) for i in [0, 1]]
            row['terms'][term] = pair
            path.write_text(json.dumps(row, indent=2))
            jax.clear_caches()
        row['all_term_checks_passed'] = all(runner.pair_ok(row['terms'][t]) for t in TERMS)
        row['score_repeats'] = [scores({t: row['terms'][t][i] for t in TERMS}) for i in [0, 1]]
        row['extended_lnBCR'] = float(np.mean([r['extended_lnBCR'] for r in row['score_repeats']]))
        path.write_text(json.dumps(row, indent=2)); results.append(row)
        (out / 'results.json').write_text(json.dumps(results, indent=2))
        print('CASE', case, row['extended_lnBCR'], row['all_term_checks_passed'], flush=True)
    (out / 'complete.json').write_text(json.dumps({'cases': len(results), 'all_checks_passed': all(r['all_term_checks_passed'] for r in results)}))


if __name__ == '__main__':
    main()
