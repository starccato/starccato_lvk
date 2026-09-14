"""Frozen 100-group ROC campaign. Each group has a blip, background and injection.

Run from the downstream repository. All paths in the cohort are portable.
Preparation and inference checkpoint separately; failures never change membership.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
OUT = REPO / 'out_roc_100'
CLASSES = ['real_glitch', 'noise', 'inj_ccsn']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def donor(target, segments, forbidden, separation=70):
    candidates = []
    for start, end in segments:
        lo, hi = int(np.ceil(start + 67 - target)), int(np.floor(end - 3 - target))
        if lo > hi:
            continue
        shifts = [lo, hi, min(hi, max(lo, 0))]
        for centre in forbidden:
            shifts += [int(np.floor(centre - separation - target)),
                       int(np.ceil(centre + separation - target))]
        candidates += [(abs(s), s) for s in shifts if lo <= s <= hi
                       and all(abs(target + s - c) >= separation for c in forbidden)]
    if not candidates:
        raise ValueError('No non-overlapping donor interval')
    return float(target + min(candidates)[1])


def freeze():
    if (OUT / 'cohort.json').exists():
        return json.loads((OUT / 'cohort.json').read_text())
    from blip_stratified_sample import load_catalog, DATA_DIR
    excluded = set()
    sources = []
    for p in sorted(REPO.glob('out_frozen*/cohort.json')):
        sources.append(p)
        for e in json.loads(p.read_text())['events']:
            excluded.add((e['host'], int(e['gps'])))
    p = REPO / 'out_grouped_blip_fidelity/o3b_cohort.json'
    sources.append(p)
    for e in json.loads(p.read_text())['events']:
        excluded.add((e['ifo'], int(e['gps'])))
    for base in ROOT.glob('local_ppc*'):
        for p in base.glob('*/e*/manifest.json'):
            m = json.loads(p.read_text())
            if m.get('gps', {}).get('blip') is not None:
                sources.append(p)
                excluded.add((m['glitch_det'], int(m['gps']['blip'])))
    rng = np.random.default_rng(2026091301)
    waves = rng.choice(353, 100, replace=False)
    events = []
    for host in ['H1', 'L1']:
        cat = load_catalog(host, 'O3b')
        selected = []
        for index in rng.permutation(len(cat)):
            r = cat.iloc[index]
            if (host, int(r.event_time)) in excluded:
                continue
            if any(abs(r.event_time - t) < 70 for t in selected):
                continue
            selected.append(float(r.event_time))
            j = len(events)
            events.append(dict(id=f'{host}_{index}', host=host, catalog_row=int(index),
                gps=float(r.event_time), catalog_snr=float(r.snr), peak_frequency=float(r.peak_frequency),
                target_network_snr=float([8, 12, 16, 24, 32][(len(selected)-1) % 5]),
                ccsn_validation_index=int(waves[j]),
                arrival_offset_seconds=float(rng.uniform(-.01, .01)),
                sky=dict(ra=float(rng.uniform(0, 2*np.pi)), dec=float(np.arcsin(rng.uniform(-1, 1))),
                         psi=float(rng.uniform(0, np.pi)), t_c=0.)))
            if len(selected) == 50:
                break
        assert len(selected) == 50
    availability_path = REPO / 'out_frozen_coherence/data_availability.json'
    availability = json.loads(availability_path.read_text())
    used = {d: [e['gps'] for e in events if e['host'] == d] for d in ['H1', 'L1']}
    for e in events:
        e['data_sources'] = {}
        for category, offset in [('real_glitch', 0), ('noise', 100)]:
            e['data_sources'][category] = {}
            for det in ['H1', 'L1']:
                target = e['gps'] - offset
                source = target if category == 'real_glitch' and det == e['host'] else donor(target, availability[det], used[det])
                if not (category == 'real_glitch' and det == e['host']):
                    used[det].append(source)
                e['data_sources'][category][det] = dict(source_gps=source, analysis_gps=target,
                    source_minus_analysis_seconds=source-target, shifted=source != target)
    models = {'pca': 'starccato_lvk/out_weighted_surrogate_comparison/pca_time8.npz',
              'vae': 'starccato_lvk/out_weighted_surrogate_comparison/vae_time_seed1/model.h5',
              'blip': 'blip_train_grouped/pca8.npz'}
    plan = dict(seed=2026091301, events=events, classes=CLASSES, counts={c: 100 for c in CLASSES},
        smoke_indices=[0, 4, 50, 54], models={k:dict(path=v, sha256=sha(ROOT/v)) for k,v in models.items()},
        band=[300,800], roll_off=.4, source_h_cross=0, known_sky=True, integrate_psi=True,
        weights=dict(noise=.5, blip=.25, independent_ccsn=.25),
        ns=dict(nlive=500,slices=10,repeats=2,dlogz=.1,max_samples=80000,
                refinement='failed pairs only: two NS1000/slices20 repeats; retain original failures'),
        selection='uniform random catalogue order per host, confidence>=.9 duration>=.125; exclude recorded recent development events and host windows within 70 s; no score cuts or replacements',
        pairing='synthetic H1L1 pairs; all acquisition/PSD windows separated by >=70 s within each detector; injection shares its noise pair exactly',
        waveform_scope='100 distinct validation rows disjoint from current model fitting/dev; previously used for development, not blind family holdout',
        excluded_gps=sorted([list(x) for x in excluded]),
        exclusion_source_hashes={str(p.relative_to(ROOT)):sha(p) for p in sources},
        catalog_hashes={d:sha(DATA_DIR/f'{d}_O3b.csv') for d in ['H1','L1']},
        availability_sha256=sha(availability_path))
    save(OUT/'cohort.json', plan)
    return plan


def prepare(index):
    import h5py
    from starccato_lvk.acquisition.io.strain_loader import load_analysis_chunk_and_psd, _write_analysis_bundle
    from shifted_detector_background import rebase_bundle
    from real_noise_io import inject_into_bundle
    from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data
    from starccato_jax.data import TrainValData
    from snr_vs_odds_roc_coherent import _inject_coherent, per_detector_snr
    plan = freeze(); e = plan['events'][index]; out = OUT/'data'/e['id']
    started = time.perf_counter()
    if (out/'manifest.json').exists():
        return
    old_status = out/'preparation_status.json'
    if old_status.exists():
        history = out/'preparation_history.jsonl'
        with history.open('a') as f:
            f.write(json.dumps(json.loads(old_status.read_text()))+'\n')
    try:
        bundles = {}
        for category, subdir in [('real_glitch','realg'), ('noise','noise')]:
            bundles[category] = {}
            for det, choice in e['data_sources'][category].items():
                source = out/'sources'/category/f'{det}.hdf5'
                if not source.exists():
                    print('FETCH',e['id'],category,det,choice['source_gps'],flush=True)
                    chunk, psd, full = load_analysis_chunk_and_psd(choice['source_gps'],detector=det,require_cat3=False)
                    source.parent.mkdir(parents=True,exist_ok=True)
                    temp = source.with_suffix('.tmp.hdf5')
                    _write_analysis_bundle(str(temp),chunk,full,psd,choice['source_gps'])
                    temp.replace(source)
                target = out/subdir/f'{det}.hdf5'
                rebase_bundle(source,target,choice['analysis_gps'])
                with h5py.File(target) as f:
                    assert f['strain/values'].shape == (16384,)
                    assert np.isfinite(f['strain/values'][:]).all()
                    assert np.isfinite(f['psd/values'][:]).all()
                    assert np.all(f['psd/values'][:] > 0)
                bundles[category][det] = str(target)
        prep = prepare_multi_detector_data(['H1','L1'],bundle_paths=bundles['noise'],flow=300,fmax=800,roll_off=.4)
        host = next(d for d in prep.detectors if d.name == e['host'])
        centre = -float(host.delay_from_geocenter(e['sky']['ra'],e['sky']['dec'],prep.gmst))
        sky = {**e['sky'], 't_c':centre+e['arrival_offset_seconds']}
        val = TrainValData.load(source='ccsne',seed=0).val
        raw = np.asarray(val[e['ccsn_validation_index']])
        injection, achieved = _inject_coherent(prep,e['target_network_snr'],len(prep.window),1/4096,300,800,raw,sky=sky)
        assert abs(achieved-e['target_network_snr']) < 1e-5
        bundles['inj_ccsn'] = {}
        for d in ['H1','L1']:
            target = out/'ccsn'/f'{d}.hdf5'
            inject_into_bundle(Path(bundles['noise'][d]),injection[d],target)
            with h5py.File(target) as a, h5py.File(bundles['noise'][d]) as b:
                assert np.array_equal(a['psd/values'][:],b['psd/values'][:])
                # Check the stored sum directly: subtracting a tiny tail from
                # much larger detector noise loses significant digits.
                np.testing.assert_array_equal(a['strain/values'][:],b['strain/values'][:]+injection[d])
            bundles['inj_ccsn'][d] = str(target)
        manifest = dict(schema_version=4,sky=e['sky'],glitch_det=e['host'],index=e['catalog_row'],
            gps=dict(blip=e['gps'],noise=e['gps']-100),
            bundles={c:{d:str(Path(p).relative_to(ROOT)) for d,p in b.items()} for c,b in bundles.items()},
            snr=dict(inj_ccsn=achieved), snr_by_detector=dict(inj_ccsn=per_detector_snr(prep,injection,len(prep.window),1/4096,300,800)),
            injection=dict(validation_index=e['ccsn_validation_index'],source_cross_zero=True,sky=sky,
                           raw_waveform_sha256=hashlib.sha256(raw.tobytes()).hexdigest()),
            data_sources=e['data_sources'],cohort_sha256=sha(OUT/'cohort.json'),
            bundle_sha256={str(Path(p).relative_to(ROOT)):sha(p) for b in bundles.values() for p in b.values()})
        save(out/'manifest.json',manifest)
        save(out/'preparation_status.json',dict(prepared=True,seconds=time.perf_counter()-started))
        print('PREPARED',e['id'],time.perf_counter()-started,flush=True)
    except Exception as exc:
        save(out/'preparation_status.json',dict(prepared=False,error=repr(exc),cause=repr(exc.__cause__),seconds=time.perf_counter()-started))
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','prepare'])
    p.add_argument('--index',type=int)
    a = p.parse_args()
    if a.action == 'freeze':
        plan=freeze(); print('Frozen',len(plan['events']),'groups',sha(OUT/'cohort.json'))
    else:
        prepare(a.index)
