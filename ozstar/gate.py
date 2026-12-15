"""Audit prepared data and write an inventory only on a full pass."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import h5py
import numpy as np
from freeze import verify
from policy import QUALIFIED, check_versions, sha
from prepare import array_hash, validation_bank
from production import exclusions, inventory
from screening import read

CLASSES = {'real_glitch': 'realg', 'noise': 'noise', 'inj_ccsn': 'ccsn'}
DETS = ('H1', 'L1')


def check_injection(root, event, manifest, bank, arrays):
    from snr_vs_odds_roc_coherent import _inject_coherent, per_detector_snr

    from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data

    raw = bank[event['ccsn_validation_index']]
    assert array_hash(raw) == event['injection_sha'] == manifest['injection']['raw_waveform_sha256']
    assert manifest['injection']['source_cross_zero'] is True
    bundles = {det: str(root / event['id'] / 'noise' / f'{det}.hdf5') for det in DETS}
    prep = prepare_multi_detector_data(list(DETS), bundle_paths=bundles, flow=300, fmax=800, roll_off=0.4)
    host = next(det for det in prep.detectors if det.name == event['host'])
    sky = event['sky'].copy()
    sky['t_c'] = event['arrival_offset_seconds'] - float(
        host.delay_from_geocenter(sky['ra'], sky['dec'], prep.gmst)
    )
    assert manifest['injection']['sky'] == sky
    injection, achieved = _inject_coherent(
        prep, event['target_network_snr'], 16384, 1 / 4096, 300, 800, raw, sky=sky
    )
    assert abs(achieved - event['target_network_snr']) < 1e-5
    snrs = per_detector_snr(prep, injection, 16384, 1 / 4096, 300, 800)
    for det in DETS:
        assert abs(snrs[det] - manifest['snr_by_detector']['inj_ccsn'][det]) < 1e-5
        np.testing.assert_array_equal(arrays['inj_ccsn', det][0], arrays['noise', det][0] + injection[det])


def check_source(root, group, category, det, bundle, record):
    source = root / group / 'sources' / category / f'{det}.hdf5'
    assert sha(source) == bundle.attrs['source_bundle_sha256']
    with h5py.File(source) as original:
        assert original.attrs['trigger_time'] == record['gps']
        for key, label in [('full_strain', 'full'), ('strain', 'chunk'), ('psd', 'psd')]:
            values = original[key + '/values'][:]
            assert array_hash(values) == record[label + '_sha256'] and np.isfinite(values).all()
            np.testing.assert_array_equal(values, bundle[key + '/values'][:])
        assert original['full_strain/values'].shape == (69 * 4096,)
        assert abs(original['strain'].attrs['t0'] + 2 - record['gps']) <= 0.51 / 4096
        for key in ('full_strain', 'strain'):
            assert original[key].attrs['t0'] == bundle[key].attrs['t0']
            assert original[key].attrs['dt'] == bundle[key].attrs['dt'] == 1 / 4096


def main(a):
    root = a.data.absolute()
    plan = root.parent / 'cohort.json'
    c = read(plan)
    assert set(c['classes']) == set(CLASSES) and c['band'] == [300, 800] and c['roll_off'] == 0.4
    assert c['weights'] == {'noise': 0.5, 'blip': 0.25, 'independent_ccsn': 0.25}
    events = [e for e in c['events'] if not a.fixture or (root / e['id'] / 'manifest.json').exists()]
    if a.fixture_group:
        assert a.fixture, 'Single-group audit is for fixture use only'
        events = [e for e in events if e['id'] == a.fixture_group]
    assert len(events) == (1 if a.fixture_group else 95 if a.fixture else 1000), (
        f'{len(events)} matching groups'
    )
    assert len({event['id'] for event in events}) == len(events)
    assert all(e['id'] == f"{e['host']}_{int(e['catalog_row'])}" for e in events)
    if a.fixture:
        assert sha(plan) == QUALIFIED['cohort'] and not a.exclusions
    else:
        check_versions()
        assert root.name == 'data' and not root.is_symlink() and a.exclusions
        review, manifests = exclusions(a.exclusions, plan)
        expected, strain = verify(plan, review, sha(review))
        assert c == expected and set(manifests) == {event['id'] for event in events}
        bank = validation_bank()
    h = sha(plan)
    inv = {'cohort_sha256': h, 'fixture': a.fixture, 'groups': [], 'cases': [], 'manifests': {}}
    seen = set()
    for e in events:
        g = e['id']
        mpath = root / g / 'manifest.json'
        m = read(mpath)
        assert m['schema_version'] == 4 and m['cohort_sha256'] == h
        assert m['data_sources'] == e['data_sources'] and m['sky'] == e['sky']
        assert m['glitch_det'] == e['host'] and m['index'] == e['catalog_row']
        assert m['injection']['validation_index'] == e['ccsn_validation_index']
        if not a.fixture:
            assert sha(mpath) == manifests[g], 'Manifest differs from reviewed audit'
            assert m['gps'] == {'blip': e['gps'], 'noise': e['gps'] - 100}
            assert set(m['snr_by_detector']['inj_ccsn']) == set(DETS)
        snr = m['snr']['inj_ccsn']
        assert abs(snr - e['target_network_snr']) < 1e-5
        assert abs(math.hypot(*m['snr_by_detector']['inj_ccsn'].values()) - snr) < 1e-5
        assert set(m['bundles']) == set(CLASSES)
        assert len(m['bundle_sha256']) == 6
        arr = {}
        for cat, sub in CLASSES.items():
            assert set(m['bundles'][cat]) == set(DETS)
            for det in DETS:
                n = m['bundles'][cat][det]
                assert tuple(Path(n).parts[-3:]) == (g, sub, f'{det}.hdf5')
                path = root / g / sub / f'{det}.hdf5'
                assert sha(path) == m['bundle_sha256'][n], path
                assert not (path.parent / det).exists(), 'Alternate bundle directory'
                with h5py.File(path) as f:
                    source = e['data_sources']['noise' if cat == 'inj_ccsn' else cat][det]
                    assert abs(f.attrs['trigger_time'] - source['analysis_gps']) < 1e-4
                    assert abs(f.attrs['source_trigger_time'] - source['source_gps']) < 1e-4
                    assert Path(f.attrs['source_bundle_path']).name == f'{det}.hdf5'
                    rawhash = f.attrs['source_bundle_sha256']
                    if not a.fixture:
                        assert f.attrs['trigger_time'] == f.attrs['source_trigger_time'] == source['source_gps']
                        assert f.attrs['source_minus_analysis_seconds'] == 0
                        np.testing.assert_array_equal(f['psd/frequencies'][:], np.arange(8193) / 4)
                        assert f['psd/values'].shape == (8193,)
                        if cat != 'inj_ccsn':
                            role = 'real' if cat == 'real_glitch' else 'noise'
                            check_source(root, g, cat, det, f, strain[e['candidate_id']][f'{det}_{role}'])
                        else:
                            with h5py.File(root / g / 'noise' / f'{det}.hdf5') as noise:
                                for field in ('t0', 'dt'):
                                    assert f['strain'].attrs[field] == noise['strain'].attrs[field]
                    fingerprint = hashlib.sha256(f['full_strain/values'][:].tobytes()).hexdigest()
                    if cat != 'inj_ccsn':
                        assert rawhash not in seen and fingerprint not in seen, (g, cat, det)
                        seen.update([rawhash, fingerprint])
                    x = f['strain/values'][:]
                    psd = f['psd/values'][:]
                    assert x.shape == (16384,) and np.isfinite(x).all()
                    assert psd.ndim == 1 and psd.size and np.isfinite(psd).all() and (psd > 0).all()
                arr[cat, det] = (x, psd, rawhash, fingerprint)
        for det in DETS:
            x, p, hx, fx = arr['noise', det]
            y, q, hy, fy = arr['inj_ccsn', det]
            assert hx == hy and fx == fy
            assert np.array_equal(p, q) and np.any(x != y)
        if not a.fixture:
            check_injection(root, e, m, bank, arr)
        inv['groups'].append(g)
        inv['cases'] += [f'{g}_{cat}' for cat in c['classes']]
        inv['manifests'][g] = sha(mpath)
    assert len(inv['cases']) == len(set(inv['cases']))
    if not a.fixture:
        inv.update(scope=c['scope'], exclusions_sha256=sha(a.exclusions))
        assert inv == inventory(plan, c, a.exclusions, manifests)
    if a.local_check:
        assert not a.fixture
        print('Local data checks passed: 1000 groups; no seal created, nothing submitted')
        return
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        assert read(a.out) == inv, 'Existing inventory differs; use a fresh run directory'
    else:
        a.out.write_text(json.dumps(inv, indent=2) + '\n')
    print(
        f"PASS {'fixture only' if a.fixture else 'production'}: {len(events)} groups, {len(inv['cases'])} cases"
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    output = p.add_mutually_exclusive_group(required=True)
    output.add_argument('--out', type=Path)
    output.add_argument('--local-check', action='store_true')
    p.add_argument('--exclusions', type=Path)
    p.add_argument('--fixture', action='store_true')
    p.add_argument('--fixture-group')
    main(p.parse_args())
