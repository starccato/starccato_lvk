"""Offline tests; synthetic pins exist only in a disposable copy of ozstar."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ozstar'))
import freeze
import policy
import screening


def hashed(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False))
    return {'path': path.name, 'sha256': policy.sha(path)}


class Production(unittest.TestCase):
    def test_seed_space(self):
        seeds = set()
        for group, category, kind, term, repeat in product(range(1000), range(3), range(2), range(5), range(2)):
            base = 600000 + group * 10000 + category * 1000 + kind * 100 + term * 10 + repeat
            for level in (0, 1):
                seed = policy.fit_seed(group, category, kind, term, repeat, level)
                self.assertEqual(seed, base + level * 10000000)
                seeds.add(seed)
        self.assertEqual(len(seeds), 120000)

    def test_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'streams.json'
            streams = searches()
            row = {'era': 'O3a', 'veto': (100, 174)}
            for interval in ([90, 99, 100, 8], [174, 175, 180, 9], [90, 125, 190, 8]):
                streams['O3a_L1']['triggers'] = [interval]
                write_search(path, streams)
                self.assertTrue(screening.vetoed(row, screening.omicron(path)))
            for key, bad in [
                ('searched', []),
                ('searched', [[1, 174]]),
                ('gaps', [[149, 150]]),
                ('triggers', []),
                ('triggers', [[4, 2, 6, 8]]),
                ('threshold', 9),
                ('searched', [[20, 200]]),
                ('threshold', True),
                ('gaps', {}),
                ('unfiltered_by_class', False),
                ('complete', False),
            ]:
                streams = searches()
                streams['O3a_H1'][key] = bad
                write_search(path, streams)
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    screening.vetoed(row, screening.omicron(path))

    def test_entry_points(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            package = shutil.copytree(ROOT / 'ozstar', root / 'ozstar')
            trap = root / 'sbatch'
            trap.write_text('#!/bin/sh\ntouch "$STAR_PROJECT/called"\nexit 99\n')
            trap.chmod(0o700)
            data = root / 'prospective' / 'data'
            plan = data.parent / 'cohort.json'
            audit = root / 'audit.json'
            run = root / 'run'
            review = root / 'review.json'
            env = dict(
                os.environ,
                STAR_PROJECT=str(root),
                STAR_DATA=str(data),
                STAR_ASSETS=str(root),
                STAR_REVIEW=str(review),
                STAR_EXCLUSIONS=str(audit),
                STAR_RUN=str(run),
                STAR_BANK=str(root / 'bank.npz'),
                STAR_CROPS=str(root / 'crops.h5'),
                STAR_PY=sys.executable,
                PATH=f"{root}:{os.environ['PATH']}",
                PYTHONDONTWRITEBYTECODE='1',
                PYTHONPATH=f'{ROOT}/src:{ROOT}/studies',
                JAX_ENABLE_X64='true',
                JAX_PLATFORMS='cpu',
            )

            def invoke(script, *args, error=None):
                command = ['bash' if script.endswith('.sh') else sys.executable, package / script, *args]
                result = subprocess.run(command, env=env, capture_output=True, text=True, cwd=root, check=False)
                self.assertFalse((root / 'called').exists(), 'Scheduler called')
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stderr)
                return result.stdout

            inputs = synthetic(root, package)
            wrapper = 'submit-production.sh'
            self.assertIn('NOT qualified', invoke('freeze.py', '--baseline-only', root))
            for missing in ('omicron', 'historical_data', 'blip_train_and_selection'):
                sources = inputs['sources'].copy()
                del sources[missing]
                env['STAR_REVIEW_SHA256'] = write(review, dict(inputs, sources=sources))['sha256']
                invoke('freeze.py', review, plan, error='AssertionError')
            env['STAR_REVIEW_SHA256'] = write(review, inputs)['sha256']
            invoke('freeze.py', review, plan)
            cohort = screening.read(plan)
            events = cohort['events']
            self.assertEqual(len(events), 1000)
            self.assertEqual(
                Counter(row['target_network_snr'] for row in events), dict.fromkeys(freeze.LEVELS, 200)
            )
            repeats = defaultdict(set)
            for row in events:
                self.assertGreaterEqual(row['ccsn_validation_index'], 14)
                repeats[row['physical_group']].add(row['target_network_snr'])
            self.assertEqual(Counter(map(len, repeats.values())), {3: 322, 2: 17})
            self.assertEqual(
                Counter(cohort['outcomes'].values()), {'selected': 1000, 'history': 1, 'reserve': 135}
            )
            self.assertEqual(len(cohort['strata']), 20)
            keys = sorted(
                (f'outer{index}' for index in range(14, 353)), key=lambda key: hashed('20261216|wave|' + key)
            )
            self.assertEqual([row['physical_group'] for row in events], (keys * 3)[:1000])
            self.assertEqual([row['target_network_snr'] for row in events], [4, 6, 8, 12, 16] * 200)
            order = [hashed('20261216|assign|' + row['candidate_id']) for row in events]
            self.assertEqual(order, sorted(order))
            invoke('freeze.py', review, plan, error='FileExistsError')
            live = root / 'O3a_L1-live.json'
            original = live.read_bytes()
            write(live, {})
            invoke('freeze.py', review, plan, error='Evidence mismatch')
            live.write_bytes(original)
            search = root / 'search.json'
            broken = searches()
            broken['O3a_H1']['gaps'] = [[100, 1900000000]]
            sources = inputs['sources'] | {'omicron': write_search(search, broken)}
            env['STAR_REVIEW_SHA256'] = write(review, dict(inputs, sources=sources))['sha256']
            invoke('freeze.py', review, plan, error='Omicron gap')
            write_search(search, searches())
            history = root / 'historical.json'
            incomplete = screening.read(history)
            del incomplete['inventories']['shifted_donors']
            sources = inputs['sources'] | {'historical_data': write(root / 'partial.json', incomplete)}
            env['STAR_REVIEW_SHA256'] = write(review, dict(inputs, sources=sources))['sha256']
            invoke('freeze.py', review, plan, error='Incomplete prior-use inventory')
            rejected = {
                key: {'reject': 'confirmed_gap', 'report_sha256': hashed(key)}
                for key in screening.read(root / 'strain.json')
            }
            sources = inputs['sources'] | {'strain': write(root / 'failed.json', rejected)}
            env['STAR_REVIEW_SHA256'] = write(review, dict(inputs, sources=sources))['sha256']
            invoke('freeze.py', review, plan, error='Only 0 qualified groups')
            env['STAR_REVIEW_SHA256'] = write(review, inputs)['sha256']
            invoke('prepare.py', '0')
            manifest = data / events[0]['id'] / 'manifest.json'
            self.assertEqual(
                screening.read(manifest)['injection']['raw_waveform_sha256'], events[0]['injection_sha']
            )
            manifests = {row['id']: hashed(row['id']) for row in events}
            manifests[events[0]['id']] = policy.sha(manifest)

            def bind(**extra):
                record = {
                    'scope': policy.SCOPE,
                    'review': {'path': review.name, 'sha256': policy.sha(review)},
                    'cohort_sha256': policy.sha(plan),
                    'verified_noise_and_blip_groups': manifests,
                }
                env['STAR_EXCLUSIONS_SHA256'] = write(audit, record | extra)['sha256']

            bind(held_out_waveform_hashes=['invalid'])
            invoke(wrapper, '--local-check', error='AssertionError')
            bind()
            invoke(wrapper, '--local-check', error=events[1]['id'] + '/manifest.json')
            invoke('prepare.py', '0', error='FileExistsError')
            self.assertFalse(run.exists())
            original = plan.read_bytes()
            for key, value in [
                ('scope', 'blind'),
                ('events', events[:999]),
                ('events', [dict(events[0], injection_sha=events[1]['injection_sha']), *events[1:]]),
            ]:
                plan.write_text(freeze.serialize(cohort | {key: value}))
                plan.with_suffix('.sha256').write_text(policy.sha(plan))
                bind()
                invoke(
                    wrapper, '--preflight', error='999 matching' if len(value) == 999 else 'Frozen assignments'
                )
            plan.write_bytes(original)
            plan.with_suffix('.sha256').write_text(policy.sha(plan))
            bind()
            loaded = root / 'models/blip-vae/model.h5'
            loaded.write_bytes(b'changed')
            invoke(wrapper, '--preflight', error='Loaded checkpoint mismatch')
            shutil.copy(root / 'priors/blip-vae5-seed0.h5', loaded)
            self.assertFalse(run.exists())
            run.mkdir()
            write(run / 'launch-ready.json', {'inventory.json': hashed('wrong')})
            for name in ('config.json', 'inventory.json'):
                write(run / name, {})
            for mode in ('--check', '--launch'):
                invoke(wrapper, mode, error='Invalid preflight seal')
            groups = [event['id'] for event in events]
            cases = [f'{group}_{label}' for group in groups for label in cohort['classes']]
            inv = write(
                run / 'inventory.json',
                {
                    'fixture': False,
                    'scope': policy.SCOPE,
                    'groups': groups,
                    'cases': cases,
                    'cohort_sha256': policy.sha(plan),
                    'exclusions_sha256': policy.sha(audit),
                    'manifests': manifests,
                },
            )
            pins = screening.read(package / 'qualification.json')
            package_hashes = {name: policy.sha(package / name) for name in policy.package_hashes()}
            config = write(
                run / 'config.json',
                {
                    'priors': pins['priors'],
                    'cohort': policy.sha(plan),
                    'groups': groups,
                    'inventory': inv['sha256'],
                    'source_sha256': pins['source_sha256'],
                    'driver': package_hashes['run.py'],
                    'package': package_hashes,
                    'weights': cohort['weights'],
                    'band': cohort['band'],
                    'roll_off': 0.4,
                    'versions': pins['versions'],
                    'starccato_jax': '0.5.0',
                    'scope': policy.SCOPE,
                },
            )
            write(run / 'launch-ready.json', {ref['path']: ref['sha256'] for ref in (inv, config)})
            self.assertEqual(invoke('production.py', 'cases', run, '999').splitlines(), cases[-3:])
            invoke('production.py', 'cases', run, '1000', error='Usage:')
            invoke(wrapper, '--check', error=events[1]['id'] + '/manifest.json')
            (run / 'config.json').write_text('{}')
            invoke(wrapper, '--launch', error='Invalid preflight seal')


def write_search(path, streams):
    index = {}
    for key, item in streams.items():
        info = item.copy()
        live = {'stream': key, 'searched': info.pop('searched'), 'gaps': info.pop('gaps')}
        info['livetime'] = write(path.parent / f'{key}-live.json', live)
        info['triggers'] = write(path.parent / f'{key}-hits.json', {'stream': key, 'rows': item['triggers']})
        index[key] = info
    return write(path, index)


def searches():
    return {
        f'{era}_{det}': {
            'search': 'Omicron',
            'era': era,
            'channel': det + ':synthetic',
            'release': 'test',
            'config': 'test',
            'clustering': 'none',
            'gps_precision': 'ns',
            'complete': True,
            'unfiltered_by_class': True,
            'includes_crossing_triggers': True,
            'threshold': 7,
            'frequency_hz': [10, 2048],
            'searched': [[1, 2000000000]],
            'gaps': [],
            'triggers': [[1, 2, 3, 7]],
        }
        for det, era in product(screening.DETS, ('O3a', 'O3b'))
    }


def synthetic(root, package):
    from gwpy.timeseries import TimeSeries

    from starccato_lvk.acquisition.io.strain_loader import load_analysis_chunk_and_psd

    rng = np.random.default_rng(123)
    priors = root / 'priors'
    priors.mkdir()
    rows = [
        {
            'det': det,
            'gps': 500 + index,
            'id': f'{det}:{500 + index}',
            'start': 400,
            'end': 900,
            'source': 'blip_train' if index < 10 else 'blip_validation',
        }
        for index, det in enumerate(screening.DETS * 6)
    ]
    sources = [{'event_id': row['id'], 'ifo': row['det']} for row in rows]
    history = {'blip_sources': sources, 'records': rows, 'exact_excluded_gps': [], 'legacy_file_hashes': {}}
    split, bank, training = {'sources': sources}, {}, {}
    for name, label in [('train', 'train'), ('val', 'validation')]:
        ids = [row['id'] for row in rows if row['source'] == 'blip_' + label]
        split[label + '_event_ids'] = ids
        bank[name + '_groups'] = np.repeat(ids, 2)
        values = rng.normal(size=(2 * len(ids), 16))
        values[1::2] = -values[::2]
        bank[name] = values
        array = values.astype('f4')
        header = array.dtype.str.encode() + json.dumps(array.shape).encode()
        training[label + '_sha256'] = hashlib.sha256(header + array.tobytes()).hexdigest()
    np.savez(root / 'grouped.npz', split_metadata=json.dumps(split), **bank)
    train = bank['train'].astype('f4').astype(float)
    mean = train.mean(axis=0)
    _, singular, vectors = np.linalg.svd(train - mean, full_matrices=False)
    np.savez(priors / 'blip-pca8.npz', mean=mean, basis=vectors[:8].T * (singular[:8] / np.sqrt(19)))
    with h5py.File(priors / 'blip-vae5-seed0.h5', 'w') as model:
        model['artifact_metadata'] = json.dumps({'training_data': dict(training, split_provenance=split)})
    protocol = screening.read(package / 'protocol-template.json')
    qualified = screening.read(package / 'qualification.json')
    for key, name in policy.MODELS.items():
        if name.startswith('ccsne'):
            (priors / name).write_text(name)
        if name.endswith('.h5'):
            folder = root / 'models' / (name.split('-')[0] + '-vae')
            folder.mkdir(parents=True)
            shutil.copy(priors / name, folder / 'model.h5')
        qualified['priors'][name] = protocol['models'][key]['sha256'] = policy.sha(priors / name)
    pins = qualified['priors']
    selection = {
        'split': split,
        'selected_vae': {'seed': 0, 'model_sha256': pins['blip-vae5-seed0.h5']},
        'pca': [{'rank': 8, 'sha256': pins['blip-pca8.npz']}],
    }
    raw = rng.normal(size=(1764, 512))
    np.savez(root / 'bank.npz', data=raw)
    raw = raw[np.random.RandomState(0).permutation(1764)]
    raw = (raw - raw.mean(1, keepdims=True)) / raw.std(1, keepdims=True)
    with (root / 'waveforms.csv').open('w') as wave, (root / 'outer-audit.csv').open('w') as outer:
        writer, audit = csv.writer(wave), csv.writer(outer)
        writer.writerow(['split', 'split_row', 'physical_group', 'injection_sha'])
        audit.writerow(
            ['validation_index', 'physical_group', 'previous_tuning', 'clean', 'fit_group', 'dev_group']
        )
        for index, array in enumerate(raw):
            offset = index - 1411
            key = str(index if offset < 0 else offset)
            if offset >= 14:
                key = 'outer' + key
            writer.writerow(
                [
                    'train' if index < 1129 else 'dev' if offset < 0 else 'outer',
                    offset,
                    key,
                    hashlib.sha256(array.tobytes()).hexdigest(),
                ]
            )
            if offset >= 0:
                audit.writerow([offset, key, 1, 0, int(offset < 14), 0])
    hashes = {'train_hash': hashed('fit'), 'dev_hash': hashed('dev')}
    write(
        root / 'wave-report.json',
        {
            'actual_loader_equal': True,
            'frozen': hashes,
            'artifacts': pins,
            'study_hash': {'train': hashes['train_hash'], 'dev': hashes['dev_hash']},
        },
    )
    pool, catalogs, strain = {}, {}, {}
    with (root / 'screen.jsonl').open('w') as screen, (root / 'veto-intervals.csv').open('w') as veto:
        writer = csv.writer(veto)
        writer.writerow(['candidate_id', 'detector', 'background_start_inclusive', 'background_end_inclusive'])
        for index in range(1261):
            era, host = ('O3a', 'O3b')[index % 2], screening.DETS[index % 4 // 2]
            identity = f'{era}_{host}_{index}'
            catalogs[f'{host}_{era}.csv'] = hashed(era + host)
            gps = 1200000000.25 + index * 300
            row = {
                'candidate_id': identity,
                'era': era,
                'host': host,
                'catalog_row': index,
                'gps': gps,
                'background_gps': gps - 100,
                'proposed_id': f"{host}_{index + (screening.OFFSET[host] if era == 'O3b' else 0)}",
                'gravityspy_id': identity,
                'snr': 15,
                'peak_frequency': 400,
                'confidence': 0.98,
                'duration': 0.25,
                'issues': {} if index < 1136 else {'roc100': True},
            }
            screen.write(json.dumps(row) + '\n')
            for det in screening.DETS:
                writer.writerow([identity, det, gps - 169, gps - 95])
            if not row['issues']:
                pool[identity] = row
                strain[identity] = {
                    det + '_' + role: dict(
                        gps=epoch,
                        **{
                            field + '_sha256': hashed(identity + det + role + field)
                            for field in ('raw', 'chunk', 'psd', 'full')
                        },
                    )
                    for det in screening.DETS
                    for role, epoch in [('real', gps), ('noise', gps - 100)]
                }
    write(root / 'screen-summary.json', {'files': catalogs})
    ordered = sorted(pool, key=lambda key: freeze.priority('pool', key))
    first = min(ordered[1:1001], key=lambda key: freeze.priority('assign', key))
    with h5py.File(root / 'crops.h5', 'w') as crops:
        for name, record in strain[first].items():
            samples = rng.normal(size=71 * 4096) * 1e-21
            crops[first + '/' + name] = samples
            gps = record['gps']
            series = TimeSeries(samples, t0=np.floor(gps) - 67, sample_rate=4096)
            chunk, psd, full = load_analysis_chunk_and_psd(
                gps, detector=name[:2], require_cat3=False, data_fetcher=series.crop
            )
            for field, values in [
                ('raw', samples),
                ('chunk', chunk.value),
                ('psd', psd.value),
                ('full', full.value),
            ]:
                record[field + '_sha256'] = hashlib.sha256(values.tobytes()).hexdigest()
    write(root / 'history.json', history)
    gps = pool[ordered[0]]['gps']
    donor = {'det': 'L1', 'gps': gps + 120, 'start': gps - 10, 'end': gps + 130, 'id': 'long donor'}
    evidence = write(root / 'prior.json', rows)
    qualified['availability_sha256'] = evidence['sha256']
    inventories = {
        key: write(
            root / key,
            {
                'scope': key,
                'provenance': 'synthetic',
                'coverage': 'complete',
                'evidence': evidence,
                'records': rows + ([donor] if key == 'shifted_donors' else []),
            },
        )
        for key in screening.HISTORY
    }
    index = {'inventories': inventories, 'legacy': {'data_availability.json': evidence}}
    qualified['baseline'] = {name: policy.sha(root / name) for name in qualified['baseline']}
    write(package / 'qualification.json', qualified)
    write(package / 'protocol-template.json', protocol)
    return {
        'scope': policy.SCOPE,
        'deadline_utc': '2026-12-16T00:00:00Z',
        'sources': {
            'blip_plan': write(root / 'training.json', {'source_sha256': policy.sha(root / 'grouped.npz')}),
            'blip_bank': {'path': 'grouped.npz', 'sha256': policy.sha(root / 'grouped.npz')},
            'blip_train_and_selection': write(root / 'selection.json', selection),
            'historical_data': write(root / 'historical.json', index),
            'omicron': write_search(root / 'search.json', searches()),
            'strain': write(root / 'strain.json', strain),
        },
    }


if __name__ == '__main__':
    unittest.main()
