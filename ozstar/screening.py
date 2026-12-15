"""Validate the private baseline and reviewed supplements before selection."""

import csv
import hashlib
import json
import math
import os
import re
from bisect import bisect_right
from collections import Counter
from decimal import Decimal
from pathlib import Path

import h5py
import numpy as np
from policy import MODELS, PROTOCOL, QUALIFIED, SCOPE, model_pins, sha

DETS = ('H1', 'L1')
OFFSET = {'H1': 80763, 'L1': 127500}
HISTORY = {
    'frozen',
    'shifted_donors',
    'grouped_fidelity',
    'local_ppc',
    'stratified',
    'conditioning',
    'noise_pool',
    'v043_ff',
    'rejected_and_fetched',
    'blip_training',
}


def unique(pairs):
    result = dict(pairs)
    assert len(result) == len(pairs), 'Duplicate JSON key'
    return result


def read(path, **kwargs):
    return json.loads(path.read_text(), object_pairs_hook=unique, **kwargs)


def digest(value):
    assert re.fullmatch('[0-9a-f]{64}', value) and len(set(value)) > 1, 'Invalid SHA-256'
    return value


def checked(root, ref):
    assert set(ref) == {'path', 'sha256'} and not Path(ref['path']).is_absolute()
    path = (root / ref['path']).resolve(strict=True)
    assert path.is_relative_to(root.resolve()) and path.stat().st_size > 0
    assert sha(path) == digest(ref['sha256']), f'Evidence mismatch: {path.name}'
    return path


def baseline(root):
    for name, expected in QUALIFIED['baseline'].items():
        assert sha(root / name) == expected, f'Baseline changed: {name}'
    report = read(root / 'wave-report.json')
    assert report['actual_loader_equal'] is True
    for name, pin in QUALIFIED['priors'].items():
        assert {value for path, value in report['artifacts'].items() if Path(path).name == name} == {pin}
    for split in ('train', 'dev'):
        assert report['study_hash'][split] == report['frozen'][split + '_hash']
    with (root / 'waveforms.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert Counter(row['split'] for row in rows) == {'train': 1129, 'dev': 282, 'outer': 353}
    prior = {row['physical_group'] for row in rows if row['split'] != 'outer'}
    waves = {}
    with (root / 'outer-audit.csv').open() as stream:
        outer = [row for row in rows if row['split'] == 'outer']
        for index, (row, audit) in enumerate(zip(outer, csv.DictReader(stream), strict=True)):
            key = row['physical_group']
            assert row['split_row'] == audit['validation_index'] == str(index)
            assert audit['physical_group'] == key and audit['previous_tuning'] == '1' and audit['clean'] == '0'
            assert (key in prior) == ('1' in (audit['fit_group'], audit['dev_group']))
            if key not in prior:
                waves[key] = (index, digest(row['injection_sha']))
    assert len(waves) == len({pair[1] for pair in waves.values()}) == 339
    pool = {}
    catalogs = read(root / 'screen-summary.json')['files']
    for line in (root / 'screen.jsonl').read_text().splitlines():
        row = json.loads(line)
        host, era, raw = row['host'], row['era'], row['catalog_row']
        identity = row['candidate_id']
        assert identity == f'{era}_{host}_{raw}' and identity not in pool
        assert era in ('O3a', 'O3b') and host in DETS and row['background_gps'] == row['gps'] - 100
        assert row['confidence'] >= 0.9 and row['duration'] >= 0.125
        row['catalog_sha256'] = catalogs[f'{host}_{era}.csv']
        row['synthetic_row'] = raw + (OFFSET[host] if era == 'O3b' else 0)
        assert row['proposed_id'] == f"{host}_{row['synthetic_row']}"
        pool[identity] = row
    assert len(pool) == len({row['proposed_id'] for row in pool.values()}) == 1261
    with (root / 'veto-intervals.csv').open() as stream:
        requests = list(csv.DictReader(stream))
    assert len(requests) == len({(row['candidate_id'], row['detector']) for row in requests}) == 2522
    for request in requests:
        row = pool[request['candidate_id']]
        assert request['detector'] in DETS
        start = Decimal(request['background_start_inclusive'])
        end = Decimal(request['background_end_inclusive'])
        assert (float(start), float(end)) == (row['gps'] - 169, row['gps'] - 95)
        row['veto'] = (start, end)
    eligible = {key: row for key, row in pool.items() if not set(row['issues']) - {'diagnostic_below_8'}}
    assert len(eligible) == 1136
    return waves, eligible


def grouped_blips(files, assets, history):
    plan = read(files['blip_plan'])
    selection = read(files['blip_train_and_selection'])
    assert plan['source_sha256'] == sha(files['blip_bank'])
    pins = QUALIFIED['priors']
    best = selection['selected_vae']
    assert best['seed'] == 0 and best['model_sha256'] == pins[MODELS['blip_vae']]
    assert [row['sha256'] for row in selection['pca'] if row['rank'] == 8] == [pins[MODELS['blip']]]
    with h5py.File(assets / 'priors' / MODELS['blip_vae']) as model:
        training = json.loads(model['artifact_metadata'][()])['training_data']
    with np.load(files['blip_bank']) as bank:
        split = json.loads(str(bank['split_metadata']))
        assert split == selection['split'] == training['split_provenance']
        assert split['sources'] == history['blip_sources']
        for name, label in [('train', 'train'), ('val', 'validation')]:
            ids = split[label + '_event_ids']
            assert set(ids) == {row['id'] for row in history['records'] if row['source'] == 'blip_' + label}
            assert bank[name + '_groups'].tolist() == np.repeat(ids, 2).tolist()
            values = bank[name]
            assert len(values) == 2 * len(ids) and np.isfinite(values).all()
            np.testing.assert_array_equal(values[::2], -values[1::2])
            expected = training[label + '_sha256']
            for array in (values, values.astype('f4')):
                header = array.dtype.str.encode() + json.dumps(array.shape).encode()
                if hashlib.sha256(header + array.tobytes()).hexdigest() == expected:
                    if name == 'train':
                        train = array.astype(float)
                    break
            else:
                raise ValueError('Grouped blip data differ from checkpoint')
    mean = train.mean(axis=0)
    _, singular, vectors = np.linalg.svd(train - mean, full_matrices=False)
    basis = vectors[:8].T * (singular[:8] / math.sqrt(len(train) - 1))
    with np.load(assets / 'priors' / MODELS['blip']) as pca:
        signs = np.sign((basis * pca['basis']).sum(axis=0))
        np.testing.assert_allclose(mean, pca['mean'], atol=1e-12, rtol=1e-9)
        np.testing.assert_allclose(basis * signs, pca['basis'], atol=1e-12, rtol=1e-9)


def number(value):
    assert type(value) in (float, int, Decimal) and math.isfinite(value), 'Invalid numeric evidence'
    return value


def history_intervals(files, root):
    history = read(root / 'history.json')
    grouped_blips(files, Path(os.environ['STAR_ASSETS']), history)
    index = read(files['historical_data'])
    extra = index['inventories']
    assert set(extra) == HISTORY, 'Incomplete prior-use inventory'
    legacy = history['legacy_file_hashes'] | {'data_availability.json': QUALIFIED['availability_sha256']}
    assert set(index['legacy']) == set(legacy), 'Unresolved legacy sources'
    supersets = set()
    records = list(history['records'])
    for scope, ref in extra.items():
        source = read(checked(root, ref))
        assert source['scope'] == scope and source['coverage'] in ('complete', 'conservative_superset')
        assert source['provenance'].strip() and source['records']
        checked(root, source['evidence'])
        if source['coverage'] == 'conservative_superset':
            supersets.add(scope)
        assert {row['det'] for row in source['records']} == set(DETS), scope
        if scope == 'blip_training':
            for item in history['blip_sources']:
                assert any(
                    record['id'] == item['event_id']
                    and record['det'] == item['ifo']
                    and int(record['gps']) == int(item['event_id'].split(':')[1])
                    for record in source['records']
                ), 'Missing grouped blip source'
        records.extend(source['records'])
    for name, ref in index['legacy'].items():
        if isinstance(ref, str):
            assert ref in supersets, f'No conservative coverage for {name}'
        else:
            assert sha(checked(root, ref)) == legacy[name], name
    excluded = {det: [] for det in DETS}
    for row in records:
        start, gps, end = map(number, (row['start'], row['gps'], row['end']))
        assert row['id'].strip() and 0 < start <= gps - 67 and end >= gps + 3
        excluded[row['det']].append((start, end))
    for det, gps in history['exact_excluded_gps']:
        excluded[det].append((gps - 67, gps + 3))
    return excluded


def covers(intervals, left, right):
    index = bisect_right(intervals, (left, Decimal('Infinity'))) - 1
    return index >= 0 and intervals[index][1] > right


def omicron(path):
    streams = read(path, parse_float=Decimal)
    assert set(streams) == {f'{era}_{det}' for era in ('O3a', 'O3b') for det in DETS}
    result = {}
    for key, stream in streams.items():
        assert stream['channel'].startswith(key[-2:] + ':') and stream['era'] == key[:3]
        assert stream['search'] == 'Omicron' and stream['complete'] is True
        assert all(stream[field].strip() for field in ('release', 'config', 'clustering', 'gps_precision'))
        assert stream['unfiltered_by_class'] is True and stream['includes_crossing_triggers'] is True
        assert 0 < number(stream['threshold']) <= 8
        low, high = map(number, stream['frequency_hz'])
        assert 0 <= low <= 10 and high >= 2048
        triggers = read(checked(path.parent, stream['triggers']), parse_float=Decimal)
        live = read(checked(path.parent, stream['livetime']), parse_float=Decimal)
        assert triggers['stream'] == live['stream'] == key
        searched, gaps, hits = [], [], []
        for field, intervals in [('searched', searched), ('gaps', gaps)]:
            assert isinstance(live[field], list)
            for start, end in live[field]:
                assert 0 < number(start) < number(end)
                assert not intervals or intervals[-1][1] < start, 'Supply sorted merged intervals'
                intervals.append((start, end))
        rows = triggers['rows']
        assert searched and isinstance(rows, list) and rows, 'Missing Omicron stream or livetime'
        for trigger in rows:
            start, peak, end, snr = map(number, trigger)
            assert 0 < start <= peak <= end and snr >= stream['threshold']
            assert covers(searched, peak, peak) and not covers(gaps, peak, peak), 'Unsearched trigger peak'
            if snr >= 8:
                hits.append((start, end))
        merged = []
        for start, end in sorted(hits):
            if merged and merged[-1][1] >= start:
                end = max(end, merged[-1][1])
                start = merged.pop()[0]
            merged.append((start, end))
        result[key] = searched, gaps, merged
    return result


def vetoed(row, streams):
    left, right = row['veto']
    hit = False
    for det in DETS:
        searched, gaps, hits = streams[f"{row['era']}_{det}"]
        assert covers(searched, left, right), 'Incomplete searched livetime'
        assert not any(start <= right and end >= left for start, end in gaps), 'Omicron gap'
        index = bisect_right(hits, (right, Decimal('Infinity'))) - 1
        hit |= index >= 0 and hits[index][1] >= left
    return hit


def review_inputs(path, expected):
    assert sha(path) == digest(expected), 'Unreviewed evidence index'
    review = read(path)
    assert set(review) == {'scope', 'deadline_utc', 'sources'} and review['scope'] == SCOPE
    root = path.parent
    files = {name: checked(root, ref) for name, ref in review['sources'].items()}
    assert set(files) == {
        'blip_plan',
        'blip_train_and_selection',
        'blip_bank',
        'historical_data',
        'omicron',
        'strain',
    }
    model_pins(Path(os.environ['STAR_ASSETS']), PROTOCOL)
    waves, pool = baseline(root)
    return (
        waves,
        pool,
        history_intervals(files, root),
        omicron(files['omicron']),
        read(files['strain']),
        review['deadline_utc'],
    )
