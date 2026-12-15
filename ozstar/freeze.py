"""Reproducible pre-score lottery. Never replace an unresolved or frozen group."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

from policy import PROTOCOL, QUALIFIED, SIZE, sha
from screening import DETS, baseline, digest, review_inputs, vetoed

LEVELS = (4, 6, 8, 12, 16)


def priority(domain, key):
    return hashlib.sha256(f"{PROTOCOL['seed']}|{domain}|{key}".encode()).digest(), key


def uniform(domain, key):
    bits = int.from_bytes(priority(domain, key)[0][:8], 'big') >> 11
    return bits / 2**53


def select(pool, excluded, streams, strain):
    selected, outcomes, seen = {}, {}, set()
    for identity in sorted(pool, key=lambda key: priority('pool', key)):
        row = pool[identity]
        times = (row['gps'], row['background_gps'])
        if any(
            start <= gps + 3 and end >= gps - 67
            for gps in times
            for det in DETS
            for start, end in excluded[det]
        ):
            outcomes[identity] = 'history'
        elif vetoed(row, streams):
            outcomes[identity] = 'omicron'
        elif len(selected) == SIZE:
            outcomes[identity] = 'reserve'
        else:
            windows = strain.get(identity)
            assert windows, f'Unresolved strain: {identity}'
            if 'reject' in windows:
                assert windows['reject'] in ('nonfinite', 'invalid_psd', 'confirmed_gap')
                assert set(windows) == {'reject', 'report_sha256'}
                digest(windows['report_sha256'])
                outcomes[identity] = windows['reject']
                continue
            assert set(windows) == {f'{det}_{role}' for det in DETS for role in ('real', 'noise')}
            for name, window in windows.items():
                assert set(window) == {'gps', 'raw_sha256', 'chunk_sha256', 'full_sha256', 'psd_sha256'}
                assert window['gps'] == times[int(name.endswith('_noise'))]
                for field in ('raw_sha256', 'chunk_sha256', 'full_sha256', 'psd_sha256'):
                    value = digest(window[field])
                    assert value not in seen, 'Repeated source data'
                    seen.add(value)
            selected[identity] = row
            outcomes[identity] = 'selected'
    assert len(selected) == SIZE, f'Only {len(selected)} qualified groups; require {SIZE}'
    times = sorted(row['gps'] for row in selected.values())
    assert all(later - earlier >= 170 for earlier, later in zip(times, times[1:]))
    return selected, outcomes


def assign(selected, waves):
    keys = sorted(waves, key=lambda key: priority('wave', key))
    events = []
    for rank, identity in enumerate(sorted(selected, key=lambda key: priority('assign', key))):
        row = selected[identity]
        key = keys[rank % 339]
        index, injection = waves[key]
        sources = {}
        for role, gps in [('real_glitch', row['gps']), ('noise', row['background_gps'])]:
            sources[role] = {
                det: {
                    "source_gps": gps,
                    "analysis_gps": gps,
                    "source_minus_analysis_seconds": 0.0,
                    "shifted": False,
                }
                for det in DETS
            }
        sky = {
            "ra": 2 * math.pi * uniform('ra', identity),
            "dec": math.asin(2 * uniform('dec', identity) - 1),
            "psi": math.pi * uniform('psi', identity),
            "t_c": 0.0,
        }
        events.append(
            {
                "id": row['proposed_id'],
                "candidate_id": identity,
                "era": row['era'],
                "host": row['host'],
                "raw_row": row['catalog_row'],
                "old_id": f"{row['host']}_{row['catalog_row']}",
                "catalog_row": row['synthetic_row'],
                "gps": row['gps'],
                "catalog_sha256": row['catalog_sha256'],
                "gravityspy_id": row['gravityspy_id'],
                "catalog_snr": row['snr'],
                "peak_frequency": row['peak_frequency'],
                "data_sources": sources,
                "assignment": rank,
                "physical_group": key,
                "ccsn_validation_index": index,
                "injection_sha": injection,
                "target_network_snr": LEVELS[rank % 5],
                "sky": sky,
                "arrival_offset_seconds": 0.02 * uniform('offset', identity) - 0.01,
            }
        )
    strata = Counter(f"{event['era']}_{event['host']}_{event['target_network_snr']}" for event in events)
    assert len(strata) == 20, 'Missing era/host/SNR stratum'
    return events, strata


def reconstruct(review, expected):
    waves, pool, excluded, streams, strain, deadline = review_inputs(review, expected)
    datetime.strptime(deadline, '%Y-%m-%dT%H:%M:%SZ')
    selected, outcomes = select(pool, excluded, streams, strain)
    events, strata = assign(selected, waves)
    return dict(
        PROTOCOL,
        events=events,
        strata=strata,
        outcomes=outcomes,
        deadline_utc=deadline,
        counts={category: SIZE for category in PROTOCOL['classes']},
        baseline=QUALIFIED['baseline'],
        review_sha256=expected,
    ), strain


def verify(plan, review, expected):
    assert sha(plan) == plan.with_suffix('.sha256').read_text().strip(), 'Frozen cohort changed'
    cohort, strain = reconstruct(review, expected)
    assert plan.read_text() == serialize(cohort), 'Frozen assignments or protocol changed'
    return cohort, strain


def serialize(cohort):
    return json.dumps(cohort, sort_keys=True, indent=2, allow_nan=False) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path, nargs='?')
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    if args.baseline_only and not args.out:
        waves, pool = baseline(args.input)
        print(f'{len(waves)} selection-exposed keys; {len(pool)} guarded candidates; NOT qualified')
    elif args.out and not args.baseline_only and args.out.name == 'cohort.json':
        plan, _ = reconstruct(args.input, os.environ['STAR_REVIEW_SHA256'])
        args.out.parent.mkdir(mode=0o700)
        with args.out.open('x') as stream:
            stream.write(serialize(plan))
        with args.out.with_suffix('.sha256').open('x') as stream:
            stream.write(sha(args.out) + '\n')
        print(sha(args.out), plan['strata'])
    else:
        parser.error('Use --baseline-only DIR or REVIEW NEW_ROOT/cohort.json')
