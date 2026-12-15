"""Verify current inputs against the packed preflight seal and resolve a task."""

import os
import re
import sys
from pathlib import Path

from policy import (
    HERE,
    PROTOCOL,
    QUALIFIED,
    SCOPE,
    SIZE,
    model_pins,
    package_hashes,
    sha,
)
from screening import checked, digest, read


def exclusions(path, plan):
    assert sha(path) == os.environ['STAR_EXCLUSIONS_SHA256'], 'Unreviewed exclusion audit'
    audit = read(path)
    assert set(audit) == {'scope', 'cohort_sha256', 'review', 'verified_noise_and_blip_groups'}
    assert audit['scope'] == SCOPE and audit['cohort_sha256'] == sha(plan)
    review = checked(path.parent, audit['review'])
    return review, audit['verified_noise_and_blip_groups']


def inventory(plan, cohort, audit, manifests):
    groups = [event['id'] for event in cohort['events']]
    assert len(groups) == len(set(groups)) == SIZE and set(groups) == set(manifests)
    for group in groups:
        assert re.fullmatch(r'(H1|L1)_[0-9]+', group) and digest(manifests[group])
    cases = [f'{group}_{category}' for group in groups for category in PROTOCOL['classes']]
    assert len(set(cases)) == 3000
    return {
        'cohort_sha256': sha(plan),
        'fixture': False,
        'groups': groups,
        'cases': cases,
        'manifests': manifests,
        'scope': SCOPE,
        'exclusions_sha256': sha(audit),
    }


def checked_groups(root):
    seal = read(root / 'launch-ready.json')
    if seal != {name: sha(root / name) for name in ('config.json', 'inventory.json')}:
        raise ValueError('Invalid preflight seal')
    plan = Path(os.environ['STAR_DATA']).parent / 'cohort.json'
    audit = Path(os.environ['STAR_EXCLUSIONS'])
    review, manifests = exclusions(audit, plan)
    cohort = read(plan)
    assert sha(plan) == plan.with_suffix('.sha256').read_text().strip()
    assert cohort['scope'] == SCOPE and cohort['review_sha256'] == sha(review)
    assert cohort['baseline'] == QUALIFIED['baseline']
    assert all(cohort[key] == value for key, value in PROTOCOL.items())
    expected = inventory(plan, cohort, audit, manifests)
    recorded = read(root / 'inventory.json')
    assert recorded['fixture'] is False and recorded == expected, 'Inventory differs from reviewed cohort'
    pins = model_pins(Path(os.environ['STAR_ASSETS']), cohort)
    assert read(root / 'config.json') == {
        'priors': pins,
        'cohort': sha(plan),
        'groups': expected['groups'],
        'inventory': seal['inventory.json'],
        'source_sha256': QUALIFIED['source_sha256'],
        'driver': sha(HERE / 'run.py'),
        'package': package_hashes(),
        'weights': cohort['weights'],
        'band': cohort['band'],
        'roll_off': cohort['roll_off'],
        'versions': QUALIFIED['versions'],
        'starccato_jax': '0.5.0',
        'scope': SCOPE,
    }, 'Preflight config changed'
    return expected['groups'], PROTOCOL['classes']


if __name__ == '__main__':
    mode, path, *args = sys.argv[1:]
    groups, cases = checked_groups(Path(path))
    if mode == 'check' and not args:
        print('Production seal verified: 1,000 groups / 3,000 cases')
    elif mode == 'cases' and len(args) == 1 and 0 <= int(args[0]) < SIZE:
        print(*(f'{groups[int(args[0])]}_{cat}' for cat in cases), sep='\n')
    else:
        raise SystemExit('Usage: production.py check RUN | cases RUN INDEX')
