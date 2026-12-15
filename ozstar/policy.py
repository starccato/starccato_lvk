"""Shared pins for the packed driver, offline gates and seal reader."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

if not __debug__:
    raise RuntimeError('Production checks require Python assertions enabled')

HERE = Path(__file__).resolve().parent
QUALIFIED = json.loads((HERE / 'qualification.json').read_text())
PROTOCOL = json.loads((HERE / 'protocol-template.json').read_text())
SCOPE = 'richers-selection-exposed-v1'
SIZE = 1000
MODELS = {
    'pca': 'ccsne-pca8.npz',
    'vae': 'ccsne-vae-seed1.h5',
    'blip': 'blip-pca8.npz',
    'blip_vae': 'blip-vae5-seed0.h5',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fit_seed(group, category, kind, term, repeat, refinement):
    return (
        600000
        + 10000 * group
        + 1000 * category
        + 100 * kind
        + 10 * term
        + repeat
        + PROTOCOL['refinement_seed_offset'] * refinement
    )


def check_versions():
    for name, expected in (QUALIFIED['versions'] | {'starccato-jax': '0.5.0'}).items():
        assert version(name) == expected, f'{name}: expected {expected}, got {version(name)}'


def model_pins(assets, plan, fixture=False):
    declared = plan['models']
    if fixture:
        declared = {'blip_vae': PROTOCOL['models']['blip_vae'], **declared}
    assert set(declared) == set(MODELS), 'Expected four declared priors'
    pins = {name: declared[key]['sha256'] for key, name in MODELS.items()}
    assert pins == QUALIFIED['priors'], 'Model pins differ from qualification'
    for name, digest in pins.items():
        assert sha(assets / 'priors' / name) == digest, name
    for family, key in [('ccsne', 'vae'), ('blip', 'blip_vae')]:
        loaded = assets / 'models' / f'{family}-vae' / 'model.h5'
        assert sha(loaded) == pins[MODELS[key]], f'Loaded checkpoint mismatch: {family}'
    return pins


def package_hashes():
    return {
        path.name: sha(path)
        for path in HERE.iterdir()
        if path.suffix in {'.py', '.sh', '.sbatch', '.json', '.txt'}
    }
