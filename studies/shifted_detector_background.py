"""Construct explicitly synthetic detector pairs without coincident duty time."""
import hashlib
from pathlib import Path
import shutil

import h5py
import numpy as np


def nearest_available_time(target, segments, forbidden=()):
    """Nearest integer-second shift covering acquisition + PSD, no score cuts.

    Conservative bounds round out the loader's [target-66.5, target+2.5]
    request. Exclude overlapping 4-second analysis windows already selected
    for another class of the same detector/event. Ties prefer earlier data.
    """
    candidates = []
    for start, end in segments:
        lo, hi = int(np.ceil(start + 67 - target)), int(np.floor(end - 3 - target))
        if lo > hi:
            continue
        choices = [lo, hi, min(hi, max(lo, 0))]
        for centre in forbidden:
            choices += [int(np.floor(centre - 4 - target)), int(np.ceil(centre + 4 - target))]
        for shift in choices:
            source = target + shift
            if lo <= shift <= hi and all(abs(source - c) >= 4 for c in forbidden):
                candidates.append((abs(shift), shift))
    if not candidates:
        raise ValueError('No available donor interval covers analysis and PSD windows')
    return float(target + min(candidates)[1])


def plan_sources(event, availability):
    """Keep the host blip; pick other windows by availability alone."""
    result = {'real_glitch': {}, 'noise': {}}
    for detector in ['H1', 'L1']:
        used = []
        for category, offset in [('real_glitch', 0), ('noise', 100)]:
            target = event['gps'] - offset
            source = (target if category == 'real_glitch' and detector == event['host']
                      else nearest_available_time(target, availability[detector], used))
            result[category][detector] = {'source_gps': source, 'analysis_gps': target,
                                         'source_minus_analysis_seconds': source - target,
                                         'shifted': source != target}
            used.append(source)
    return result


def rebase_bundle(source, destination, analysis_gps):
    """Copy samples/PSD exactly; express timestamps at the synthetic epoch."""
    source, destination = Path(source), Path(destination)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if destination.exists():
        with h5py.File(destination) as f:
            assert f.attrs['source_bundle_sha256'] == digest
            assert f.attrs['trigger_time'] == analysis_gps
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    with h5py.File(destination, 'r+') as f:
        original = float(f.attrs['trigger_time'])
        delta = analysis_gps - original
        f.attrs['source_trigger_time'] = original
        f.attrs['source_bundle_path'] = str(source.resolve())
        f.attrs['source_bundle_sha256'] = digest
        f.attrs['source_minus_analysis_seconds'] = -delta
        f.attrs['synthetic_detector_pair'] = True
        f.attrs['trigger_time'] = analysis_gps
        for key in ['strain', 'full_strain']:
            if key in f:
                f[key].attrs['source_t0'] = float(f[key].attrs['t0'])
                f[key].attrs['t0'] = float(f[key].attrs['t0']) + delta
    return destination


def prepare_sources(event, out):
    from real_noise_io import build_bundle
    bundles = {}
    for category, detectors in event['data_sources'].items():
        bundles[category] = {}
        for detector, choice in detectors.items():
            source = build_bundle(choice['source_gps'], out / 'sources' / category / detector, detector)
            target = out / 'synthetic' / category / detector / f"analysis_bundle_{int(choice['analysis_gps'])}.hdf5"
            bundles[category][detector] = str(rebase_bundle(source, target, choice['analysis_gps']).resolve())
    return bundles
