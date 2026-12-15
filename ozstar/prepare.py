"""Prepare one frozen group from reviewed local crops, never from a network fetch."""

import hashlib
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from freeze import verify
from policy import SIZE, check_versions
from screening import DETS


def array_hash(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def validation_bank():
    from starccato_jax.data import TrainValData
    from starccato_jax.data.datasets import richers_ccsne

    cache = Path(os.environ['STAR_BANK']).resolve(strict=True)
    assert cache.is_file()
    richers_ccsne.CCSNE_CACHE = str(cache)
    return np.asarray(TrainValData.load(source='ccsne', seed=0).val)


def stage_sources(event, target, windows):
    from gwpy.timeseries import TimeSeries

    from starccato_lvk.acquisition.io import strain_loader

    with h5py.File(os.environ['STAR_CROPS'], 'r') as crops:
        for role, category in [('real', 'real_glitch'), ('noise', 'noise')]:
            for det in DETS:
                name = f'{det}_{role}'
                record = windows[name]
                gps = record['gps']
                samples = crops[event['candidate_id']][name][:]
                assert samples.shape == (int(np.ceil(gps) - np.floor(gps) + 70) * 4096,)
                assert array_hash(samples) == record['raw_sha256'] and np.isfinite(samples).all()
                series = TimeSeries(samples, t0=np.floor(gps) - 67, sample_rate=4096)
                chunk, psd, full = strain_loader.load_analysis_chunk_and_psd(
                    gps, detector=det, require_cat3=False, data_fetcher=series.crop
                )
                for label, values in [('chunk', chunk), ('psd', psd), ('full', full)]:
                    assert array_hash(values.value) == record[label + '_sha256']
                path = target / 'sources' / category / f'{det}.hdf5'
                path.parent.mkdir(parents=True, exist_ok=True)
                strain_loader._write_analysis_bundle(str(path), chunk, full, psd, gps)


def main(index):
    import roc_campaign

    from starccato_lvk.acquisition.io import strain_loader

    check_versions()
    data = Path(os.environ['STAR_DATA']).absolute()
    assert data.name == 'data' and not data.is_symlink() and 0 <= index < SIZE
    plan, strain = verify(
        data.parent / 'cohort.json', Path(os.environ['STAR_REVIEW']), os.environ['STAR_REVIEW_SHA256']
    )
    event = plan['events'][index]
    target = data / event['id']
    assert array_hash(validation_bank()[event['ccsn_validation_index']]) == event['injection_sha']
    target.mkdir(parents=True)
    stage_sources(event, target, strain[event['candidate_id']])

    def no_fetch(*args, **kwargs):
        raise RuntimeError('Unexpected missing staged source')

    strain_loader.load_analysis_chunk_and_psd = no_fetch
    roc_campaign.ROOT = roc_campaign.OUT = data.parent
    roc_campaign.prepare(index)


if __name__ == '__main__':
    main(int(sys.argv[1]))
