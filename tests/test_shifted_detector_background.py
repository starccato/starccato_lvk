import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studies'))
from shifted_detector_background import nearest_available_time, plan_sources, rebase_bundle


def test_sources_keep_real_host_and_avoid_reusing_donor_analysis():
    event = {'gps': 1000.25, 'host': 'H1'}
    plan = plan_sources(event, {'H1': [[700, 1100]], 'L1': [[1200, 1400]]})
    assert plan['real_glitch']['H1']['source_gps'] == 1000.25
    assert plan['noise']['H1']['source_gps'] == 900.25
    a, b = [plan[c]['L1']['source_gps'] for c in ['real_glitch', 'noise']]
    assert a - 67 >= 1200 and b + 3 <= 1400
    assert abs(a - b) >= 4
    assert a % 1 == .25 and b % 1 == .25
    assert nearest_available_time(1000.25, [[700, 1100]]) == 1000.25
    with pytest.raises(ValueError, match='No available donor'):
        nearest_available_time(1000, [[1200, 1210]])


def test_rebase_preserves_samples_psd_and_relative_time(tmp_path):
    source, destination = tmp_path / 'source.h5', tmp_path / 'pair.h5'
    with h5py.File(source, 'w') as f:
        f.attrs['trigger_time'] = 2000.25
        for key, epoch in [('strain', 1998.25), ('full_strain', 1933.25)]:
            g = f.create_group(key)
            g.create_dataset('values', data=np.arange(16, dtype=float))
            g.attrs['t0'], g.attrs['dt'] = epoch, 1 / 4096
        f.create_dataset('psd/values', data=np.arange(1, 9))
    rebase_bundle(source, destination, 1000.25)
    with h5py.File(source) as original, h5py.File(destination) as copied:
        for key in ['strain/values', 'full_strain/values', 'psd/values']:
            np.testing.assert_array_equal(original[key][:], copied[key][:])
        assert original.attrs['trigger_time'] == 2000.25
        assert copied.attrs['source_trigger_time'] == 2000.25
        assert copied.attrs['trigger_time'] == 1000.25
        assert copied['strain'].attrs['t0'] == 998.25
        assert copied['full_strain'].attrs['t0'] == 933.25
        assert copied['strain'].attrs['dt'] == original['strain'].attrs['dt']
    assert rebase_bundle(source, destination, 1000.25) == destination
