"""Optional diagnostic: high-pass buffered raw strain before the short FFT taper.

The sixth-order 50 Hz zero-phase filter is effectively unity in 300-800 Hz.
This is opt-in study code, not a changed production default.
"""
import h5py
import numpy as np
import jax.numpy as jnp
from scipy.signal import butter, sosfiltfilt, sosfreqz
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data


def filtered_chunk(path):
    with h5py.File(path) as f:
        full = np.asarray(f['full_strain/values'])
        strain = np.asarray(f['strain/values'])
        dt = float(f['strain'].attrs['dt'])
        start = int(round((float(f['strain'].attrs['t0']) - float(f['full_strain'].attrs['t0'])) / dt))
        assert start >= 0 and start + len(strain) <= len(full)
        assert np.isfinite(full).all() and np.isfinite(strain).all()
        # Injected bundles preserve an uninjected full_strain group. Install
        # the actual analyzed samples before filtering so injections survive.
        full = full.copy(); full[start:start + len(strain)] = strain
    sos = butter(6, 50, 'highpass', fs=1 / dt, output='sos')
    return sosfiltfilt(sos, full)[start:start + len(strain)]


def conditioned_prepare(*args, **kwargs):
    prep = prepare_multi_detector_data(*args, **kwargs)
    for detector, data in prep.detector_data.items():
        x = filtered_chunk(kwargs['bundle_paths'][detector])
        assert len(x) == len(data.time)
        x = x - np.mean(x)
        fd = np.fft.rfft(x * np.asarray(data.data.window)) * data.dt
        data.data.td = jnp.asarray(x)
        data.data.fd = jnp.asarray(fd)
        data.data_fd_likelihood = np.where(data.band_mask, fd, 0)
    # Returned detectors refer to the same InterferometerData objects.
    for detector in prep.detectors:
        assert detector.data is prep.detector_data[detector.name].data
    return prep


def inband_filter_error():
    sos = butter(6, 50, 'highpass', fs=4096, output='sos')
    _, response = sosfreqz(sos, worN=np.linspace(300, 800, 2001), fs=4096)
    return float(np.max(abs(abs(response) ** 2 - 1)))
