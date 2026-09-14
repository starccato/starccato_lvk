from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np
from astropy.time import Time
from astropy.utils import iers
from gwpy.frequencyseries import FrequencySeries
from gwpy.timeseries import TimeSeries
from ..jimgw.core.single_event import detector as jim_detector
from ..jimgw.core.single_event import data as jim_data

from .constants import FLOW, FMAX
from ..acquisition.io.strain_loader import (
    load_analysis_bundle,
    load_analysis_chunk_and_psd,
)

# HPC compute nodes (e.g. OzSTAR) have no internet access; astropy's default
# IERS_Auto policy tries to download the latest UT1-UTC table on first use of
# Time.sidereal_time, which hangs/fails offline. Fall back to the IERS table
# bundled with astropy -- ample precision for antenna-pattern gmst.
iers.conf.auto_download = False


class InterferometerData(jim_data.Data):
    """Concrete Data container for interferometer time-frequency pairs."""

    def __init__(
        self,
        *,
        name: str,
        time_domain: np.ndarray,
        window: np.ndarray,
        delta_t: float,
        epoch: float,
    ) -> None:
        self.name = name
        self.delta_t = float(delta_t)
        self.epoch = float(epoch)
        self.window = jnp.asarray(window, dtype=jnp.float64)
        self.td = jnp.asarray(time_domain, dtype=jnp.float64)
        self.fd = jnp.fft.rfft(self.td * self.window) * self.delta_t


@dataclass
class DetectorTimeseries:
    """Container holding per-detector data and associated PSD objects."""

    name: str
    time: np.ndarray
    dt: float
    frequency: np.ndarray
    df: float
    data: InterferometerData
    psd: jim_data.PowerSpectrum
    psd_likelihood: np.ndarray
    data_fd_likelihood: np.ndarray
    band_mask: np.ndarray

    @property
    def strain(self) -> np.ndarray:
        return np.asarray(self.data.td)

    @property
    def windowed_strain(self) -> np.ndarray:
        return np.asarray(self.data.td * self.data.window)


@dataclass
class MultiDetPreparedData:
    """Prepared data ready for JIM likelihood construction."""

    detectors: List[jim_detector.GroundBased2G]
    detector_data: Dict[str, DetectorTimeseries]
    trigger_time: float
    duration: float
    post_trigger_duration: float
    df: float
    gmst: float
    window: np.ndarray
    roll_off: float


# Median per-bin whitened power above which we warn of a PSD/data mismatch.
# For data described by the PSD (e.g. Gaussian noise) the median is ~1; a
# localized transient leaves the median near 1 (it lifts only a few bins), so a
# threshold of 3 flags a genuine mismatch -- such as an analysis segment too
# short to whiten narrow spectral lines -- without false-positiving on signals.
WHITENED_POWER_WARN = 3.0


def whitened_band_power(det: "DetectorTimeseries") -> Dict[str, float]:
    """Per-bin whitened power ``2|d|^2 df / S`` over the analysis band.

    This is the data-quality gate for the matched-filter likelihood: if the data
    are well described by the PSD, the per-bin whitened power has mean ~1, so a
    large median signals that inner products (and therefore evidences) will be
    inflated. The classic cause is an analysis segment whose frequency resolution
    is too coarse to represent and whiten narrow instrumental lines.
    """
    mask = np.asarray(det.band_mask)
    dfd = np.asarray(det.data_fd_likelihood)[mask]
    psd = np.asarray(det.psd_likelihood)[mask]
    per_bin = 2.0 * np.abs(dfd) ** 2 / psd * det.df
    return {
        "median": float(np.median(per_bin)),
        "mean": float(np.mean(per_bin)),
        "n_bins": int(mask.sum()),
    }


DETECTOR_PRESETS = {
    name.upper(): det
    for name, det in jim_detector.get_detector_preset().items()
}


def _clone_detector(detector_name: str) -> jim_detector.GroundBased2G:
    """Return a deep copy of the named JIM detector template."""
    try:
        template = DETECTOR_PRESETS[detector_name.upper()]
    except KeyError as exc:  # pragma: no cover - defensive
        raise ValueError(
            f"Unknown detector '{detector_name}' in jimgw.core.single_event.detector."
        ) from exc
    return copy.deepcopy(template)


def _analysis_from_trigger(
    trigger_time: float, detector: str
) -> Tuple[TimeSeries, FrequencySeries, TimeSeries]:
    """Load analysis chunk, PSD, and surrounding strain for a detector."""
    return load_analysis_chunk_and_psd(
        trigger_time=trigger_time, detector=detector
    )


def _analysis_from_bundle(
    bundle_path: Path,
) -> Tuple[TimeSeries, FrequencySeries, Optional[TimeSeries], float]:
    """Load analysis products from a Starccato analysis bundle file."""
    strain, psd, metadata = load_analysis_bundle(str(bundle_path))
    trigger_time = metadata.get("trigger_time")
    full_strain = metadata.get("full_strain")
    if trigger_time is None:
        raise ValueError(
            f"Bundle '{bundle_path}' is missing 'trigger_time' metadata."
        )
    return strain, psd, full_strain, float(trigger_time)


def _crop_strain_about_trigger(
    strain: TimeSeries, trigger_time: float, duration: float
) -> TimeSeries:
    """Return exactly ``duration`` seconds centred on ``trigger_time``.

    Analysis bundles intentionally retain the longer acquisition segment used
    by the PSD/data-quality workflow.  Burst inference does not need to FFT all
    of that strain: the Starccato waveform itself is 512 samples (0.125 s at
    4096 Hz).  Cropping here keeps the stored bundle and PSD unchanged while
    putting only the requested trigger-centred interval into the likelihood.
    """
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("analysis_duration must be a finite positive number.")
    dt = float(strain.dt.value)
    n_samples_float = float(duration) / dt
    n_samples = int(round(n_samples_float))
    if n_samples < 2 or not np.isclose(
        n_samples * dt, duration, atol=dt * 1e-6
    ):
        raise ValueError(
            f"analysis_duration={duration} s is not an integer number of "
            f"samples at dt={dt} s."
        )
    if n_samples > len(strain):
        raise ValueError(
            f"analysis_duration={duration} s requires {n_samples} samples, "
            f"but the available strain contains only {len(strain)}."
        )

    times = np.asarray(strain.times.value, dtype=np.float64)
    centre = int(round((float(trigger_time) - float(times[0])) / dt))
    start = centre - n_samples // 2
    stop = start + n_samples
    if start < 0 or stop > len(strain):
        raise ValueError(
            f"A {duration} s interval centred on trigger_time={trigger_time} "
            "is not contained in the available strain segment."
        )
    cropped = strain[start:stop]
    if len(cropped) != n_samples:  # pragma: no cover - defensive
        raise RuntimeError(
            f"Expected {n_samples} cropped samples, got {len(cropped)}."
        )
    return cropped


def _line_notch_mask(
    freq: np.ndarray,
    psd: np.ndarray,
    band_mask: np.ndarray,
    *,
    threshold: float,
    width_bins: int,
    smooth_hz: float = 4.0,
) -> np.ndarray:
    """Return ``band_mask`` with narrow spectral lines removed.

    Lines are identified from the PSD alone (a noise property, so the notch does
    not depend on the data and cannot bias the likelihood toward any signal): a
    bin is a line if its PSD exceeds ``threshold`` times a running-median local
    floor. Each line is widened by ``width_bins`` on each side to also drop the
    spectral leakage that an extremely loud, high-Q line (e.g. a violin mode)
    spreads into neighbouring bins -- leakage a single-segment FFT whitens
    differently from the Welch-averaged PSD, which is why such lines otherwise
    dominate the inner product.
    """
    from scipy.signal import medfilt

    df = float(freq[1] - freq[0])
    kernel = max(3, int(round(smooth_hz / df)))
    kernel += 1 - (kernel % 2)  # medfilt needs an odd kernel
    floor = medfilt(psd, kernel_size=kernel)
    floor = np.where(
        floor > 0, floor, np.median(psd[psd > 0]) if np.any(psd > 0) else 1.0
    )

    is_line = (psd > threshold * floor) & band_mask
    if width_bins > 0 and is_line.any():
        idx = np.where(is_line)[0]
        n = is_line.shape[0]
        for d in range(1, width_bins + 1):
            is_line[np.clip(idx - d, 0, n - 1)] = True
            is_line[np.clip(idx + d, 0, n - 1)] = True
    return band_mask & ~is_line


def _frequency_domain_representation(
    strain: TimeSeries,
    psd: FrequencySeries,
    trigger_time: float,
    flow: float,
    fmax: float,
    roll_off: float,
    detector_name: str,
    notch_lines: bool = True,
    line_threshold: float = 8.0,
    line_width_bins: int = 3,
) -> DetectorTimeseries:
    """Convert time series and PSD into aligned frequency-domain arrays."""
    strain_values = np.asarray(strain.value, dtype=np.float64)
    times = np.asarray(strain.times.value, dtype=np.float64)
    dt = float(strain.dt.value)
    sample_rate = float(strain.sample_rate.value)
    duration = strain_values.shape[0] * dt
    rel_time = times - trigger_time

    freq = np.fft.rfftfreq(strain_values.shape[0], d=dt)
    if freq.size < 2:
        raise ValueError("Frequency array must contain at least two samples.")

    df = float(freq[1] - freq[0])
    zero_mean = strain_values - np.mean(strain_values)
    alpha = (
        min(1.0, max(0.0, 2.0 * roll_off / duration)) if duration > 0 else 0.0
    )
    window = jim_data.tukey(strain_values.shape[0], alpha)
    windowed = zero_mean * window
    data_fd_full = np.fft.rfft(windowed) * dt

    psd_interp = np.interp(
        freq,
        psd.frequencies.value,
        psd.value,
        left=psd.value[0],
        right=psd.value[-1],
    )
    psd_interp = np.clip(psd_interp, np.finfo(np.float64).tiny, None)
    eps = np.finfo(np.float64).tiny
    psd_interp = np.where(psd_interp > 0, psd_interp, eps)

    in_band = (freq >= flow) & (freq <= fmax)
    keep_mask = in_band
    if notch_lines:
        keep_mask = _line_notch_mask(
            freq,
            psd_interp,
            in_band,
            threshold=line_threshold,
            width_bins=line_width_bins,
        )
    # PSD seen by the LIKELIHOOD (det.psd -> sliced_psd). The likelihood evaluates over the
    # FULL rfft grid (it resets detector bounds to [0, inf] and the waveform needs the full
    # grid), so the analysis band AND the line notches are both enforced here by setting the
    # PSD to +inf outside [flow, fmax] and at line bins: 4|h|^2/inf = 0 drops those bins from
    # the matched-filter inner product. Without this, the band/notch never reach inference --
    # the seismic wall (<flow), violin modes and >fmax are included, and a flexible waveform
    # rails its amplitude onto those un-whitened bins, inflating evidences on pure noise.
    psd_likelihood = np.where(keep_mask, psd_interp, np.inf)
    data_fd_likelihood = np.where(keep_mask, data_fd_full, 0.0)
    band_mask = keep_mask

    # Epoch is consumed only by ``fd_response``, as ``time_shift += trigger_time -
    # epoch + t_c``. That term is meant to slide a waveform anchored at t=0 to the
    # trigger, but the Starccato waveforms are generated PRE-CENTRED in the segment
    # (peak at the segment midpoint = trigger). Anchoring epoch at ``trigger_time``
    # makes ``trigger_time - epoch = 0`` so the pre-centred waveform stays centred;
    # otherwise it is shifted by ~duration/2 to the segment edge, wraps under the
    # periodic FFT, and the waveform model gains spurious freedom to fit noise
    # (inflating the noise-only evidence). The physical geocentre delay -- which
    # carries multi-detector coherence -- is added separately and is preserved.
    data_obj = InterferometerData(
        name=detector_name,
        time_domain=zero_mean,
        window=window,
        delta_t=dt,
        epoch=float(trigger_time),
    )
    power_spectrum = jim_data.PowerSpectrum(
        values=jnp.asarray(psd_likelihood, dtype=jnp.float64),
        frequencies=jnp.asarray(freq, dtype=jnp.float64),
        name=detector_name,
    )

    return DetectorTimeseries(
        name=detector_name,
        time=rel_time,
        dt=dt,
        frequency=freq,
        df=df,
        data=data_obj,
        psd=power_spectrum,
        psd_likelihood=psd_likelihood,
        data_fd_likelihood=data_fd_likelihood,
        band_mask=band_mask,
    )


def prepare_multi_detector_data(
    detectors: Sequence[str],
    *,
    trigger_time: Optional[float] = None,
    bundle_paths: Optional[Mapping[str, Path]] = None,
    flow: float = FLOW,
    fmax: float = FMAX,
    roll_off: float = 0.01,
    analysis_duration: Optional[float] = None,
) -> MultiDetPreparedData:
    """
    Prepare multi-detector data products for JIM analysis.

    Parameters
    ----------
    detectors
        Iterable of detector identifiers understood by ``jimgw.detector`` (e.g. ``["H1", "L1"]``).
    trigger_time
        GPS time of the analysis window centre. Required when ``bundle_paths`` is not provided.
    bundle_paths
        Optional mapping ``{detector: Path}`` pointing to Starccato analysis bundles. When
        supplied, the trigger time is inferred from the bundle metadata if not provided.
    flow, fmax
        Frequency band limits used to mask the likelihood.
    analysis_duration
        Optional trigger-centred strain duration used by the likelihood.  The
        source bundle and its off-source PSD remain unchanged.  ``None`` keeps
        the full stored strain segment for backward compatibility.
    """
    if not detectors:
        raise ValueError("At least one detector must be specified.")

    detector_data: Dict[str, DetectorTimeseries] = {}
    trigger_time_inferred: Optional[float] = trigger_time
    reference_window: Optional[np.ndarray] = None

    # Load data for each detector
    for det in detectors:
        det_upper = det.upper()
        if bundle_paths and det_upper in bundle_paths:
            strain, psd, _, bundle_trigger = _analysis_from_bundle(
                bundle_paths[det_upper]
            )
            if trigger_time_inferred is None:
                trigger_time_inferred = bundle_trigger
        elif trigger_time is not None:
            strain, psd, _ = _analysis_from_trigger(trigger_time, det_upper)
        else:
            raise ValueError(
                f"Missing data source for detector '{det_upper}'. "
                "Provide a trigger_time or bundle path."
            )

        if trigger_time_inferred is None:
            raise ValueError(
                "Trigger time could not be determined from inputs."
            )

        if analysis_duration is not None:
            strain = _crop_strain_about_trigger(
                strain, trigger_time_inferred, analysis_duration
            )

        data = _frequency_domain_representation(
            strain=strain,
            psd=psd,
            trigger_time=trigger_time_inferred,
            flow=flow,
            fmax=fmax,
            roll_off=roll_off,
            detector_name=det_upper,
        )
        if reference_window is None:
            reference_window = np.asarray(data.data.window)
        else:
            if data.data.window.shape[0] != reference_window.shape[
                0
            ] or not np.allclose(
                np.asarray(data.data.window), reference_window, atol=1e-6
            ):
                raise ValueError(
                    "Window mismatch between detectors; ensure consistent data preparation."
                )

        wp = whitened_band_power(data)
        if wp["median"] > WHITENED_POWER_WARN:
            warnings.warn(
                f"[{det_upper}] median whitened band power {wp['median']:.1f} (mean "
                f"{wp['mean']:.1f}) over {wp['n_bins']} bins is >> 1: the PSD does not "
                "describe the data. Inner products and evidences will be inflated. "
                "Common cause: analysis segment too short to whiten narrow spectral "
                f"lines (df={data.df:.3g} Hz).",
                stacklevel=2,
            )
        detector_data[det_upper] = data

    # Consistency checks across detectors
    sample_rates = {d.name: 1.0 / d.dt for d in detector_data.values()}
    if len(set(round(v, 9) for v in sample_rates.values())) != 1:
        raise ValueError(
            f"Sample rates differ across detectors: {sample_rates}"
        )

    freq_shapes = {
        d.name: d.frequency.shape[0] for d in detector_data.values()
    }
    if len(set(freq_shapes.values())) != 1:
        raise ValueError(
            f"Frequency grid lengths differ across detectors: {freq_shapes}"
        )

    dfs = {d.name: d.df for d in detector_data.values()}
    if len(set(round(v, 12) for v in dfs.values())) != 1:
        raise ValueError(
            f"Frequency resolution differs across detectors: {dfs}"
        )

    duration = detector_data[next(iter(detector_data))].data.duration
    post_trigger_duration = duration / 2.0
    df = next(iter(detector_data.values())).df

    # MEAN sidereal time: jimgw's delay_from_geocenter/antenna_pattern follow the
    # LAL GMST convention. "apparent" (GAST) differs by the equation of the
    # equinoxes (~7e-5 rad, well under 1 us of delay) -- negligible, but wrong.
    gmst = (
        Time(trigger_time_inferred, format="gps")
        .sidereal_time("mean", "greenwich")
        .rad
    )

    prepared_detectors: List[jim_detector.GroundBased2G] = []
    for det_name, data in detector_data.items():
        det_obj = _clone_detector(det_name)
        det_obj.data = data.data
        det_obj.psd = data.psd
        det_obj.set_frequency_bounds(flow, fmax)
        prepared_detectors.append(det_obj)

    return MultiDetPreparedData(
        detectors=prepared_detectors,
        detector_data=detector_data,
        trigger_time=float(trigger_time_inferred),
        duration=float(duration),
        post_trigger_duration=float(post_trigger_duration),
        df=float(df),
        gmst=float(gmst),
        window=(
            np.asarray(reference_window, dtype=np.float64)
            if reference_window is not None
            else None
        ),
        roll_off=float(roll_off),
    )
