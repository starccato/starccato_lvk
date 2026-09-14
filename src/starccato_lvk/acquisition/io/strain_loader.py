"""Load strain data from HDF5 files."""

import os
from typing import Callable, Optional

import h5py
import numpy as np
from gwpy.frequencyseries import FrequencySeries
from gwpy.timeseries import TimeSeries, StateVector

from .plotting import plot
from .utils import _get_fnames_for_range
from .. import config

DataFetcher = Callable[[float, float], TimeSeries]


class StrainFetchFailed(RuntimeError):
    """The requested strain interval could not be fetched from GWOSC."""


class StrainDataUnavailable(StrainFetchFailed):
    """The requested strain interval is confirmed absent from every source.

    This narrower subtype preserves the distinction from DNS, authentication,
    and other service failures in any recorded trigger flag.
    """


# Analysis segment length, in seconds. This sets the frequency resolution of the
# likelihood (df = 1/ANALYSIS_DURATION). It is matched to the PSD FFT length (see
# ``generate_psd``, fftlength=4 s -> 0.25 Hz) so the data and PSD share a grid and
# no interpolation mismatch inflates the whitened residuals. The intrinsic VAE
# transient is only ~0.125 s and is zero-padded into this longer segment. A short
# 0.125 s segment (the previous default) gave 8 Hz bins that could not whiten
# narrow instrumental lines, inflating real-data evidences by ~1000x.
ANALYSIS_DURATION = 4.0
PSD_DURATION = 64.0  # seconds of data before the segment used to estimate the PSD
PSD_GAP = 0.5  # seconds of separation between the PSD region and the analysis segment


def strain_loader(
    trigger_time: float,
    outdir: str = None,
    data_fetcher: Optional[DataFetcher] = None,
    detector: Optional[str] = None,
    analysis_duration: float = ANALYSIS_DURATION,
    require_cat3: bool = True,
) -> tuple[TimeSeries, FrequencySeries]:
    """Load strain data and compute PSD around a trigger time, optionally saving to outdir.

    Args:
        trigger_time: GPS time to centre the analysis window on.
        outdir: Directory in which to save the analysis/PSD products.
        data_fetcher: Custom callable returning a `TimeSeries` for (start, end) GPS times.
        detector: Detector code (e.g. "H1"/"L1") to use when falling back to GWOSC fetches.
    """
    analysis_chunk, psd, full_data = load_analysis_chunk_and_psd(
        trigger_time,
        data_fetcher=data_fetcher,
        detector=detector,
        analysis_duration=analysis_duration,
        require_cat3=require_cat3,
    )
    if outdir:
        _save_analysis_chunk_and_psd(analysis_chunk, psd, full_data, trigger_time, outdir)
    return analysis_chunk, psd


def load_analysis_chunk_and_psd(
    trigger_time: float,
    data_fetcher: Optional[DataFetcher] = None,
    detector: Optional[str] = None,
    analysis_duration: float = ANALYSIS_DURATION,
    require_cat3: bool = True,
) -> tuple[TimeSeries, FrequencySeries, TimeSeries]:
    """Load strain data and compute PSD around a trigger time.

    The analysis segment (length ``analysis_duration``) is centred on the trigger.
    The PSD is estimated from ``PSD_DURATION`` seconds of data ending ``PSD_GAP``
    seconds before the segment, so the PSD-estimation data does not overlap the
    analysed segment.
    """
    half_seg = analysis_duration / 2.0
    seg_start = trigger_time - half_seg
    psd_end = seg_start - PSD_GAP
    psd_start = psd_end - PSD_DURATION
    gps_start = psd_start
    gps_end = trigger_time + half_seg + PSD_GAP
    full_data = load_strain_segment(
        gps_start,
        gps_end,
        data_fetcher=data_fetcher,
        detector=detector,
        require_cat3=require_cat3,
    )

    times = full_data.times.value
    values = full_data.value
    sample_rate = full_data.sample_rate.value
    n_seg = int(round(analysis_duration * sample_rate))

    center_idx = int(np.argmin(np.abs(times - trigger_time)))
    half = n_seg // 2
    start_idx = center_idx - half
    end_idx = start_idx + n_seg

    if start_idx < 0 or end_idx > len(values):
        raise ValueError(
            "Requested analysis window exceeds available data. "
            "Increase segment buffer or reduce analysis length."
        )

    analysis_values = values[start_idx:end_idx]
    analysis_times = times[start_idx:end_idx]
    _require_finite_strain(analysis_values, analysis_times, "analysis")
    analysis_chunk = TimeSeries(
        analysis_values,
        times=analysis_times,
        unit=full_data.unit,
    )

    psd_chunk = full_data.crop(psd_start, psd_end)
    _require_finite_strain(psd_chunk.value, psd_chunk.times.value, "PSD")
    psd = generate_psd(psd_chunk)
    if not np.isfinite(psd.value).all() or np.any(psd.value <= 0):
        raise StrainDataUnavailable(
            "Generated PSD contains non-finite or non-positive values; "
            "the selected strain window cannot be used for inference."
        )

    return analysis_chunk, psd, full_data


def _require_finite_strain(values: np.ndarray, times: np.ndarray, role: str) -> None:
    """Reject a non-finite inference input with a useful data-availability error."""
    finite = np.isfinite(values)
    if finite.all():
        return
    bad_times = np.asarray(times)[~finite]
    raise StrainDataUnavailable(
        f"{role} strain contains {bad_times.size} non-finite samples between "
        f"GPS {bad_times.min():.6f} and {bad_times.max():.6f}; "
        "choose another trigger time or repair the local strain mirror."
    )


def _save_analysis_chunk_and_psd(
    analysis_chunk: TimeSeries,
    psd: FrequencySeries,
    full_data: TimeSeries,
    trigger_time: float,
    outdir: str,
    injection=None,
) -> None:
    os.makedirs(outdir, exist_ok=True)

    # Save diagnostic plot (optional artefact)
    plot_fname = os.path.join(outdir, f"analysis_chunk_{int(trigger_time)}.png")
    plot(full_data, psd, trigger_time, plot_fname)

    bundle_path = os.path.join(outdir, f"analysis_bundle_{int(trigger_time)}.hdf5")
    _write_analysis_bundle(bundle_path, analysis_chunk, full_data, psd, trigger_time, injection)

    return bundle_path


def generate_psd(data: TimeSeries) -> FrequencySeries:
    """
    See https://lscsoft.docs.ligo.org/bilby_pipe/0.3.12/_modules/bilby_pipe/data_generation.html#DataGenerationInput.__generate_psd
    """
    roll_off = 0.4
    duration = 4.0
    fractional_overlap = 0.5
    overlap = fractional_overlap * duration
    psd_alpha = 2 * roll_off / duration
    return data.psd(
        fftlength=duration,
        overlap=overlap,
        window=("tukey", psd_alpha),
        method="median",
    )


def _local_data_fetcher(detector: Optional[str] = None) -> DataFetcher:
    """Return a fetcher reading the local GWOSC mirror (``config.DATA_DIRS``) for ``detector``.

    Reading local strain needs no internet and applies no CAT3 gate -- ideal on
    a cluster (e.g. OzSTAR) where the LVK data is mirrored on disk and compute
    nodes are offline. Passing the detector is essential for multi-detector runs
    so H1 does not read L1 files.
    """
    def fetch(gps_start: float, gps_end: float) -> TimeSeries:
        files = _get_fnames_for_range(gps_start, gps_end, detector=detector)
        files_avail = [f for f in files if os.path.exists(f)]
        if len(files_avail) == 0:
            raise FileNotFoundError(
                f"No local data files for {detector} covering GPS {gps_start}-{gps_end} "
                f"(likely a gap in the {detector} mirror). Checked: {files}"
            )
        try:
            ts = TimeSeries.read(files_avail, format="hdf5.gwosc", start=gps_start, end=gps_end)
        except ValueError as err:
            # gwpy raises when the found files do not fully span the request
            # (a gap straddling a file boundary). Treat as "not available locally"
            # so the caller can fall back to a remote fetch or skip cleanly.
            raise FileNotFoundError(
                f"Local {detector} files do not fully cover GPS {gps_start}-{gps_end}: {err}"
            ) from err
        return ts

    return fetch


def _remote_data_fetcher(detector: str) -> DataFetcher:
    def fetch(gps_start: float, gps_end: float) -> TimeSeries:
        return TimeSeries.fetch_open_data(detector, gps_start, gps_end, verbose=False)

    return fetch


def _exception_tree(exc: BaseException):
    """Yield an exception, its nested exception-group members, and causes."""
    seen: set[int] = set()
    pending = [exc]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)


def _is_confirmed_missing_data(exc: BaseException, *, local_error=None) -> bool:
    """Recognise only definitive remote "not found" responses.

    GWpy wraps backend errors in an exception group, so inspect every nested
    exception.  A connection error is intentionally *not* a missing-data
    result: marking it terminal would hide a recoverable service outage.
    """
    for item in _exception_tree(exc):
        # A failed mirror lookup remains in the remote exception's context.
        # It says nothing about whether the public data exist remotely.
        if item is local_error:
            continue
        if isinstance(item, FileNotFoundError):
            return True
        response = getattr(item, "response", None)
        if getattr(response, "status_code", None) in {404, 410}:
            return True
    return False


def _detector_cat3_online(detector: str, gps_start: float, gps_end: float) -> bool:
    """Return True if detector passes CBC CAT3 flag over the full interval.

    If the data-quality query fails (e.g., network issues), return False so the
    caller can surface a clear message rather than a fetch error.
    """
    try:
        sv = StateVector.fetch_open_data(detector, gps_start, gps_end, verbose=False)
        dq = sv.to_dqflags()
        if "passes cbc CAT3 test" not in dq:
            return False
        cat3 = dq["passes cbc CAT3 test"]
        return any((gps_start >= s) and (gps_end <= e) for s, e in cat3.active)
    except Exception:
        return False


def load_strain_segment(
    gps_start: float,
    gps_end: float,
    data_fetcher: Optional[DataFetcher] = None,
    detector: Optional[str] = None,
    require_cat3: bool = True,
) -> TimeSeries:
    """Load strain data segment using a provided fetcher or local files.

    ``require_cat3`` gates the GWOSC fallback on the CBC CAT3 data-quality flag.
    This is appropriate for noise scenarios (we want clean data) but must be
    disabled for the glitch scenario: a blip is precisely what CAT3 vetoes, so a
    window containing one never passes and the fetch would refuse the very data
    the analysis needs.
    """
    fetcher = data_fetcher or _local_data_fetcher(detector)
    try:
        return fetcher(gps_start, gps_end)
    except FileNotFoundError as err:
        if fetcher is not data_fetcher:
            det = detector or getattr(config, "DEFAULT_DETECTOR", None)
            if det is None:
                raise err
            remote_fetch = _remote_data_fetcher(det)
            print(
                "Local strain files not found; fetching data from GWOSC for "
                f"detector {det} between {gps_start} and {gps_end}."
            )
            try:
                if require_cat3 and not _detector_cat3_online(det, gps_start, gps_end):
                    raise RuntimeError(
                        f"Detector {det} appears not CAT3-online for {gps_start}–{gps_end}. "
                        "Pick a different trigger time or detector, or supply local data."
                    )
                return remote_fetch(gps_start, gps_end)
            except Exception as fetch_err:
                if _is_confirmed_missing_data(fetch_err, local_error=err):
                    raise StrainDataUnavailable(
                        f"No GWOSC strain data for {det} covering "
                        f"GPS {gps_start}-{gps_end}."
                    ) from fetch_err
                raise StrainFetchFailed(
                    "Failed to fetch strain data from GWOSC. "
                    "Check network, verify detector selection, or use a time with CAT3 data."
                ) from fetch_err
        raise


def _write_analysis_bundle(
    bundle_path: str,
    analysis_chunk: TimeSeries,
    full_data: TimeSeries,
    psd: FrequencySeries,
    trigger_time: float,
    injection=None,
) -> None:
    with h5py.File(bundle_path, "w") as f:
        f.attrs["trigger_time"] = float(trigger_time)

        short_grp = f.create_group("strain")
        short_grp.create_dataset("values", data=analysis_chunk.value)
        short_grp.attrs["t0"] = float(analysis_chunk.times.value[0])
        short_grp.attrs["dt"] = float(analysis_chunk.dt.value)
        short_grp.attrs["unit"] = str(analysis_chunk.unit)
        short_grp.attrs["sample_rate"] = float(analysis_chunk.sample_rate.value)

        full_grp = f.create_group("full_strain")
        full_grp.create_dataset("values", data=full_data.value)
        full_grp.attrs["t0"] = float(full_data.times.value[0])
        full_grp.attrs["dt"] = float(full_data.dt.value)
        full_grp.attrs["unit"] = str(full_data.unit)
        full_grp.attrs["sample_rate"] = float(full_data.sample_rate.value)

        psd_grp = f.create_group("psd")
        psd_grp.create_dataset("values", data=psd.value)
        psd_grp.create_dataset("frequencies", data=psd.frequencies.value)
        psd_grp.attrs["unit"] = str(psd.unit)

        if injection is not None:
            extras = f.create_group("extras")
            extras.create_dataset("injection", data=np.asarray(injection))


def load_analysis_bundle(bundle_path: str) -> tuple[TimeSeries, FrequencySeries, dict]:
    with h5py.File(bundle_path, "r") as f:
        metadata = dict(f.attrs)

        strain_grp = f["strain"]
        strain_values = strain_grp["values"][...]
        t0 = float(strain_grp.attrs["t0"])
        dt = float(strain_grp.attrs["dt"])
        unit = strain_grp.attrs.get("unit")
        times = t0 + np.arange(strain_values.shape[0]) * dt
        strain = TimeSeries(strain_values, times=times, unit=unit)

        psd_grp = f["psd"]
        psd_values = psd_grp["values"][...]
        freqs = psd_grp["frequencies"][...]
        psd_unit = psd_grp.attrs.get("unit")
        psd = FrequencySeries(psd_values, frequencies=freqs, unit=psd_unit)

        if "full_strain" in f:
            full_grp = f["full_strain"]
            full_vals = full_grp["values"][...]
            full_t0 = float(full_grp.attrs["t0"])
            full_dt = float(full_grp.attrs["dt"])
            full_unit = full_grp.attrs.get("unit")
            full_times = full_t0 + np.arange(full_vals.shape[0]) * full_dt
            metadata["full_strain"] = TimeSeries(full_vals, times=full_times, unit=full_unit)

        if "extras" in f and "injection" in f["extras"]:
            metadata["injection"] = f["extras"]["injection"][...]

    return strain, psd, metadata
