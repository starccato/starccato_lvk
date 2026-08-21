"""Run a BayesWave signal-versus-glitch baseline on a prepared event.

The input is a ``manifest.json`` written by ``studies/real_noise_event.py``.
Each invocation handles one event class so that expensive runs can be mapped
cleanly onto a SLURM array.  Without ``--execute`` the command is a read-only
dry run that prints the BayesWave and BayesWavePost commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import h5py
import numpy as np

EVENT_CLASSES = ("noise", "inj_ccsn", "inj_glitch", "real_glitch")

# Hypothesis-mixture weights for the aligned statistic. These MUST match the
# defaults that starccato_lvk.analysis.main.run_bcr_posteriors uses to build the
# VAE log odds (alpha=1.0, beta=0.5); the whole point of the aligned statistic is
# that both pipelines answer the same question.
BCR_ALPHA = 1.0
BCR_BETA = 0.5

# Reported thermodynamic-integration uncertainty, in nats, above which a model's
# evidence cannot resolve the quantity being measured. Class separations in this
# comparison are tens of nats, so an error bar larger than this leaves the SIGN
# of the Bayes factor undetermined -- the run has not converged, whatever number
# it printed. Observed in practice: a glitch evidence reported at +/-18564 nats
# alongside +/-1.42 for the same event under a different seed.
#
# This rejects a demonstrably failed RUN. It is NOT the uncertainty cut that
# produced the 419-event cohort, which filtered finished EVENTS out of a
# population by their error bars; that selects on the result, this selects on
# whether the sampler worked. Rejected runs must be counted and re-seeded, never
# silently dropped.
EVIDENCE_UNCERTAINTY_LIMIT = 100.0


def aligned_signal_vs_glitch_or_noise(
    logz_signal: float,
    logz_glitch: float,
    logz_noise: float,
    alpha: float = BCR_ALPHA,
    beta: float = BCR_BETA,
) -> tuple[float, float, float]:
    """S versus (G or N), the hypothesis the VAE log odds actually tests.

    BayesWave's native ``lnZ_signal - lnZ_glitch`` compares signal against glitch
    ALONE, so an event that is simply quiet -- best explained by the noise model,
    with both transient models disfavoured -- is scored by the difference of two
    hypotheses that the data rejects. The VAE statistic instead puts glitch and
    noise together in the denominator as a mixture, so a quiet event lands near
    zero rather than wherever the two rejected transient models happen to fall.
    Comparing the two pipelines on their native statistics compares two different
    questions; this puts BayesWave on the VAE's question.

    Returns ``(log_odds, weight_glitch, weight_noise)``. The mixture weights are
    returned because they are also the derivatives needed to propagate the
    per-model evidence uncertainties.
    """
    denominator = np.logaddexp(
        math.log(beta) + logz_glitch,
        (math.log1p(-beta) + logz_noise) if beta != 1.0 else -math.inf,
    )
    weight_glitch = float(np.exp(math.log(beta) + logz_glitch - denominator))
    weight_noise = 1.0 - weight_glitch
    return (
        float(math.log(alpha) + logz_signal - denominator),
        weight_glitch,
        weight_noise,
    )


def _frame_span(t0: float, duration: float) -> tuple[int, int]:
    """Integer-second [start, end) the GWF file covers, per LIGO convention."""
    return math.floor(t0), math.ceil(t0 + duration)


@dataclass(frozen=True)
class DetectorInput:
    """Frame/cache information for one detector.

    ``t0``/``source_samples`` describe the ANALYSIS segment. ``psd_t0``/
    ``psd_samples`` describe the longer off-source stretch (``full_strain`` in
    the bundle) that the frame actually carries, from which BayesWave estimates
    its PSD. Writing only the analysis segment leaves BayesWave estimating the
    PSD from the same four seconds it analyses -- see ``psd_length``.
    """

    ifo: str
    bundle: Path
    frame: Path
    cache: Path
    channel: str
    t0: float
    source_dt: float
    source_samples: int
    sample_rate: float
    psd_t0: float | None = None
    psd_samples: int | None = None

    @property
    def dt(self) -> float:
        return 1.0 / self.sample_rate

    @property
    def duration(self) -> float:
        return self.source_samples * self.source_dt

    @property
    def samples(self) -> int:
        return int(round(self.duration * self.sample_rate))

    @property
    def has_offsource_psd(self) -> bool:
        return self.psd_t0 is not None and self.psd_samples is not None

    @property
    def frame_t0(self) -> float:
        """Start of the data actually written to the GWF."""
        return self.psd_t0 if self.has_offsource_psd else self.t0

    @property
    def frame_duration(self) -> float:
        if not self.has_offsource_psd:
            return self.duration
        return self.psd_samples * self.source_dt

    @property
    def psd_length(self) -> float:
        """Seconds of off-source data BayesWave may use to estimate the PSD.

        The bundle lays out ``full_strain`` as [off-source PSD stretch, gap,
        analysis segment], matching the VAE's own PSD recipe. BayesWave
        median-averages ``psd_length / duration`` FFTs of the analysis segment
        length, so truncating to a whole multiple of the segment length both
        matches that estimator and guarantees the PSD stretch stops before the
        segment starts -- the PSD must never see the event being ranked.

        With psd_length == duration BayesWave estimates the PSD from a SINGLE
        periodogram of the analysis segment itself. BayesLine is then almost
        unconstrained, and the resulting noise evidence varies by ~100 nats
        between chain seeds, which swamps the signal-versus-glitch Bayes factor
        the campaign exists to measure.
        """
        if not self.has_offsource_psd:
            return self.duration
        offset = self.t0 - self.psd_t0
        n_segments = int(math.floor(offset / self.duration))
        return max(n_segments, 1) * self.duration


@dataclass(frozen=True)
class RunSettings:
    """BayesWave sampling settings recorded with every result."""

    iterations: int = 1_000_000
    burnin: int = 100_000
    chains: int = 20
    threads: int = 4
    seed: int = 1234
    checkpoint_interval_hours: float = 1.0
    sample_rate: float = 2048.0
    # Fixing the sky matches the targeted known-direction starccato analysis, but
    # it is only correct if the manifest direction is right: a fixed WRONG sky
    # pins the coherent model to the wrong inter-detector delay and hands the
    # comparison to the glitch model. Run with fix_sky=False to let BayesWave
    # sample the sky -- that is the diagnostic that separates a sky-handoff error
    # from a genuine lack of coherent evidence.
    fix_sky: bool = True

    def validate(self) -> None:
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.burnin < 0 or self.burnin >= self.iterations:
            raise ValueError("burnin must satisfy 0 <= burnin < iterations")
        if self.chains <= 0 or self.threads <= 0:
            raise ValueError("chains and threads must be positive")
        if self.chains % self.threads:
            raise ValueError("threads must divide chains")
        if self.checkpoint_interval_hours <= 0:
            raise ValueError("checkpoint interval must be positive")
        if self.sample_rate <= 0:
            raise ValueError("sample rate must be positive")


def load_event_manifest(path: Path) -> dict:
    """Load and minimally validate a real-noise event manifest."""

    path = Path(path)
    manifest = json.loads(path.read_text())
    required = {"index", "detectors", "band", "snr", "bundles"}
    missing = required.difference(manifest)
    if missing:
        raise ValueError(f"manifest is missing keys: {sorted(missing)}")
    if len(manifest["band"]) != 2:
        raise ValueError("manifest band must contain [flow, fmax]")
    detectors = [str(ifo).upper() for ifo in manifest["detectors"]]
    if len(detectors) < 2:
        raise ValueError(
            "BayesWave signal-versus-glitch comparison requires at least two "
            "detectors; use an H1-L1 manifest"
        )
    manifest["detectors"] = detectors
    return manifest


def _resolve_bundle(manifest_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    from_working_directory = path.resolve()
    if from_working_directory.is_file():
        return from_working_directory
    return (manifest_path.parent / path).resolve()


def _bundle_header(
    path: Path,
) -> tuple[float, float, int, float | None, int | None]:
    """Timing of the analysis segment and, when present, the off-source stretch.

    Returns ``(t0, dt, count, psd_t0, psd_count)``. The trailing pair is None for
    a bundle without ``full_strain``, which forces the caller to decide
    explicitly whether an on-source PSD is acceptable rather than silently
    falling back to one.
    """
    if not path.is_file():
        raise FileNotFoundError(f"analysis bundle not found: {path}")
    with h5py.File(path, "r") as h5:
        if "strain/values" not in h5:
            raise ValueError(f"bundle has no strain/values dataset: {path}")
        group = h5["strain"]
        values = group["values"]
        try:
            t0 = float(group.attrs["t0"])
            dt = float(group.attrs["dt"])
        except KeyError as exc:
            raise ValueError(
                f"bundle is missing strain timing metadata: {path}"
            ) from exc
        count = int(values.shape[0])
        psd_t0: float | None = None
        psd_count: int | None = None
        if "full_strain/values" in h5:
            full = h5["full_strain"]
            psd_count = int(full["values"].shape[0])
            psd_t0 = float(full.attrs.get("t0", t0))
            full_dt = float(full.attrs.get("dt", dt))
            if not np.isclose(full_dt, dt, rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"full_strain and strain disagree on dt: {path}"
                )
            # full_strain must actually contain the analysis segment, otherwise
            # the frame we write would not cover what BayesWave analyses.
            if psd_t0 > t0 + 1e-6 or (
                psd_t0 + psd_count * dt < t0 + count * dt - 1e-6
            ):
                raise ValueError(
                    f"full_strain does not span the analysis segment: {path}"
                )
    if not math.isfinite(t0) or not math.isfinite(dt) or dt <= 0 or count <= 0:
        raise ValueError(f"bundle has invalid strain timing or shape: {path}")
    return t0, dt, count, psd_t0, psd_count


def detector_inputs(
    manifest: Mapping,
    manifest_path: Path,
    event_class: str,
    output_dir: Path,
    sample_rate: float = 2048.0,
    allow_onsource_psd: bool = False,
) -> list[DetectorInput]:
    """Resolve bundle paths and the deterministic frame/cache filenames."""

    if event_class not in EVENT_CLASSES:
        raise ValueError(f"unknown event class: {event_class}")
    if event_class not in manifest["bundles"]:
        raise ValueError(f"manifest has no bundles for class {event_class}")

    inputs: list[DetectorInput] = []
    reference: tuple[float, float, int] | None = None
    index = int(manifest["index"])
    output_dir = Path(output_dir).resolve()
    for ifo in manifest["detectors"]:
        try:
            raw_path = manifest["bundles"][event_class][ifo]
        except KeyError as exc:
            raise ValueError(
                f"manifest has no {event_class}/{ifo} bundle"
            ) from exc
        bundle = _resolve_bundle(Path(manifest_path).resolve(), raw_path)
        t0, source_dt, source_count, psd_t0, psd_count = _bundle_header(bundle)
        if psd_t0 is None and not allow_onsource_psd:
            raise ValueError(
                f"bundle has no full_strain dataset, so BayesWave would have to "
                f"estimate its PSD from the same segment it analyses: {bundle}. "
                "That leaves BayesLine effectively unconstrained (the noise "
                "evidence then moves ~100 nats between chain seeds). Rebuild the "
                "bundle with the off-source stretch, or pass --allow-onsource-psd "
                "to accept it deliberately."
            )
        header = (t0, source_dt, source_count)
        if reference is None:
            reference = header
        elif not (
            np.isclose(t0, reference[0], rtol=0.0, atol=1e-8)
            and np.isclose(source_dt, reference[1], rtol=0.0, atol=1e-12)
            and source_count == reference[2]
        ):
            raise ValueError(
                "detector bundles do not share the same time grid"
            )

        source_rate = 1.0 / source_dt
        if sample_rate > source_rate and not np.isclose(
            sample_rate, source_rate
        ):
            raise ValueError(
                "BayesWave sample rate cannot exceed the bundle sample rate"
            )
        duration = source_count * source_dt
        output_samples = duration * sample_rate
        if not np.isclose(output_samples, round(output_samples), atol=1e-8):
            raise ValueError(
                "duration times BayesWave sample rate must be an integer"
            )
        if int(round(output_samples)) & (int(round(output_samples)) - 1):
            raise ValueError(
                "BayesLine requires a power-of-two sample count; "
                "choose a compatible sample rate"
            )

        # The frame carries the whole off-source stretch, not just the analysis
        # segment, so BayesWave can estimate its PSD from data that does not
        # contain the event being ranked.
        written_t0 = t0 if psd_t0 is None else psd_t0
        written_duration = (
            duration if psd_count is None else psd_count * source_dt
        )
        frame_start, frame_end = _frame_span(written_t0, written_duration)
        frame_duration = frame_end - frame_start
        tag = f"STARCCATO_E{index}_{event_class.upper()}_SR{int(sample_rate)}"
        frame = (
            output_dir
            / "frames"
            / (f"{ifo[0]}-{tag}-{frame_start}-{frame_duration}.gwf")
        )
        cache = output_dir / "frames" / f"{ifo}.cache"
        inputs.append(
            DetectorInput(
                ifo=ifo,
                bundle=bundle,
                frame=frame,
                cache=cache,
                channel=f"{ifo}:STARCCATO_STRAIN",
                t0=t0,
                source_dt=source_dt,
                source_samples=source_count,
                sample_rate=sample_rate,
                psd_t0=psd_t0,
                psd_samples=psd_count,
            )
        )
    return inputs


def prepare_frames(
    inputs: Iterable[DetectorInput], *, overwrite: bool = False
) -> None:
    """Write GWF files and LAL cache files for BayesWave."""

    from gwpy.timeseries import TimeSeries

    for item in inputs:
        item.frame.parent.mkdir(parents=True, exist_ok=True)
        if overwrite or not item.frame.is_file():
            # Write full_strain (the off-source PSD stretch plus the analysis
            # segment) when the bundle has it, so BayesWave can estimate its PSD
            # from data that excludes the event. Writing strain/values alone
            # forces psdlength == seglen, which is what left BayesLine
            # unconstrained in the v0.44 campaign.
            dataset = "full_strain/values" if item.has_offsource_psd else "strain/values"
            expected = (
                item.psd_samples if item.has_offsource_psd else item.source_samples
            )
            with h5py.File(item.bundle, "r") as h5:
                values = np.asarray(h5[dataset], dtype=float)
                analysis_values = np.asarray(h5["strain/values"], dtype=float)
            if values.size != expected or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"bundle {dataset} is incomplete or non-finite: {item.bundle}"
                )
            if analysis_values.size != item.source_samples or not np.all(
                np.isfinite(analysis_values)
            ):
                raise ValueError(
                    f"bundle strain/values is incomplete or non-finite: {item.bundle}"
                )
            if item.has_offsource_psd:
                start = int(round((item.t0 - item.frame_t0) / item.source_dt))
                stop = start + item.source_samples
                if start < 0 or stop > values.size:
                    raise ValueError(
                        f"analysis segment lies outside full_strain: {item.bundle}"
                    )
                # The acquisition bundle stores injections only in strain/values;
                # full_strain remains the unmodified off-source acquisition
                # stretch. Overlay the ranked segment so matching the PSD window
                # does not silently remove an injection from the GWF.
                values[start:stop] = analysis_values
            series = TimeSeries(
                values,
                t0=item.frame_t0,
                dt=item.source_dt,
                unit="strain",
                channel=item.channel,
            )
            source_rate = 1.0 / item.source_dt
            if not np.isclose(source_rate, item.sample_rate):
                series = series.resample(item.sample_rate)
            expected_out = int(round(item.frame_duration * item.sample_rate))
            if series.size != expected_out:
                sizes = f"{series.size} samples, expected {expected_out}"
                raise ValueError(f"resampled frame has {sizes}")
            # Pin the GWF frame span explicitly. Left to itself gwpy takes the
            # frame epoch from the series *span* -- a float that it converts via
            # its decimal repr ("...434.8154297" -> 815429700ns) -- while the
            # data series carries an epoch converted from the exact binary value
            # (815429688ns). Whenever repr rounds up, the series starts ~12ns
            # before its own frame and lalframe refuses the write; that hit 54%
            # of events (only t0 values whose repr is exact, e.g. .609375, got
            # through). Integer-second bounds are exact under both conversions,
            # and they match the span this frame's filename already advertises.
            frame_start, frame_end = _frame_span(
                item.frame_t0, item.frame_duration
            )
            series.write(
                item.frame,
                format="gwf",
                start=frame_start,
                end=frame_end,
            )
            # The integer-second frame bounds above are wider than the data
            # (t0 is not on a second boundary), so the frame advertises up to a
            # second it cannot serve at each edge. Nothing reads the whole span
            # -- BayesWave reads the PSD stretch and the analysis segment -- but
            # a frame that cannot serve THOSE is a silent, hours-later failure
            # deep inside sampling. Two bugs in this file were exactly that, so
            # check the invariant here where the error is still legible.
            for label, start, length in (
                ("PSD stretch", item.frame_t0, item.psd_length),
                ("analysis segment", item.t0, item.duration),
            ):
                try:
                    TimeSeries.read(
                        item.frame,
                        channel=item.channel,
                        start=start,
                        end=start + length,
                    )
                except Exception as exc:
                    raise ValueError(
                        f"{item.frame} cannot serve its {label} "
                        f"[{start}, {start + length}]: {exc}"
                    ) from exc

        cache_start = math.floor(item.frame_t0)
        cache_end = math.ceil(item.frame_t0 + item.frame_duration)
        cache_duration = cache_end - cache_start
        description = item.frame.name.split("-", 2)[1]
        item.cache.write_text(
            f"{item.ifo[0]} {description} {cache_start} {cache_duration} "
            f"file://localhost{item.frame.resolve()}\n"
        )


def bayeswave_command(
    executable: str,
    inputs: Sequence[DetectorInput],
    output_dir: Path,
    flow: float,
    fmax: float,
    sky: Mapping[str, float] | None,
    settings: RunSettings,
) -> list[str]:
    """Construct the scientific BayesWave signal/glitch command."""

    settings.validate()
    first = inputs[0]
    command = [executable]
    for item in inputs:
        command.extend(["--ifo", item.ifo])
    for item in inputs:
        command.extend(
            [
                f"--{item.ifo}-flow",
                str(flow),
                f"--{item.ifo}-fhigh",
                str(item.sample_rate / 2.0),
                f"--{item.ifo}-cache",
                str(item.cache.resolve()),
                f"--{item.ifo}-channel",
                item.channel,
            ]
        )
    command.extend(
        [
            "--trigtime",
            str(first.t0 + first.duration / 2.0),
            "--segment-start",
            str(first.t0),
            "--srate",
            str(round(first.sample_rate)),
            "--seglen",
            str(first.duration),
            # Off-source PSD: BayesWave median-averages psdlength/seglen FFTs of
            # the analysis-segment length, so this reproduces the VAE's own PSD
            # estimator (64 s of Welch-averaged 4 s FFTs ending before the
            # segment) and the two pipelines whiten with the same noise model.
            "--psdstart",
            str(first.frame_t0),
            "--psdlength",
            str(first.psd_length),
            "--Niter",
            str(settings.iterations),
            "--Nburnin",
            str(settings.burnin),
            "--Nchain",
            str(settings.chains),
            "--Nthreads",
            str(settings.threads),
            "--chainseed",
            str(settings.seed),
            # Required for checkpoint resume: on resume BayesWave regenerates its
            # data realization and refuses to without a fixed --dataseed. Must
            # match BayesWavePost's --dataseed so Post reconstructs the same data.
            "--dataseed",
            str(settings.seed),
            "--outputDir",
            str(Path(output_dir).resolve()),
            "--bayesLine",
            "--waveletFmin",
            str(flow),
            "--waveletFmax",
            str(fmax),
            "--checkpoint",
            "--checkpointIntervalHrs",
            str(settings.checkpoint_interval_hours),
        ]
    )
    if settings.fix_sky and sky is not None and "ra" in sky and "dec" in sky:
        ra = float(sky["ra"])
        dec = float(sky["dec"])
        # BayesWave documents --fixRA/--fixDEC as RADIANS (BayesWave.c usage text)
        # and stores them as extParams[0]=RA, extParams[1]=sin(DEC). Degrees here
        # would silently point the coherent model at the wrong sky, so reject any
        # value outside the radian domain.
        if not 0.0 <= ra <= 2.0 * math.pi:
            raise ValueError(
                f"sky ra={ra} is outside [0, 2pi]; --fixRA expects radians"
            )
        if not -math.pi / 2.0 <= dec <= math.pi / 2.0:
            raise ValueError(
                f"sky dec={dec} is outside [-pi/2, pi/2]; --fixDEC expects radians"
            )
        # --fixSky pins ONLY RA and sin(DEC). Polarization angle (extParams[2])
        # and ellipticity (extParams[3]) stay free, so a linearly polarized
        # injection is recovered without penalty regardless of its psi.
        command.extend(
            ["--fixSky", "--fixRA", str(ra), "--fixDEC", str(dec)]
        )
    return command


def bayeswave_post_command(
    executable: str,
    inputs: Sequence[DetectorInput],
    output_dir: Path,
    flow: float,
    fmax: float,
    settings: RunSettings,
) -> list[str]:
    """Construct BayesWavePost command using BayesWave's fair-draw ASDs."""

    first = inputs[0]
    command = [executable]
    for item in inputs:
        command.extend(["--ifo", item.ifo])
    for item in inputs:
        asd = Path(output_dir).resolve() / f"{item.ifo}_fairdraw_asd.dat"
        command.extend(
            [
                f"--{item.ifo}-flow",
                str(flow),
                f"--{item.ifo}-fhigh",
                str(item.sample_rate / 2.0),
                f"--{item.ifo}-cache",
                f"interp:{asd}",
            ]
        )
    command.extend(
        [
            "--trigtime",
            str(first.t0 + first.duration / 2.0),
            "--segment-start",
            str(first.t0),
            "--srate",
            str(round(first.sample_rate)),
            "--seglen",
            str(first.duration),
            # Must match the sampling run: Post reconstructs the same data.
            "--psdstart",
            str(first.frame_t0),
            "--psdlength",
            str(first.psd_length),
            "--dataseed",
            str(settings.seed),
            "--outputDir",
            str(Path(output_dir).resolve()),
            "--bayesLine",
            "--0noise",
        ]
    )
    return command


def parse_evidence(path: Path) -> dict[str, tuple[float, float]]:
    """Parse ``evidence.dat`` into model -> (logZ, uncertainty)."""

    evidence: dict[str, tuple[float, float]] = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        try:
            evidence[fields[0]] = (float(fields[1]), float(fields[2]))
        except ValueError:
            continue
    required = {"signal", "glitch", "noise"}
    missing = required.difference(evidence)
    if missing:
        raise ValueError(f"evidence file is missing models: {sorted(missing)}")
    # BayesWave writes placeholder rows for models it never actually sampled
    # (observed: "signal 0 0 / glitch 10000 1 / noise 0 0", and a negative
    # uncertainty on an unsampled glitch model). Those parse as valid floats and
    # would otherwise be reported as a real -10000 Bayes factor, so reject them
    # here -- this is also what stops _evidence_complete() from calling a dead
    # run finished. A genuine evidence always has a positive, finite uncertainty.
    for model in sorted(required):
        logz, unc = evidence[model]
        if not math.isfinite(logz) or not math.isfinite(unc) or unc <= 0.0:
            raise ValueError(
                f"evidence file has a placeholder/unsampled {model} model "
                f"(logZ={logz}, uncertainty={unc}); the run did not produce a "
                f"usable evidence for every model: {path}"
            )
    return evidence


def _evidence_complete(path: Path) -> bool:
    """True iff evidence.dat exists and holds all three model evidences.

    A run that died during sampling leaves an empty/partial evidence.dat; that
    file must NOT satisfy the idempotent skip check (it would skip re-sampling
    forever) nor be carried into post-processing.
    """
    try:
        parse_evidence(path)
        return True
    except (FileNotFoundError, ValueError, OSError):
        return False


def _stats_row(path: Path) -> dict[str, float] | None:
    if not path.is_file():
        return None
    header: list[str] | None = None
    values: list[float] | None = None
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            header = stripped[1:].split()
        elif values is None:
            values = [float(value) for value in stripped.split()]
    if header is None or values is None:
        return None
    return dict(zip(header, values))


def _reconstructed_network_snr(
    output_dir: Path, detectors: Sequence[str]
) -> tuple[float | None, dict[str, float]]:
    """Median reconstructed SNR, per detector and combined in quadrature.

    The network file post/signal/signal_stats.dat.geo writes snr=0 (a geocentric
    placeholder), so the real reconstructed SNRs must be read from the
    per-detector signal_stats_<IFO>.dat and combined as sqrt(sum snr_i^2).
    """
    per_detector: dict[str, float] = {}
    for ifo in detectors:
        row = _stats_row(output_dir / "post" / "signal" / f"signal_stats_{ifo}.dat")
        if row is not None and "snr" in row:
            per_detector[ifo] = float(row["snr"])
    if not per_detector:
        return None, {}
    network = math.sqrt(sum(snr * snr for snr in per_detector.values()))
    return network, per_detector


def collect_result(
    manifest: Mapping,
    manifest_path: Path,
    event_class: str,
    output_dir: Path,
    settings: RunSettings,
    elapsed_seconds: float | None = None,
    inputs: Sequence[DetectorInput] | None = None,
    uncertainty_limit: float = EVIDENCE_UNCERTAINTY_LIMIT,
) -> dict:
    """Collect evidences and SNR into one machine-readable row."""

    output_dir = Path(output_dir).resolve()
    evidence = parse_evidence(output_dir / "evidence.dat")
    signal_logz, signal_unc = evidence["signal"]
    glitch_logz, glitch_unc = evidence["glitch"]
    noise_logz, noise_unc = evidence["noise"]
    network_snr, per_detector_snr = _reconstructed_network_snr(
        output_dir, list(manifest["detectors"])
    )
    if elapsed_seconds is None:
        metadata_path = output_dir / "run_metadata.json"
        if metadata_path.is_file():
            elapsed_seconds = json.loads(metadata_path.read_text()).get(
                "elapsed_seconds"
            )
    if inputs:
        first = inputs[0]
        psd_start, psd_length, seglen = (
            first.frame_t0,
            first.psd_length,
            first.duration,
        )
    else:
        # Re-collecting an old output directory: recover the PSD configuration
        # from the command actually run, so a pre-fix run is never relabelled
        # as an off-source one.
        psd_start = psd_length = seglen = None
        metadata_path = output_dir / "run_metadata.json"
        if metadata_path.is_file():
            command = json.loads(metadata_path.read_text()).get(
                "bayeswave_command"
            ) or []
            for flag, name in (
                ("--psdstart", "psd_start"),
                ("--psdlength", "psd_length"),
                ("--seglen", "seglen"),
            ):
                if flag in command:
                    value = float(command[command.index(flag) + 1])
                    if name == "psd_start":
                        psd_start = value
                    elif name == "psd_length":
                        psd_length = value
                    else:
                        seglen = value
    aligned, weight_glitch, weight_noise = aligned_signal_vs_glitch_or_noise(
        signal_logz, glitch_logz, noise_logz
    )
    aligned_unc = math.sqrt(
        signal_unc**2
        + (weight_glitch * glitch_unc) ** 2
        + (weight_noise * noise_unc) ** 2
    )
    return {
        "index": int(manifest["index"]),
        "cls": event_class,
        "detectors": list(manifest["detectors"]),
        "target_snr": float(manifest["snr"][event_class]),
        "logZ_signal": signal_logz,
        "logZ_glitch": glitch_logz,
        "logZ_noise": noise_logz,
        "log_bayeswave_signal_glitch": signal_logz - glitch_logz,
        "log_bayeswave_signal_glitch_uncertainty": math.hypot(
            signal_unc, glitch_unc
        ),
        # Aligned with the VAE's log odds: S vs the (glitch, noise) mixture.
        # Report BOTH -- the native factor is BayesWave's own published statistic
        # and the aligned one is what a like-for-like comparison needs.
        "log_bayeswave_signal_glitch_or_noise": aligned,
        "log_bayeswave_signal_glitch_or_noise_uncertainty": aligned_unc,
        "aligned_mixture": {
            "alpha": BCR_ALPHA,
            "beta": BCR_BETA,
            "weight_glitch": weight_glitch,
            "weight_noise": weight_noise,
        },
        "signal_reconstructed_snr_median": network_snr,
        "signal_reconstructed_snr_per_detector": per_detector_snr,
        "evidence_uncertainty": {
            "signal": signal_unc,
            "glitch": glitch_unc,
            "noise": noise_unc,
        },
        # Did thermodynamic integration actually converge for every model? A run
        # that reports a usable number for two models and an absurd error bar for
        # the third is a failed run, not a measurement, and the downstream
        # analysis must be able to say so without re-deriving it.
        "evidence_quality": {
            "uncertainty_limit_nats": uncertainty_limit,
            "per_model_converged": {
                model: bool(unc <= uncertainty_limit)
                for model, unc in (
                    ("signal", signal_unc),
                    ("glitch", glitch_unc),
                    ("noise", noise_unc),
                )
            },
            "converged": bool(
                max(signal_unc, glitch_unc, noise_unc) <= uncertainty_limit
            ),
        },
        # Which noise model produced these evidences. An on-source PSD
        # (psd_length == seglen) makes the evidences unreliable at the ~100-nat
        # level, so this must travel with every result rather than being
        # inferred from the campaign it came from.
        "psd": {
            "psd_start": psd_start,
            "psd_length": psd_length,
            "seglen": seglen,
            "n_averaged_segments": (
                int(round(psd_length / seglen))
                if psd_length and seglen and seglen > 0
                else None
            ),
            "offsource": (
                bool(psd_length > seglen)
                if psd_length is not None and seglen is not None
                else None
            ),
        },
        "elapsed_seconds": elapsed_seconds,
        "manifest": str(Path(manifest_path).resolve()),
        "output_dir": str(output_dir),
        "settings": asdict(settings),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _resolve_executable(value: str) -> str:
    resolved = shutil.which(value)
    if resolved is None:
        candidate = Path(value).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            resolved = str(candidate.resolve())
    if resolved is None:
        raise FileNotFoundError(f"executable not found: {value}")
    return resolved


# BayesWave checkpoints and exits with this code when it reaches its time budget,
# expecting to be re-invoked to resume from the checkpoint (it does NOT restart).
BAYESWAVE_CHECKPOINT_EXIT = 77


def _run(command: Sequence[str], cwd: Path, log_name: str, check: bool = True) -> int:
    log_path = cwd / log_name
    with log_path.open("a") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        proc = subprocess.run(
            list(command),
            cwd=cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, list(command))
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--class", dest="event_class", choices=EVENT_CLASSES, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bayeswave-executable", default="BayesWave")
    parser.add_argument("--post-executable", default="BayesWavePost")
    parser.add_argument("--iterations", type=int, default=1_000_000)
    parser.add_argument("--burnin", type=int, default=100_000)
    parser.add_argument("--chains", type=int, default=20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--max-resumes", type=int, default=50,
        help="Max in-job BayesWave resumes on checkpoint-exit (code 77) before "
             "giving up (a job resubmit continues from the checkpoint regardless).",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=2048.0,
        help="BayesWave frame rate; 2048 Hz gives a 1024 Hz Nyquist cutoff",
    )
    parser.add_argument("--checkpoint-interval-hours", type=float, default=1.0)
    parser.add_argument(
        "--uncertainty-limit",
        type=float,
        default=EVIDENCE_UNCERTAINTY_LIMIT,
        help="Reported TI uncertainty (nats) above which a model's evidence is "
             "recorded as non-converged. Flags the run; does not discard it.",
    )
    parser.add_argument(
        "--free-sky",
        action="store_true",
        help="Let BayesWave sample the sky instead of fixing it to the manifest "
             "direction. Use this to test whether a poor signal-vs-glitch Bayes "
             "factor comes from a mis-specified fixed sky or from a genuine lack "
             "of coherent evidence.",
    )
    parser.add_argument(
        "--allow-onsource-psd",
        action="store_true",
        help="Permit a bundle with no off-source stretch, so BayesWave estimates "
             "its PSD from the analysis segment itself. This is scientifically "
             "invalid for evidence comparison -- BayesLine is left almost "
             "unconstrained and the noise evidence moves ~100 nats between chain "
             "seeds -- and exists only to reproduce pre-fix runs.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="write frame/cache inputs but do not run BayesWave",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="parse an already completed output directory",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="write inputs and execute BayesWave plus BayesWavePost",
    )
    parser.add_argument("--skip-post", action="store_true")
    parser.add_argument("--overwrite-frames", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    modes = int(args.prepare_only) + int(args.collect_only) + int(args.execute)
    if modes > 1:
        raise ValueError(
            "choose only one of --prepare-only, --collect-only, --execute"
        )

    settings = RunSettings(
        iterations=args.iterations,
        burnin=args.burnin,
        chains=args.chains,
        threads=args.threads,
        seed=args.seed,
        checkpoint_interval_hours=args.checkpoint_interval_hours,
        sample_rate=args.sample_rate,
        fix_sky=not args.free_sky,
    )
    settings.validate()
    manifest_path = args.manifest.resolve()
    manifest = load_event_manifest(manifest_path)
    output_dir = args.output.resolve()
    inputs = detector_inputs(
        manifest,
        manifest_path,
        args.event_class,
        output_dir,
        sample_rate=settings.sample_rate,
        allow_onsource_psd=args.allow_onsource_psd,
    )
    flow, fmax = (float(value) for value in manifest["band"])
    if flow <= 0 or fmax <= flow:
        raise ValueError("manifest band must satisfy 0 < flow < fmax")
    if fmax >= settings.sample_rate / 2.0:
        raise ValueError(
            "manifest fmax must be below the BayesWave Nyquist frequency"
        )

    bayeswave_value = args.bayeswave_executable
    post_value = args.post_executable
    if args.execute:
        bayeswave_value = _resolve_executable(bayeswave_value)
        post_value = _resolve_executable(post_value)
    run_command = bayeswave_command(
        bayeswave_value,
        inputs,
        output_dir,
        flow,
        fmax,
        manifest.get("sky"),
        settings,
    )
    post_command = bayeswave_post_command(
        post_value, inputs, output_dir, flow, fmax, settings
    )

    print(f"BayesWave:     {shlex.join(run_command)}", flush=True)
    print(f"BayesWavePost: {shlex.join(post_command)}", flush=True)
    if not modes:
        print("dry run only; pass --prepare-only or --execute", flush=True)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.collect_only:
        result = collect_result(
            manifest, manifest_path, args.event_class, output_dir, settings
        )
        _write_json(output_dir / "result.json", result)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0

    prepare_frames(inputs, overwrite=args.overwrite_frames)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "event_class": args.event_class,
        "detectors": list(manifest["detectors"]),
        "band": [flow, fmax],
        "inputs": [
            {
                **asdict(item),
                "bundle": str(item.bundle),
                "frame": str(item.frame),
                "cache": str(item.cache),
            }
            for item in inputs
        ],
        "settings": asdict(settings),
        "bayeswave_command": run_command,
        "bayeswave_post_command": post_command,
    }
    metadata_path = output_dir / "run_metadata.json"
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text())
        # A completed evidence.dat is reused as-is, so a settings change here
        # would silently return the PREVIOUS run's Bayes factor under the new
        # settings -- e.g. a --free-sky rerun reporting the fixed-sky result.
        previous_settings = dict(previous.get("settings") or {})
        if previous_settings:
            previous_settings.setdefault("fix_sky", True)  # pre-dates the flag
            if previous_settings != asdict(settings):
                differing = sorted(
                    key
                    for key in set(previous_settings) | set(asdict(settings))
                    if previous_settings.get(key) != asdict(settings).get(key)
                )
                raise RuntimeError(
                    f"{output_dir} holds a run with different settings "
                    f"({', '.join(differing)}). Use a fresh output directory."
                )
        for key in (
            "sampling_elapsed_seconds",
            "post_elapsed_seconds",
            "elapsed_seconds",
        ):
            if key in previous:
                metadata[key] = previous[key]
    _write_json(metadata_path, metadata)
    if args.prepare_only:
        print(f"prepared inputs under {output_dir}", flush=True)
        return 0

    evidence_path = output_dir / "evidence.dat"
    sampling_elapsed = 0.0
    post_elapsed = 0.0
    # Resample when there is no COMPLETE evidence.dat: a partial file from a run
    # that died/checkpointed mid-sampling must not satisfy the skip check (it
    # would skip re-sampling forever). Each _run resumes from the checkpoint;
    # BayesWave exits 77 when it checkpoints at a time budget, so we re-invoke
    # to continue until it finishes (exit 0 + complete evidence.dat) -- if the
    # budget is the SLURM wall, the resume is killed and a job resubmit continues.
    if not _evidence_complete(evidence_path):
        started = time.perf_counter()
        for attempt in range(1, args.max_resumes + 1):
            code = _run(run_command, output_dir, "bayeswave.log", check=False)
            if _evidence_complete(evidence_path):
                break
            if code == BAYESWAVE_CHECKPOINT_EXIT:
                print(f"BayesWave checkpointed (exit 77); resuming (attempt {attempt}/"
                      f"{args.max_resumes})", flush=True)
                continue
            raise RuntimeError(
                f"BayesWave exited {code} without a complete evidence.dat at "
                f"{evidence_path}; inspect bayeswave.log in that directory."
            )
        sampling_elapsed = time.perf_counter() - started
        metadata["sampling_elapsed_seconds"] = sampling_elapsed
        _write_json(metadata_path, metadata)
    else:
        sampling_elapsed = float(metadata.get("sampling_elapsed_seconds", 0.0))
    if not _evidence_complete(evidence_path):
        raise RuntimeError(
            f"BayesWave still has no complete evidence.dat at {evidence_path} after "
            f"{args.max_resumes} resume attempts -- it likely hit the SLURM wall. "
            "Resubmit the job (it resumes from the checkpoint) or raise --time. "
            "See bayeswave.log."
        )
    if not args.skip_post:
        signal_stats = output_dir / "post/signal/signal_stats.dat.geo"
        if not signal_stats.is_file():
            started = time.perf_counter()
            try:
                _run(post_command, output_dir, "bayeswave_post.log")
            except subprocess.CalledProcessError as exc:
                # The ranking statistic (signal-vs-glitch log Bayes factor) is
                # derived from evidence.dat, written by BayesWave above.
                # BayesWavePost only adds a diagnostic reconstructed SNR, and it
                # has a known crash in anderson_darling_test/gsl_sort on short
                # chains. A Post failure must not discard a completed evidence.
                print(
                    f"WARNING: BayesWavePost failed ({exc}); continuing without "
                    "the reconstructed-SNR diagnostic. See bayeswave_post.log.",
                    flush=True,
                )
            post_elapsed = time.perf_counter() - started
        else:
            post_elapsed = float(metadata.get("post_elapsed_seconds", 0.0))
        if not signal_stats.is_file():
            print(
                f"WARNING: BayesWavePost produced no {signal_stats}; "
                "result.json will have signal_reconstructed_snr_median = null.",
                flush=True,
            )
    elapsed = sampling_elapsed + post_elapsed
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    metadata["sampling_elapsed_seconds"] = sampling_elapsed
    metadata["post_elapsed_seconds"] = post_elapsed
    metadata["elapsed_seconds"] = elapsed
    _write_json(metadata_path, metadata)
    result = collect_result(
        manifest,
        manifest_path,
        args.event_class,
        output_dir,
        settings,
        elapsed_seconds=elapsed,
        inputs=inputs,
        uncertainty_limit=args.uncertainty_limit,
    )
    _write_json(output_dir / "result.json", result)
    quality = result["evidence_quality"]
    if not quality["converged"]:
        failed = [
            f"{model} (+/-{result['evidence_uncertainty'][model]:.3g} nats)"
            for model, ok in quality["per_model_converged"].items()
            if not ok
        ]
        # Loud, but not fatal: the evidences are still archived so the failure
        # rate can be measured. Re-seed this run rather than using its numbers.
        print(
            f"WARNING: thermodynamic integration did not converge for "
            f"{', '.join(failed)}; limit is {quality['uncertainty_limit_nats']:.3g} "
            "nats. This run's Bayes factor cannot resolve its own sign -- "
            "re-run with a different --seed and count this as a failure.",
            flush=True,
        )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
