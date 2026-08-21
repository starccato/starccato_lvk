"""Consolidate lnO (VAE) and BayesWave campaign results into one HDF5 file.

Scans the per-event JSON/`.dat` outputs scattered across
``RESULTS_ROOT/<lno_campaign>/rn_*/results/*.json`` and
``RESULTS_ROOT/<bw_campaign>/bw_fixedsky/e*/<class>/`` and writes a single
queryable HDF5 file with:

  /lno/<cohort>/<class>/            columnar evidence/QC arrays + raw_json
  /lno_baseline/<cohort>/<class>/   matched-filter SNR baseline (separate
                                     schema from the morphZ evidence results)
  /bayeswave/<campaign>/<class>/    columnar evidence arrays + raw_json
  /bayeswave/<campaign>/<class>/posteriors/e<index>/
                                     posterior waveform draws, whitened data,
                                     median reconstruction, time/frequency axes
                                     and the median signal-model PSD (kept only
                                     because plot_waveform_reconstruction.py
                                     whitens our VAE waveform through it)

Every row-oriented group also gets a ``raw_json`` variable-length-string
dataset holding the untouched source JSON, so nothing is lost even though
only a curated subset of fields is promoted to typed columns.

Usage:
    python studies/build_combined_results.py \
        --results-root /fred/oz303/avajpeyi/results/starccato_lvk \
        --lno-campaign nuts_morphlnz_v044 \
        --bw-campaigns bwcomp_nml_v044_ccsn:inj_ccsn bwcomp_nml_v044_glitch:real_glitch \
        --out /fred/oz303/avajpeyi/results/starccato_lvk/combined_results_nuts_morphlnz_v044.h5
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

NAN = float("nan")


def _git_commit(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _get(d: dict, *path, default=NAN):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if cur is not None else default


def _replace(group: h5py.Group, name: str, **kwargs) -> None:
    """Create a dataset, replacing any existing one of the same name."""
    if name in group:
        del group[name]
    group.create_dataset(name, compression="gzip", compression_opts=4, **kwargs)


def _add_if_absent(group: h5py.Group, name: str, data) -> bool:
    """Create a dataset only if absent; never clobber an archived one.

    Posterior products are pruned from disk once archived, so a rebuild must
    carry forward what it can no longer re-read. Overwriting here previously
    destroyed the draws for 846 already-pruned events.

    The one exception is repairing a float32 dataset that underflowed to zero
    when the source .dat still exists (see ``_narrow``). That is not clobbering
    good data -- the stored array is all zeros and carries no information -- and
    the source is right there. If the source is gone, the damaged array is left
    alone rather than replaced with nothing.
    """
    if name in group:
        existing = group[name]
        fresh = np.asarray(data)
        underflowed = False
        if (
            existing.dtype == np.float32
            and fresh.dtype == np.float64
            and existing.shape == fresh.shape
            and existing.size
        ):
            stored = existing[:]
            # Detect the damage directly rather than assuming an all-zero array:
            # values just above float32's subnormal floor survive the cast, so a
            # ruined PSD is typically mostly -- not entirely -- zeros.
            underflowed = bool(np.any((stored == 0.0) & (fresh != 0.0)))
        if not underflowed:
            return False
        del group[name]
    group.create_dataset(name, data=data, compression="gzip", compression_opts=4)
    return True


def _write_vlen_json(group: h5py.Group, name: str, raw_jsons: list[str]) -> None:
    dt = h5py.string_dtype(encoding="utf-8")
    _replace(group, name, data=np.array(raw_jsons, dtype=object), dtype=dt)


def _write_cols(group: h5py.Group, cols: dict[str, list]) -> None:
    for key, values in cols.items():
        arr = np.asarray(values)
        if arr.dtype.kind in ("U", "S", "O"):
            dt = h5py.string_dtype(encoding="utf-8")
            _replace(group, key, data=np.array(values, dtype=object), dtype=dt)
        else:
            _replace(group, key, data=arr)


# --------------------------------------------------------------------------
# lnO (VAE / morphZ evidence) results
# --------------------------------------------------------------------------

def collect_lno(results_root: Path, campaign: str, h5f: h5py.File) -> int:
    campaign_dir = results_root / campaign
    n_written = 0
    for results_dir in sorted(campaign_dir.glob("*/results")):
        cohort = results_dir.parent.name  # e.g. rn_H1_L1, rn_H1_blipH1
        by_class: dict[str, list[Path]] = {}
        for f in sorted(results_dir.glob("e*_*.json")):
            # filename: e<index>_<class>.json  (class may itself contain
            # underscores, e.g. inj_ccsn, inj_ccsn_baseline, real_glitch)
            stem = f.stem
            idx_str, _, cls = stem.partition("_")
            if not idx_str.startswith("e") or not idx_str[1:].isdigit():
                continue
            by_class.setdefault(cls, []).append(f)

        for cls, files in sorted(by_class.items()):
            is_baseline = cls.endswith("_baseline")
            rows: list[dict] = []
            raw_jsons: list[str] = []
            for f in sorted(files, key=lambda p: int(p.stem.split("_")[0][1:])):
                text = f.read_text()
                try:
                    d = json.loads(text)
                except json.JSONDecodeError:
                    continue
                rows.append(d)
                raw_jsons.append(text)
            if not rows:
                continue

            group_root = "lno_baseline" if is_baseline else "lno"
            grp = h5f.require_group(f"{group_root}/{cohort}/{cls}")

            if is_baseline:
                cols = {
                    "index": [int(_get(d, "index", default=-1)) for d in rows],
                    "mf_snr": [float(_get(d, "mf_snr")) for d in rows],
                    "new_snr": [float(_get(d, "new_snr")) for d in rows],
                    "mf_snr_H1": [float(_get(d, "per_det", "H1", "mf_snr")) for d in rows],
                    "mf_snr_L1": [float(_get(d, "per_det", "L1", "mf_snr")) for d in rows],
                }
            else:
                cols = {
                    "index": [int(_get(d, "index", default=-1)) for d in rows],
                    "blip_ifo": [str(_get(d, "blip_ifo", default="")) for d in rows],
                    "logZ_signal": [float(_get(d, "logZ_signal")) for d in rows],
                    "logZ_signal_err": [float(_get(d, "logZ_signal_err")) for d in rows],
                    "logZ_glitch": [float(_get(d, "logZ_glitch")) for d in rows],
                    "logZ_glitch_H1": [float(_get(d, "logZ_glitch_by_detector", "H1")) for d in rows],
                    "logZ_glitch_L1": [float(_get(d, "logZ_glitch_by_detector", "L1")) for d in rows],
                    "logZ_glitch_err_H1": [float(_get(d, "logZ_glitch_err_by_detector", "H1")) for d in rows],
                    "logZ_glitch_err_L1": [float(_get(d, "logZ_glitch_err_by_detector", "L1")) for d in rows],
                    "logZ_noise_H1": [float(_get(d, "logZ_noise_by_detector", "H1")) for d in rows],
                    "logZ_noise_L1": [float(_get(d, "logZ_noise_by_detector", "L1")) for d in rows],
                    "log_odds": [float(_get(d, "log_odds")) for d in rows],
                    "evidence_failures": [int(_get(d, "evidence_failures", default=0)) for d in rows],
                    "evidence_fallbacks": [int(_get(d, "evidence_fallbacks", default=0)) for d in rows],
                    "data_quality_H1_mean": [float(_get(d, "data_quality", "H1", "mean")) for d in rows],
                    "data_quality_L1_mean": [float(_get(d, "data_quality", "L1", "mean")) for d in rows],
                    "nuts_divergences_signal": [
                        int(_get(d, "nuts_diagnostics", "signal", "divergences", default=0)) for d in rows
                    ],
                    "manifest_fingerprint": [str(_get(d, "manifest_fingerprint", default="")) for d in rows],
                }
            _write_cols(grp, cols)
            _write_vlen_json(grp, "raw_json", raw_jsons)
            n_written += len(rows)
    return n_written


# --------------------------------------------------------------------------
# BayesWave results + posterior waveform draws
# --------------------------------------------------------------------------

def _narrow(values: np.ndarray) -> np.ndarray:
    """Store as float32 only where that is lossless in magnitude.

    Whitened waveforms and time axes are O(1) and halve in size for free, but a
    PSD in physical strain units sits near 1e-46 -- far below float32's smallest
    subnormal (~1.4e-45) -- so the naive cast silently flushed every PSD value to
    zero. That destroyed the common-whitening reference the VAE/BayesWave
    waveform overlay needs: of the v0.44 archive, 709 stored PSDs underflowed and
    132 were malformed, leaving no usable pair.

    Deciding per array rather than per dataset name means a future product with
    extreme dynamic range is protected without anyone remembering to add it.
    """
    finite = values[np.isfinite(values)]
    nonzero = finite[finite != 0.0]
    if nonzero.size:
        magnitude = np.abs(nonzero)
        info = np.finfo(np.float32)
        if magnitude.min() < info.tiny or magnitude.max() > info.max:
            return values.astype(np.float64)
    return values.astype(np.float32)


def _add_or_upgrade_physical_psd(
    group: h5py.Group, name: str, data: np.ndarray
) -> bool:
    """Archive a physical PSD, repairing a float32-underflowed one in place.

    Named separately from ``_add_if_absent`` because the PSD is the dataset the
    float32 cast actually destroyed, and a caller archiving one should say so.
    Returns True when the stored array was created or repaired.
    """
    return _add_if_absent(group, name, data)


def _load_dat(path: Path, dtype=None) -> np.ndarray | None:
    """Load a BayesWave .dat table, salvaging truncated files.

    Runs killed mid-write (the inode quota filling up, a scancel during
    post-processing) leave a final short row, and ``loadtxt`` then rejects the
    whole file -- discarding the complete posterior draws that precede it. Keep
    every whole row instead: 26 valid draws are worth far more than none.

    Parsing is always done in float64; only the stored precision is narrowed,
    and only where that cannot underflow (see ``_narrow``). Pass an explicit
    ``dtype`` to skip that decision and pin the result -- callers that already
    know a table is physical (a PSD) need not rely on the heuristic.
    """
    if not path.is_file():
        return None
    cast = (lambda a: a.astype(dtype)) if dtype is not None else _narrow
    try:
        return cast(np.loadtxt(path, dtype=np.float64))
    except ValueError:
        rows: list[list[str]] = []
        ncol: int | None = None
        with path.open() as fh:
            for line in fh:
                parts = line.split()
                if not parts:
                    continue
                if ncol is None:
                    ncol = len(parts)
                if len(parts) != ncol:
                    break  # truncated tail; everything before it is intact
                rows.append(parts)
        if not rows:
            return None
        try:
            return cast(np.asarray(rows, dtype=np.float64))
        except ValueError:
            return None
    except Exception:
        return None


def collect_bayeswave(results_root: Path, campaign: str, cls: str, h5f: h5py.File,
                       keep_posteriors: bool = True) -> int:
    campaign_dir = results_root / campaign / "bw_fixedsky"
    if not campaign_dir.is_dir():
        return 0
    event_dirs = sorted(
        (p for p in campaign_dir.glob(f"e*/{cls}") if (p / "result.json").is_file()),
        key=lambda p: int(p.parent.name[1:]),
    )
    if not event_dirs:
        return 0

    rows: list[dict] = []
    raw_jsons: list[str] = []
    indices: list[int] = []
    for d in event_dirs:
        text = (d / "result.json").read_text()
        try:
            r = json.loads(text)
        except json.JSONDecodeError:
            continue
        rows.append(r)
        raw_jsons.append(text)
        indices.append(int(d.parent.name[1:]))

    grp = h5f.require_group(f"bayeswave/{campaign}/{cls}")
    cols = {
        "index": indices,
        "logZ_signal": [float(_get(r, "logZ_signal")) for r in rows],
        "logZ_glitch": [float(_get(r, "logZ_glitch")) for r in rows],
        "logZ_noise": [float(_get(r, "logZ_noise")) for r in rows],
        "evidence_unc_signal": [float(_get(r, "evidence_uncertainty", "signal")) for r in rows],
        "evidence_unc_glitch": [float(_get(r, "evidence_uncertainty", "glitch")) for r in rows],
        "evidence_unc_noise": [float(_get(r, "evidence_uncertainty", "noise")) for r in rows],
        "log_bayeswave_signal_glitch": [float(_get(r, "log_bayeswave_signal_glitch")) for r in rows],
        "log_bayeswave_signal_glitch_unc": [
            float(_get(r, "log_bayeswave_signal_glitch_uncertainty")) for r in rows
        ],
        "target_snr": [float(_get(r, "target_snr")) for r in rows],
        "signal_reconstructed_snr_median": [
            float(_get(r, "signal_reconstructed_snr_median")) for r in rows
        ],
        "signal_reconstructed_snr_H1": [
            float(_get(r, "signal_reconstructed_snr_per_detector", "H1")) for r in rows
        ],
        "signal_reconstructed_snr_L1": [
            float(_get(r, "signal_reconstructed_snr_per_detector", "L1")) for r in rows
        ],
        "elapsed_seconds": [float(_get(r, "elapsed_seconds")) for r in rows],
        # Provenance. A "recovered" row finished sampling but was rejected by the
        # evidence check, so its numbers come from bayeswave.log or from an
        # evidence.dat whose uncertainty underflowed; it has no posterior draws.
        # Filter on these before using a row as though it were a full run.
        "recovered": [int(bool(_get(r, "recovered", default=False))) for r in rows],
        "degenerate_uncertainty": [
            int(bool(_get(r, "degenerate_uncertainty", default=False))) for r in rows
        ],
        # A successful result.json does not prove that its posterior products
        # survived post-processing or pruning. Report only material present in
        # the live result tree or already embedded in this archive.
        "posteriors_available": [
            int(
                (d / "post" / "signal").is_dir()
                or (
                    "posteriors" in grp
                    and f"e{idx}" in grp["posteriors"]
                )
            )
            for d, idx in zip(event_dirs, indices)
        ],
        "evidence_source": [
            str(_get(r, "evidence_source", default="bayeswave_post")) for r in rows
        ],
    }
    _write_cols(grp, cols)
    _write_vlen_json(grp, "raw_json", raw_jsons)

    if keep_posteriors:
        post_grp = grp.require_group("posteriors")
        for d, idx in zip(event_dirs, indices):
            post_signal = d / "post" / "signal"
            post_root = d / "post"
            if not post_signal.is_dir():
                continue
            ev_grp = post_grp.require_group(f"e{idx}")
            for ifo in ("H1", "L1"):
                draws = _load_dat(post_signal / f"signal_recovered_whitened_waveform_{ifo}.dat")
                if draws is not None:
                    _add_if_absent(ev_grp, f"whitened_waveform_draws_{ifo}", draws)
                data = _load_dat(post_root / f"whitened_data_{ifo}.dat")
                if data is not None:
                    _add_if_absent(ev_grp, f"whitened_data_{ifo}", data)
                # The median signal-model PSD is not kept for its own sake: it is
                # what studies/plot_waveform_reconstruction.py whitens OUR VAE
                # waveform with, so the morphology overlay compares like with
                # like. Archiving it here is what makes it safe to delete the
                # post/ directories afterwards.
                psd = _load_dat(
                    post_signal / f"signal_median_PSD_{ifo}.dat",
                    dtype=np.float64,
                )
                if psd is not None:
                    _add_or_upgrade_physical_psd(
                        ev_grp, f"signal_median_psd_{ifo}", psd
                    )
                # Median reconstruction: recoverable from the draws, but cheap
                # and it is what most summary figures actually plot.
                med = _load_dat(post_signal / f"signal_median_time_domain_waveform_{ifo}.dat")
                if med is not None:
                    _add_if_absent(ev_grp, f"median_time_domain_waveform_{ifo}", med)
            for axis in ("timesamp", "freqsamp"):
                arr = _load_dat(post_root / f"{axis}.dat")
                if arr is not None:
                    _add_if_absent(ev_grp, axis, arr)
    return len(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--lno-campaign", required=True)
    p.add_argument("--bw-campaigns", nargs="*", default=[],
                    help="campaign_dir:class pairs, e.g. bwcomp_nml_v044_ccsn:inj_ccsn")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-posteriors", action="store_true",
                    help="skip BayesWave posterior waveform draws (evidence tables only)")
    args = p.parse_args()

    repo = Path(__file__).resolve().parents[1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".h5.tmp")
    # Start from the existing archive when there is one: posterior products are
    # deleted from disk once archived, so a from-scratch rebuild would silently
    # drop them. Columnar tables are still refreshed from result.json below.
    if args.out.is_file():
        shutil.copy2(args.out, tmp_out)
    with h5py.File(tmp_out, "a") as h5f:
        h5f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        h5f.attrs["git_commit"] = _git_commit(repo)
        h5f.attrs["results_root"] = str(args.results_root)
        h5f.attrs["lno_campaign"] = args.lno_campaign
        h5f.attrs["bw_campaigns"] = json.dumps(args.bw_campaigns)
        h5f.attrs["schema"] = (
            "/lno/<cohort>/<class>/{index,logZ_*,log_odds,...,raw_json}; "
            "/lno_baseline/<cohort>/<class>/{index,mf_snr,new_snr,...}; "
            "/bayeswave/<campaign>/<class>/{index,logZ_*,log_bayeswave_signal_glitch,...,raw_json}; "
            "/bayeswave/<campaign>/<class>/posteriors/e<index>/"
            "{whitened_waveform_draws_*,whitened_data_*,signal_median_psd_*,"
            "median_time_domain_waveform_*,timesamp,freqsamp}"
        )

        n_lno = collect_lno(args.results_root, args.lno_campaign, h5f)
        print(f"lnO: {n_lno} rows written", file=sys.stderr)

        n_bw = 0
        for spec in args.bw_campaigns:
            campaign, _, cls = spec.partition(":")
            n = collect_bayeswave(args.results_root, campaign, cls, h5f,
                                   keep_posteriors=not args.no_posteriors)
            print(f"BayesWave {campaign}/{cls}: {n} rows written", file=sys.stderr)
            n_bw += n

        h5f.attrs["n_lno_rows"] = n_lno
        h5f.attrs["n_bayeswave_rows"] = n_bw

    tmp_out.replace(args.out)
    print(f"wrote {args.out} (lno={n_lno} rows, bayeswave={n_bw} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
