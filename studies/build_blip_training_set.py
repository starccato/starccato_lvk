"""Phase 1 step 1: build the blip-v2 training set from real O3a cores.

Extracts in the 300-800 Hz analysis band (NOT the wide band -- see
docs/blip_prior_rebuild_plan.md, "RESOLVED 2026-08-06": a 512-sample core
cannot hold a 30 Hz high-pass's impulse response, so wide-band extraction was
abandoned). No gengli mixing: gengli's in-band power fraction is 0.0001,
contributing nothing where the likelihood looks.

Pipeline per event: whiten with its own off-source PSD -> locate peak ->
quality cut (in-band peak/floor >= 10) -> extract a 512-sample core,
sign-aligned -> split by physical event -> PCA-denoise (basis fit only on
training events, k=8) -> un-whiten back to raw strain -> augment each
partition independently with the negated copy
(the VAE amplitude is exp(log_amp) > 0 and cannot flip polarity, so the
decoder must see both signs) -> write a fixed-split .npz TrainValData.load()
reads without reshuffling augmented rows (source=<path to this file>.npz).

Also saves three diagnostic figures per a handful of example events, so the
pipeline's effect is visible rather than asserted:
  - fig_stage_raw_vs_denoised_<i>.pdf: whitened core before/after PCA denoise
  - fig_stage_unwhitened_<i>.pdf: final raw-strain training waveform
  - fig_pca_spectrum.pdf: variance explained vs component, training events

    ./.venv/bin/python studies/build_blip_training_set.py \
        --l1-dir ../blip_train_o3a/L1 --h1-dir ../blip_train_o3a/H1 \
        --out ../blip_train_grouped/blip_o3a_grouped.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from blip_core_extract import (
    CORE_HALF_WIDTH,
    extract_core,
    locate_peak,
    pca_denoise,
    peak_to_floor,
    unwhiten,
    whiten_bundle,
)
from blip_stratified_sample import load_catalog

NARROW_FLOW, NARROW_FMAX = 300.0, 800.0
PTF_THRESHOLD = 10.0
PCA_K = 8  # flat-in-k plateau measured in Phase 0c (0.894 at k=3, 0.907 at k=15)


def collect_cores(stratified_dir: Path, ifo: str, run: str) -> list[dict]:
    """Whitened + raw cores for every bundle passing the quality cut.

    GravitySpy carries duplicate rows for the same physical glitch (repeated
    pipeline triggers / re-classification passes on one event) -- confirmed
    directly on H1 O3a: 8 distinct events appear as 12 extra rows, one
    triplicated. Deduplicating by GPS (encoded in the bundle filename) before
    the quality cut keeps one copy per physical event; without it those
    events would be weighted 2-3x in the training set.
    """
    catalog = load_catalog(ifo, run)
    out = []
    seen_gps: set[str] = set()
    n_bundles = 0
    n_dropped_dup = 0
    n_dropped_ptf = 0
    for b in sorted(stratified_dir.glob(f"e*/{ifo}/analysis_bundle_*.hdf5")):
        n_bundles += 1
        gps_tag = b.stem.rsplit("_", 1)[-1]
        if gps_tag in seen_gps:
            n_dropped_dup += 1
            continue
        seen_gps.add(gps_tag)
        row = int(b.parent.parent.name[1:])
        seg = whiten_bundle(b, ifo, flow=NARROW_FLOW, fmax=NARROW_FMAX)
        pk = locate_peak(seg, search_half_width_ms=250.0)
        ptf = peak_to_floor(seg, pk)
        if ptf < PTF_THRESHOLD:
            n_dropped_ptf += 1
            continue
        core_wh = extract_core(seg, pk, sign_align=True)
        out.append({
            "ifo": ifo, "row": row, "ptf": ptf,
            "event_id": f"{ifo}:{gps_tag}",
            "bundle": str(b.resolve()),
            "peak_frequency": float(catalog.iloc[row].peak_frequency),
            "core_wh": core_wh, "seg": seg, "peak_idx": pk,
        })
    # Full attrition chain -- Phase 1 reporting needs pre/post dedup and
    # pre/post quality-cut counts, not just the surviving total.
    print(f"  {ifo}: {n_bundles} bundles -> {n_bundles - n_dropped_dup} after "
          f"GPS dedup (-{n_dropped_dup} duplicate rows) -> {len(out)} after "
          f"peak/floor>={PTF_THRESHOLD:.0f} (-{n_dropped_ptf} below threshold)")
    return out


def fit_grouped_preprocessor(cores, *, seed=0, train_fraction=0.8, rank=PCA_K):
    """Split physical events, then fit the denoiser on training cores only."""
    ids = [c["event_id"] for c in cores]
    if len(set(ids)) != len(ids):
        raise ValueError("Deduplicate physical events before splitting")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    order = np.random.RandomState(seed).permutation(len(cores))
    cut = int(train_fraction * len(cores))
    if cut <= rank or cut == len(cores):
        raise ValueError("Insufficient training or validation events")
    train, val = order[:cut], order[cut:]
    x = np.asarray([cores[i]["core_wh"] for i in train])
    mean = x.mean(axis=0)
    _, singular, basis = np.linalg.svd(x - mean, full_matrices=False)
    return train, val, mean, basis[:rank], singular


def write_grouped_dataset(cores, destination, *, seed=0, train_fraction=0.8):
    train, val, mean, basis, singular = fit_grouped_preprocessor(
        cores, seed=seed, train_fraction=train_fraction
    )
    arrays, groups = {}, {}
    for name, indices in [("train", train), ("val", val)]:
        rows, ids = [], []
        for i in indices:
            c = cores[i]
            denoised = mean + (c["core_wh"] - mean) @ basis.T @ basis
            waveform = _read_back_core(
                unwhiten(denoised, c["seg"], c["peak_idx"]), c["peak_idx"]
            )
            rows.extend([waveform, -waveform])
            ids.extend([c["event_id"], c["event_id"]])
        arrays[name] = np.asarray(rows)
        groups[name] = np.asarray(ids)
    # Even the global conditioning scale is fitted only on training events.
    scale = float(np.std(arrays["train"]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training waveforms have invalid scale")
    metadata = {
        "schema_version": 1, "data_seed": seed, "train_fraction": train_fraction,
        "grouping": "detector plus integer GPS second; duplicate pipeline rows removed before selection",
        "train_event_ids": [cores[i]["event_id"] for i in train],
        "validation_event_ids": [cores[i]["event_id"] for i in val],
        "preprocessing": "event-local PSD whitening and peak/floor>=10 selection; training-only PCA8 denoising; event-local unwhitening; sign augmentation after split",
        "pca_rank": len(basis), "train_fitted_scale": scale,
        "denoiser_sha256": hashlib.sha256(mean.tobytes() + basis.tobytes()).hexdigest(),
        "sources": [{k: c[k] for k in ["event_id", "ifo", "row", "ptf", "bundle"]} |
                    {"sha256": hashlib.sha256(Path(c["bundle"]).read_bytes()).hexdigest()} for c in cores],
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, train=arrays["train"] / scale, val=arrays["val"] / scale,
             train_groups=groups["train"], val_groups=groups["val"],
             split_metadata=np.asarray(json.dumps(metadata)))
    np.savez(destination.with_name(destination.stem + "_denoiser.npz"),
             mean=mean, basis=basis, singular_values=singular)
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return metadata


def _read_back_core(unwhitened: np.ndarray, peak_idx: int) -> np.ndarray:
    """Cut the un-whitened waveform back out around the SAME index it was put at.

    `unwhiten` pads the core into the segment centred on `centre_idx=peak_idx`
    (it takes no default precisely so a caller cannot silently assume the
    midpoint -- see its docstring). Reading the result back out at the segment
    midpoint instead reintroduces exactly the misalignment that requirement
    exists to prevent, one level up: measured on the real O3a sample, peaks sit
    0-5 samples from the midpoint for most events but 841 samples away for one
    of the first twelve L1 bundles -- past the 256-sample half-width, so that
    event's training waveform was cut from a window the core never occupied.
    Even the small offsets matter: a hard line notch has a long, sinc-like
    impulse response, and a 1-2 sample misplacement collapses the match.
    """
    return unwhitened[peak_idx - CORE_HALF_WIDTH: peak_idx + CORE_HALF_WIDTH]


def make_plots(cores: list[dict], outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    all_wh = np.array([c["core_wh"] for c in cores])
    mean = all_wh.mean(axis=0)
    _, _, vt = np.linalg.svd(all_wh - mean, full_matrices=False)

    # --- PCA variance-explained spectrum -----------------------------------
    _, s, _ = np.linalg.svd(all_wh - mean, full_matrices=False)
    var = s**2 / np.sum(s**2)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(np.arange(1, len(var) + 1)[:30], np.cumsum(var)[:30], "o-", ms=3)
    ax.axvline(PCA_K, color="r", ls="--", lw=1, label=f"k={PCA_K} (used)")
    ax.set_xlabel("number of PCA components")
    ax.set_ylabel("cumulative variance explained")
    ax.set_title(f"Blip core PCA spectrum (n={len(cores)} real O3a cores)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "fig_pca_spectrum.pdf")
    plt.close(fig)

    # --- per-event stages: raw whitened core vs PCA-denoised, and the
    # final un-whitened (raw strain) training waveform ----------------------
    rng = np.random.default_rng(0)
    example_idx = rng.choice(len(cores), size=min(6, len(cores)), replace=False)
    t_ms = (np.arange(2 * CORE_HALF_WIDTH) - CORE_HALF_WIDTH) / 4096.0 * 1e3

    fig, axes = plt.subplots(len(example_idx), 2, figsize=(8, 2.2 * len(example_idx)))
    if len(example_idx) == 1:
        axes = axes[None, :]
    for row_i, idx in enumerate(example_idx):
        c = cores[idx]
        raw = c["core_wh"]
        denoised = mean + (raw - mean) @ vt[:PCA_K].T @ vt[:PCA_K]
        unwh = unwhiten(denoised, c["seg"], c["peak_idx"])
        unwh_core = _read_back_core(unwh, c["peak_idx"])

        ax = axes[row_i, 0]
        ax.plot(t_ms, raw, color="0.5", lw=0.8, label="whitened (raw)")
        ax.plot(t_ms, denoised, color="#0072B2", lw=1.2, label=f"PCA-denoised (k={PCA_K})")
        ax.set_title(f"{c['ifo']} e{c['row']} peak_f={c['peak_frequency']:.0f}Hz ptf={c['ptf']:.1f}",
                    fontsize=8)
        if row_i == 0:
            ax.legend(fontsize=6, loc="upper right")
        ax.set_ylabel("whitened [$\\sigma$]", fontsize=7)

        ax = axes[row_i, 1]
        norm = unwh_core / np.max(np.abs(unwh_core))
        ax.plot(t_ms, norm, color="#D55E00", lw=1.0)
        ax.set_title("final training waveform (peak-normalized)", fontsize=8)
        ax.set_ylabel("strain (norm.)", fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("time [ms]")
    fig.tight_layout()
    fig.savefig(outdir / "fig_stages_examples.pdf")
    plt.close(fig)

    # --- population overlay: all denoised cores, peak-normalized ----------
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for c in cores:
        denoised = mean + (c["core_wh"] - mean) @ vt[:PCA_K].T @ vt[:PCA_K]
        norm = denoised / np.max(np.abs(denoised))
        ax.plot(t_ms, norm, color="0.3", lw=0.3, alpha=0.15)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("whitened, peak-normalized")
    ax.set_title(f"All {len(cores)} denoised cores overlaid (300-800 Hz)")
    fig.tight_layout()
    fig.savefig(outdir / "fig_population_overlay.pdf")
    plt.close(fig)

    print(f"wrote plots to {outdir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--l1-dir", type=Path, required=True)
    p.add_argument("--h1-dir", type=Path, required=True)
    p.add_argument("--run", default="O3a")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plots", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-fraction", type=float, default=0.8)
    args = p.parse_args()

    cores = (
        collect_cores(args.l1_dir, "L1", args.run)
        + collect_cores(args.h1_dir, "H1", args.run)
    )
    print(f"collected {len(cores)} cores passing peak/floor>={PTF_THRESHOLD} "
          f"({sum(1 for c in cores if c['ifo']=='L1')} L1, "
          f"{sum(1 for c in cores if c['ifo']=='H1')} H1)")
    if len(cores) < PCA_K + 2:
        raise SystemExit(f"only {len(cores)} usable cores; need at least {PCA_K + 2}")

    if args.out.exists():
        raise SystemExit("Use a new output filename; do not overwrite historical datasets")
    metadata = write_grouped_dataset(cores, args.out, seed=args.seed,
                                     train_fraction=args.train_fraction)
    if args.plots:
        # These population plots are illustrative only, and are explicitly
        # confined to training events so even their fitted basis is disjoint.
        ids = set(metadata["train_event_ids"])
        make_plots([c for c in cores if c["event_id"] in ids], args.plots)
    print(f"wrote fixed split: {len(metadata['train_event_ids'])} training / "
          f"{len(metadata['validation_event_ids'])} validation events -> {args.out}")


if __name__ == "__main__":
    main()
