"""Phase 1 step 3: the two gates blip-v2 must pass before it can be deployed.

Both gates are scored in the PRODUCTION analysis band (300-800 Hz), not the
wide band. `blip_gengli_ff_by_freq.py` deliberately scored in 30-1024 Hz
because it was asking whether *gengli* was valid on its own low-frequency
population; that question is closed (no gengli mixing -- see
docs/blip_prior_rebuild_plan.md). blip-v2 is trained on 300-800 Hz content and
the likelihood only ever looks in 300-800 Hz, so that is the band its validity
must be measured in.

Gate 1 (`--gate real`): FF against real held-out O3b blips, binned by
GravitySpy peak_frequency. blip-v2 must beat ccsne across the band. The
production gengli-based `blip` decoder is scored alongside as the baseline it
has to improve on. The comparison that matters is RELATIVE (blip-v2 vs ccsne
on the same event) -- absolute FF is strongly population-dependent, so an
absolute bar was tried and retracted earlier in this investigation.

Gate 2 (`--gate ccsn`): FF against held-out CCSN waveforms. This is the
headline risk: a glitch model that fits clicks well may also fit genuine
bounce signals, which would cost signal recall in the full BCR analysis.
FF(blip-v2) must stay LOW here. The targets are the 20% validation split of
the CCSN training set (`TrainValData.load(source="ccsne", seed=0).val`) --
genuinely held out, because the production CCSN decoder was trained with
--data-seed 0 on the same split. Targets are the CLEAN waveforms whitened by a
real O3b PSD rather than noisy injections: this isolates model-vs-model
morphological overlap, which is the quantity that decides whether the glitch
hypothesis can steal a signal. Adding noise would only dilute it toward the
noise-driven FF floor. FF(ccsne) is reported on the same targets as the
ceiling / sanity check (it should be high -- these are its own held-out data).

    ./.venv/bin/python studies/blip_v2_validation.py --gate real --ifo L1 \
        --stratified-dir <o3b L1 dir> --model-dir ../starccato_jax/out_blip_v2
    ./.venv/bin/python studies/blip_v2_validation.py --gate ccsn --ifo L1 \
        --stratified-dir <o3b L1 dir> --model-dir ../starccato_jax/out_blip_v2
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from starccato_jax.data import TrainValData
from starccato_jax.vae import StarccatoVAE

from blip_core_extract import CORE_HALF_WIDTH, unwhiten
from blip_fitting_factors import WAVEFORM_N, _fitting_factor, _whitened_target
from blip_stratified_sample import FREQ_BINS, load_catalog
from build_blip_training_set import PCA_K, _read_back_core, collect_cores


def _seg_whitener(seg):
    """The same whitening operator `_whitened_target` builds, from a segment.

    Identical arithmetic (multiply the rfft by dt/sqrt(S/(4 df))), so targets
    prepared here sit on exactly the footing the other gates use.
    """
    df = 1.0 / (seg.n * seg.dt)
    w = jnp.asarray(np.where(np.isfinite(seg.psd) & (seg.psd > 0), seg.psd, np.inf))

    def whiten(v):
        return jnp.fft.irfft(jnp.fft.rfft(v) * seg.dt / jnp.sqrt(w / (4.0 * df)),
                             n=seg.n)

    return whiten


def _summarise(vals: np.ndarray) -> dict:
    return {
        "n": int(vals.size),
        "median": float(np.median(vals)),
        "p5": float(np.percentile(vals, 5)),
        "p95": float(np.percentile(vals, 95)),
    }


def gate_real(args, decoders: dict) -> dict:
    """FF vs real held-out O3b blips, binned by peak frequency."""
    catalog = load_catalog(args.ifo, args.run)
    bundles = sorted(args.stratified_dir.glob(f"e*/{args.ifo}/analysis_bundle_*.hdf5"))
    # Same GPS dedup rationale as build_blip_training_set.collect_cores:
    # GravitySpy carries repeat rows for one physical glitch.
    # Dedup BEFORE sharding so every shard sees the same event list and the
    # split is a partition of the deduped set.
    seen: set[str] = set()
    deduped = []
    for b in bundles:
        gps_tag = b.stem.rsplit("_", 1)[-1]
        if gps_tag in seen:
            continue
        seen.add(gps_tag)
        deduped.append(b)
    print(f"  {len(bundles)} bundles -> {len(deduped)} after GPS dedup")

    rows = []
    for pos, b in enumerate(deduped):
        if pos % args.nshards != args.shard:
            continue
        row_idx = int(b.parent.parent.name[1:])
        cat_row = catalog.iloc[row_idx]
        try:
            whiten, target, n = _whitened_target(b, args.ifo)
        except Exception as exc:
            print(f"  row{row_idx}: prep failed ({type(exc).__name__})")
            continue
        rec = {"row": row_idx,
               "peak_frequency": float(cat_row.peak_frequency),
               "snr": float(cat_row.snr)}
        for label, dec in decoders.items():
            rec[f"ff_{label}"] = round(
                _fitting_factor(dec, whiten, target, n, seed=row_idx), 4)
        rows.append(rec)
        print(f"  row{row_idx:5d} peak_f={rec['peak_frequency']:6.1f} Hz "
              + "  ".join(f"{k}={rec[k]:.3f}" for k in rec if k.startswith("ff_")))
    return {"rows": rows}


def gate_blipclean(args, decoders: dict) -> dict:
    """FF vs CLEAN held-out O3b blip cores -- the denominator gate 2 needs.

    Gate 1 scores against whole noisy 4 s segments, where the blip occupies
    ~512 of 16384 samples, so its absolute FF (~0.18) is capped by the in-band
    signal fraction and is NOT comparable to gate 2's clean-waveform numbers
    (~0.93). Deciding deployment on "0.93 on CCSN vs 0.18 on blips" would be an
    artifact of that mismatch, not a statement about the model.

    This gate removes the mismatch: it puts held-out O3b blips through exactly
    the treatment gate 2 gives CCSN waveforms -- a clean, noise-free 512-sample
    template padded into the segment and whitened by a real PSD. The ratio
    FF(blip-v2 | CCSN) / FF(blip-v2 | blip) is then a like-for-like measure of
    how blip-specific the decoder actually is.

    Targets are built with the same recipe as the training set (whiten 300-800
    Hz -> peak -> quality cut -> sign-aligned core -> PCA-denoise k=8 ->
    un-whiten), but from O3b, which blip-v2 never saw. The PCA basis is fit on
    the O3b cores themselves: that is target preparation (denoising the thing
    being fitted), not model fitting, and it is applied identically to every
    decoder being compared.
    """
    cores = collect_cores(args.stratified_dir, args.ifo, args.run)
    if len(cores) < PCA_K + 2:
        raise SystemExit(f"only {len(cores)} usable O3b cores; need {PCA_K + 2}")
    all_wh = np.array([c["core_wh"] for c in cores])
    mean = all_wh.mean(axis=0)
    _, _, vt = np.linalg.svd(all_wh - mean, full_matrices=False)

    rows = []
    for pos, c in enumerate(cores):
        if pos % args.nshards != args.shard:
            continue
        seg = c["seg"]
        denoised = mean + (c["core_wh"] - mean) @ vt[:PCA_K].T @ vt[:PCA_K]
        clean = _read_back_core(unwhiten(denoised, seg, c["peak_idx"]), c["peak_idx"])

        whiten = _seg_whitener(seg)
        pad = (seg.n - WAVEFORM_N) // 2
        target = whiten(jnp.asarray(np.pad(clean, (pad, seg.n - WAVEFORM_N - pad))))
        target = target / jnp.linalg.norm(target)

        rec = {"row": c["row"], "peak_frequency": c["peak_frequency"], "ptf": c["ptf"]}
        for label, dec in decoders.items():
            rec[f"ff_{label}"] = round(
                _fitting_factor(dec, whiten, target, seg.n, seed=c["row"]), 4)
        rows.append(rec)
        print(f"  row{c['row']:5d} peak_f={rec['peak_frequency']:6.1f} Hz "
              + "  ".join(f"{k}={rec[k]:.3f}" for k in rec if k.startswith("ff_")))
    return {"rows": rows}


def gate_ccsn(args, decoders: dict) -> dict:
    """FF vs held-out CCSN waveforms -- must stay LOW for blip-v2."""
    val = np.asarray(TrainValData.load(source="ccsne", seed=0).val)
    if args.n_ccsn:
        val = val[: args.n_ccsn]
    # Borrow one real O3b bundle purely for a physically realistic PSD/whitener,
    # so these FFs live on the same whitened footing as gate 1's.
    bundles = sorted(args.stratified_dir.glob(f"e*/{args.ifo}/analysis_bundle_*.hdf5"))
    if not bundles:
        raise SystemExit(f"no bundles under {args.stratified_dir} to source a PSD from")
    whiten, _, n = _whitened_target(bundles[0], args.ifo)
    pad = (n - WAVEFORM_N) // 2

    rows = []
    for i, wf in enumerate(val):
        if i % args.nshards != args.shard:
            continue
        target = whiten(jnp.asarray(np.pad(wf, (pad, n - WAVEFORM_N - pad))))
        target = target / jnp.linalg.norm(target)
        rec = {"index": i}
        for label, dec in decoders.items():
            rec[f"ff_{label}"] = round(
                _fitting_factor(dec, whiten, target, n, seed=i), 4)
        rows.append(rec)
        print(f"  ccsn{i:4d} "
              + "  ".join(f"{k}={rec[k]:.3f}" for k in rec if k.startswith("ff_")))
    return {"rows": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gate", required=True, choices=["real", "ccsn", "blipclean"])
    p.add_argument("--ifo", required=True, choices=["H1", "L1"])
    p.add_argument("--run", default="O3b", choices=["O2", "O3a", "O3b"])
    p.add_argument("--stratified-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True,
                   help="blip-v2 training outdir (StarccatoVAE model_dir)")
    p.add_argument("--n-ccsn", type=int, default=60,
                   help="cap on held-out CCSN targets for --gate ccsn (0 = all)")
    p.add_argument("--outdir", type=Path, default=Path("../blip_v2_validation"))
    # Each fitting factor is 48 restarts x 500 Adam steps on CPU-only JAX, so a
    # full gate is many hours in one process. Sharding lets a SLURM job array
    # split the targets; the per-shard CSVs are merged afterwards. Scoring is
    # independent per target and the RNG seed is derived from the target's own
    # index, so results do not depend on how the work is divided.
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--merge", action="store_true",
                   help="skip scoring; combine existing shard CSVs and report")
    args = p.parse_args()
    if not 0 <= args.shard < args.nshards:
        raise SystemExit(f"--shard must be in [0,{args.nshards})")

    tag = f"{args.gate}_{args.ifo}"

    if args.merge:
        rows = []
        for path in sorted(args.outdir.glob(f"ff_{tag}_shard*.csv")):
            with open(path) as f:
                for r in csv.DictReader(f):
                    rows.append({k: (float(v) if v != "" else np.nan)
                                 for k, v in r.items()})
        if not rows:
            raise SystemExit(f"no shard CSVs matching ff_{tag}_shard*.csv in {args.outdir}")
        print(f"merged {len(rows)} rows from shard CSVs")
        with open(args.outdir / f"ff_{tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        _report(args, rows, tag)
        return

    decoders = {
        "ccsne": "ccsne",
        "blip_prod": "blip",          # gengli-based production decoder (baseline)
        "blip_v2": StarccatoVAE(model_dir=str(args.model_dir)),
    }
    print(f"blip-v2 latent_dim={decoders['blip_v2'].latent_dim} "
          f"data_dim={decoders['blip_v2'].data_dim}")

    gate_fn = {"real": gate_real, "ccsn": gate_ccsn, "blipclean": gate_blipclean}[args.gate]
    result = gate_fn(args, decoders)
    rows = result["rows"]
    if not rows:
        raise SystemExit("no events scored")

    args.outdir.mkdir(parents=True, exist_ok=True)
    shard_tag = tag if args.nshards == 1 else f"{tag}_shard{args.shard:02d}of{args.nshards:02d}"
    with open(args.outdir / f"ff_{shard_tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if args.nshards > 1:
        # A shard sees only its slice; bin medians and win counts are only
        # meaningful over the whole set, so leave them to the merge step
        # (--merge) rather than printing a misleading partial summary.
        print(f"wrote {len(rows)} rows -> {args.outdir / f'ff_{shard_tag}.csv'} "
              f"(shard {args.shard}/{args.nshards}; run --merge for the summary)")
        return

    _report(args, rows, tag)


def _report(args, rows: list[dict], tag: str) -> None:
    labels = [k for k in rows[0] if k.startswith("ff_")]
    arrs = {k: np.array([r[k] for r in rows]) for k in labels}
    summary = {"gate": args.gate, "ifo": args.ifo, "n": len(rows),
               **{k: _summarise(v) for k, v in arrs.items()}}

    if args.gate in ("real", "blipclean"):
        print(f"\n{'peak_f bin [Hz]':>18} {'n':>4} " +
              " ".join(f"{k:>10}" for k in labels) + f"{'v2>ccsne':>10}")
        by_bin = {}
        for lo, hi in FREQ_BINS:
            m = [r for r in rows if lo <= r["peak_frequency"] < hi]
            if not m:
                continue
            meds = {k: float(np.median([r[k] for r in m])) for k in labels}
            wins = int(sum(r["ff_blip_v2"] > r["ff_ccsne"] for r in m))
            by_bin[f"[{lo},{hi})"] = {"n": len(m), **meds,
                                      "v2_beats_ccsne": wins}
            print(f"      [{lo:4d},{hi:4d})  {len(m):4d} " +
                  " ".join(f"{meds[k]:10.3f}" for k in labels) +
                  f"{wins:7d}/{len(m):<3d}")
        summary["by_peak_frequency_bin"] = by_bin
        summary["v2_beats_ccsne_overall"] = int(
            (arrs["ff_blip_v2"] > arrs["ff_ccsne"]).sum())
        summary["v2_beats_prod_overall"] = int(
            (arrs["ff_blip_v2"] > arrs["ff_blip_prod"]).sum())
    if args.gate != "real":
        summary["v2_over_ccsne_ratio_median"] = float(
            np.median(arrs["ff_blip_v2"]) / np.median(arrs["ff_ccsne"]))

    (args.outdir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps({k: v for k, v in summary.items()
                             if k != "by_peak_frequency_bin"}, indent=2))


if __name__ == "__main__":
    main()
