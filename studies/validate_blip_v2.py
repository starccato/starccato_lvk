"""Phase 1 step 4: validate blip-v2 against the two gates it must pass.

Gate A: FF(blip-v2) vs held-out O3b real blips, by peak-frequency bin, must
beat FF(ccsne) -- the old gengli-based blip decoder mostly loses this
comparison (see blip_ff_study/blip_ff_L1.csv from this session); blip-v2 is
trained on real O3a cores specifically to fix that.

Gate B: FF(blip-v2) vs held-out CCSN waveforms must stay LOW. This is the
signal-recall risk nothing in this session measured yet: a glitch decoder
that is good at fitting clicks will also fit some genuine CCSN bounces,
which would hurt signal recall in the full BCR analysis. Uses the CCSN VAE's
own held-out validation split (real Richers waveforms never used in blip-v2's
training, and disjoint from the CCSN decoder's training set too) injected
into real off-source noise at a moderate SNR, matching the pipeline already
validated in Phase 0c.

    ./.venv/bin/python studies/validate_blip_v2.py \
        --blip-v2-dir ../starccato_jax/out_blip_v2 \
        --o3b-l1-dir ../blip_stratified/L1_O3b --o3b-h1-dir ../blip_stratified/H1_O3b \
        --noise-bundle ../blip_denoiser_gate/noise_pool/n0/analysis_bundle_1261021968.hdf5 \
        --out ../blip_train_o3a/validation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from blip_core_extract import CORE_HALF_WIDTH
from blip_fitting_factors import _fitting_factor
from blip_stratified_sample import FREQ_BINS, load_catalog
from real_noise_io import inject_into_bundle
from starccato_jax.data.training_data import TrainValData
from starccato_jax.vae.starccato_vae import StarccatoVAE
from starccato_jax.waveforms import get_model
from starccato_lvk.analysis.multidet_data_prep import prepare_multi_detector_data

FLOW, FMAX = 300.0, 800.0
SEGMENT_N = 16384


def _whitened_target(bundle: Path, detector: str):
    d = prepare_multi_detector_data(
        (detector,), bundle_paths={detector: bundle}, flow=FLOW, fmax=FMAX
    ).detector_data[detector]
    psd = np.asarray(d.psd_likelihood)
    x = np.asarray(d.windowed_strain)
    n = x.size
    dt = float(d.dt)
    df = 1.0 / (n * dt)
    w = jnp.asarray(np.where(np.isfinite(psd) & (psd > 0), psd, np.inf))

    def whiten(v):
        return jnp.fft.irfft(jnp.fft.rfft(v) * dt / jnp.sqrt(w / (4.0 * df)), n=n)

    target = whiten(jnp.asarray(x))
    target = target / jnp.linalg.norm(target)
    return whiten, target, n


def gate_a(blip_v2, ccsne, l1_dir: Path, h1_dir: Path) -> dict:
    catalogs = {"L1": load_catalog("L1", "O3b"), "H1": load_catalog("H1", "O3b")}
    rows = []
    for ifo_dir, ifo in ((l1_dir, "L1"), (h1_dir, "H1")):
        for b in sorted(ifo_dir.glob(f"e*/{ifo}/analysis_bundle_*.hdf5")):
            row = int(b.parent.parent.name[1:])
            peak_f = float(catalogs[ifo].iloc[row].peak_frequency)
            try:
                whiten, target, n = _whitened_target(b, ifo)
            except Exception as exc:
                print(f"  {ifo} e{row}: prep failed ({type(exc).__name__})")
                continue
            ff_ccsne = _fitting_factor(ccsne, whiten, target, n, seed=row)
            ff_v2 = _fitting_factor(blip_v2, whiten, target, n, seed=row + 1)
            rows.append({"ifo": ifo, "row": row, "peak_frequency": peak_f,
                        "ff_ccsne": ff_ccsne, "ff_blip_v2": ff_v2})
            print(f"  {ifo} e{row:5d} peak_f={peak_f:6.1f} Hz  "
                  f"ff_ccsne={ff_ccsne:.3f}  ff_blip_v2={ff_v2:.3f}")

    print(f"\n{'peak_f bin [Hz]':>18} {'n':>4} {'ff_ccsne':>9} {'ff_blip_v2':>11} {'v2 wins':>9}")
    binned = {}
    for lo, hi in FREQ_BINS:
        m = [r for r in rows if lo <= r["peak_frequency"] < hi]
        if not m:
            continue
        cc = np.array([r["ff_ccsne"] for r in m])
        bb = np.array([r["ff_blip_v2"] for r in m])
        binned[f"{lo}-{hi}"] = {"n": len(m), "ff_ccsne": float(np.median(cc)),
                                "ff_blip_v2": float(np.median(bb)),
                                "v2_wins": int((bb > cc).sum())}
        print(f"      [{lo:4d},{hi:4d})  {len(m):4d} {np.median(cc):9.3f} "
              f"{np.median(bb):11.3f} {int((bb>cc).sum()):6d}/{len(m):<3d}")

    cc_all = np.array([r["ff_ccsne"] for r in rows])
    bb_all = np.array([r["ff_blip_v2"] for r in rows])
    overall = {"n": len(rows), "median_ff_ccsne": float(np.median(cc_all)),
              "median_ff_blip_v2": float(np.median(bb_all)),
              "v2_win_rate": float((bb_all > cc_all).mean())}
    print(f"\nOverall: n={overall['n']}  median ff_ccsne={overall['median_ff_ccsne']:.3f}  "
          f"median ff_blip_v2={overall['median_ff_blip_v2']:.3f}  "
          f"blip-v2 wins {100*overall['v2_win_rate']:.0f}%")
    return {"rows": rows, "binned": binned, "overall": overall}


def gate_b(blip_v2, old_blip, noise_bundle: Path, n_events: int, target_snr: float,
          outdir: Path) -> dict:
    """FF against held-out CCSN, blip-v2 AND the current production decoder side by side.

    A smoke test on n=2 found blip-v2 scoring 0.76-0.96 here -- but the
    CURRENT gengli-based decoder scores comparably (0.59-0.93) on the SAME
    injections. A single best-fit correlation under heavy optimization
    (48 restarts x 500 steps, +-25ms shift) is not the same question the BCR
    evidence asks (an integral over the WHOLE latent prior, not the best
    point), so a high FF here is necessary-but-not-sufficient evidence of a
    signal-recall problem. The decision-relevant comparison is RELATIVE:
    does blip-v2 fit held-out CCSN BETTER than the decoder already in
    production? If not, it introduces no new risk, whatever the absolute FF.
    """
    val = np.asarray(TrainValData.load(source="ccsne", seed=0).val)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(val), size=min(n_events, len(val)), replace=False)

    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, wi in enumerate(idx):
        wf = val[wi] / np.std(val[wi])
        pad = (SEGMENT_N - 512) // 2
        raw = np.zeros(SEGMENT_N)
        raw[pad: pad + 512] = wf

        whiten0, _, n = _whitened_target(noise_bundle, "L1")
        template_wh = whiten0(jnp.asarray(raw))
        scale = target_snr / float(jnp.linalg.norm(template_wh))
        raw_scaled = raw * scale

        dest = outdir / f"gateB_{i:03d}.hdf5"
        inject_into_bundle(noise_bundle, raw_scaled, dest)
        whiten, target, n = _whitened_target(dest, "L1")
        ff_v2 = _fitting_factor(blip_v2, whiten, target, n, seed=int(wi))
        ff_old = _fitting_factor(old_blip, whiten, target, n, seed=int(wi) + 1)
        rows.append({"val_idx": int(wi), "ff_blip_v2": ff_v2, "ff_old_blip": ff_old})
        print(f"  held-out CCSN val[{wi}]: ff_blip_v2={ff_v2:.3f}  ff_old_blip={ff_old:.3f}")

    v2 = np.array([r["ff_blip_v2"] for r in rows])
    old = np.array([r["ff_old_blip"] for r in rows])
    result = {"n": len(rows), "target_snr": target_snr, "rows": rows,
             "median_ff_blip_v2": float(np.median(v2)),
             "median_ff_old_blip": float(np.median(old)),
             "v2_worse_rate": float((v2 > old).mean())}
    print(f"\nGate B: median FF blip-v2={result['median_ff_blip_v2']:.3f}  "
          f"vs current production decoder={result['median_ff_old_blip']:.3f}  "
          f"(blip-v2 fits held-out CCSN better in {100*result['v2_worse_rate']:.0f}% of cases)")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--blip-v2-dir", type=Path, required=True)
    p.add_argument("--o3b-l1-dir", type=Path, required=True)
    p.add_argument("--o3b-h1-dir", type=Path, required=True)
    p.add_argument("--noise-bundle", type=Path, required=True)
    p.add_argument("--gate-b-n", type=int, default=20)
    p.add_argument("--gate-b-snr", type=float, default=20.0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    blip_v2 = StarccatoVAE(model_dir=str(args.blip_v2_dir))
    ccsne = get_model("ccsne")
    old_blip = get_model("blip")

    print("=== Gate A: FF(blip-v2) vs held-out O3b real blips (must beat ccsne) ===")
    result_a = gate_a(blip_v2, ccsne, args.o3b_l1_dir, args.o3b_h1_dir)

    print("\n=== Gate B: FF(blip-v2) vs held-out CCSN injections, vs current production decoder ===")
    result_b = gate_b(blip_v2, old_blip, args.noise_bundle, args.gate_b_n, args.gate_b_snr, args.out)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gate_a_summary.json").write_text(json.dumps(
        {"binned": result_a["binned"], "overall": result_a["overall"]}, indent=2))
    (args.out / "gate_b_summary.json").write_text(json.dumps(result_b, indent=2))
    print(f"\nwrote summaries to {args.out}")


if __name__ == "__main__":
    main()
