"""Rescale one held-out injection, preserving its actual noise and PSD."""

from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import time
import h5py
import numpy as np
from local_network_detection_check import WORKSPACE, _local_bundles
from starccato_lvk.analysis import run_bcr_posteriors
from starccato_lvk.analysis.jim_likelihood import NestedConvergenceError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument(
        "--scales", nargs="+", type=float, default=[0.0, 0.1, 0.25, 0.5, 1.0]
    )
    parser.add_argument("--time-offset", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=200000)
    parser.add_argument("--live-points", type=int, default=250)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    event = WORKSPACE / "local_ppc_v044/rn_H1_L1/e618"
    manifest = json.loads((event / "manifest.json").read_text())
    noise = _local_bundles(event, "noise")
    injected = _local_bundles(event, "inj_ccsn")
    sources = {
        str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for p in [*noise.values(), *injected.values()]
    }
    config = {
        **vars(args),
        "outdir": str(args.outdir),
        "source_hashes": sources,
        "reference_reported_network_snr": manifest["snr"]["inj_ccsn"],
        "sources": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("src/starccato_lvk/analysis").glob("*.py")
        },
    }
    config_path = args.outdir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError(
            "Use a new output directory after configuration/source changes"
        )
    config_path.write_text(json.dumps(config, indent=2))
    output = args.outdir / "results.json"
    rows = json.loads(output.read_text()) if output.exists() else []
    for scale in args.scales:
        if any(row["scale"] == scale for row in rows):
            continue
        bundles = {}
        for det in ("H1", "L1"):
            path = args.outdir / f"scale_{scale}_{det}.hdf5"
            shutil.copy2(noise[det], path)
            with (
                h5py.File(injected[det]) as inj,
                h5py.File(path, "r+") as base,
            ):
                assert inj.attrs["trigger_time"] == base.attrs["trigger_time"]
                for key in ("t0", "dt"):
                    assert (
                        inj["strain"].attrs[key] == base["strain"].attrs[key]
                    )
                for key in ("psd/values", "psd/frequencies"):
                    np.testing.assert_array_equal(inj[key][:], base[key][:])
                n = base["strain/values"][:]
                h = inj["strain/values"][:] - n
                if args.time_offset:
                    frequency = np.fft.rfftfreq(
                        len(h), float(base["strain"].attrs["dt"])
                    )
                    h = np.fft.irfft(
                        np.fft.rfft(h)
                        * np.exp(-2j * np.pi * frequency * args.time_offset),
                        n=len(h),
                    )
                base["strain/values"][:] = n + scale * h
                base.attrs["injection_scale"] = scale
            bundles[det] = str(path)
        started = time.perf_counter()
        row = {
            "scale": scale,
            "nominal_network_snr": scale * manifest["snr"]["inj_ccsn"],
        }
        print("START", row, flush=True)
        try:
            result = run_bcr_posteriors(
                ["H1", "L1"],
                str(args.outdir / f"analysis_{scale}"),
                bundle_paths=bundles,
                extrinsic_params=manifest["sky"],
                flow=300.0,
                fmax=800.0,
                rng_seed=args.seed,
                save_artifacts=False,
                nested_num_live_points=args.live_points,
                nested_max_samples=50000,
                nested_gradient_guided=False,
                noise_scale_marginal=True,
                amplitude_marginal=True,
                polarization_marginal=True,
                time_marginal=True,
                time_method="sample",
                tc_centre_detector=manifest["glitch_det"],
            )
            row.update(
                status="ok",
                logZ_signal=result["signal"],
                logZ_glitch=result["glitch"],
                logBCR=result["bcr_log"],
                diagnostics=result["evidence_status"],
            )
        except NestedConvergenceError as exc:
            row.update(status="incomplete", diagnostics=exc.diagnostics)
        row["wall_seconds"] = time.perf_counter() - started
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2))
        print("DONE", row, flush=True)


if __name__ == "__main__":
    main()
