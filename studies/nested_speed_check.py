"""Matched local NS benchmark. Same bundles, priors and seed in each arm."""

from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
from local_network_detection_check import (
    CASES,
    WORKSPACE,
    _local_bundles,
    _case_key,
)
from starccato_lvk.analysis import run_bcr_posteriors
from starccato_lvk.analysis.jim_likelihood import NestedConvergenceError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument(
        "--cases",
        nargs="+",
        default=["noise_e1076", "ccsne_e618", "real_blip_e0"],
    )
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["gradient", "slice"],
        default=["gradient", "slice"],
    )
    p.add_argument("--difficult-model", action="store_true")
    p.add_argument("--continuous-oversample", type=int, default=0)
    p.add_argument("--time-method", choices=["grid", "sample"], default="grid")
    p.add_argument("--polarization-marginal", action="store_true")
    p.add_argument("--live-points", type=int, default=250)
    p.add_argument("--seed", type=int, default=200000)
    p.add_argument("--dlogz", type=float, default=0.1)
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "outdir": str(args.outdir)}
    config["sources"] = {
        str(f): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in Path("src/starccato_lvk/analysis").glob("*.py")
    }
    config_path = args.outdir / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError(
            "Use a new output directory after changing benchmark configuration or code"
        )
    config_path.write_text(json.dumps(config, indent=2))
    snapshot = args.outdir / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    for source in config["sources"]:
        (snapshot / Path(source).name).write_bytes(Path(source).read_bytes())
    output = args.outdir / "results.json"
    rows = json.loads(output.read_text()) if output.exists() else []
    for category, relative, cls in CASES:
        event = WORKSPACE / relative
        case = _case_key(category, event)
        if case not in args.cases:
            continue
        manifest = json.loads((event / "manifest.json").read_text())
        for arm in args.arms:
            if any(r["case"] == case and r["arm"] == arm for r in rows):
                continue
            print(f"START {case} {arm}", flush=True)
            started = time.perf_counter()
            row = {"case": case, "arm": arm}
            try:
                result = run_bcr_posteriors(
                    detectors=["H1", "L1"],
                    outdir=str(args.outdir / case / arm),
                    bundle_paths=_local_bundles(event, cls),
                    extrinsic_params=manifest["sky"],
                    flow=300.0,
                    fmax=800.0,
                    rng_seed=args.seed,
                    save_artifacts=False,
                    save_diagnostics=True,
                    nested_num_live_points=args.live_points,
                    nested_max_samples=50000,
                    polarization_marginal=args.polarization_marginal,
                    time_method=args.time_method,
                    continuous_oversample=args.continuous_oversample,
                    nested_difficult_model=args.difficult_model,
                    nested_dlogz=args.dlogz,
                    nested_gradient_guided=arm == "gradient",
                    noise_scale_marginal=True,
                    amplitude_marginal=True,
                    time_marginal=True,
                    tc_centre_detector=manifest["glitch_det"],
                )
                row.update(
                    status="ok",
                    logZ_signal=result["signal"]["logZ"],
                    logZ_glitch=result["glitch"],
                    logZ_signal_err=result["signal"]["logZ_err"],
                    logZ_glitch_err=result["glitch_err"],
                    logBCR=result["bcr_log"],
                    diagnostics=result["evidence_status"],
                    runtime_components=result["component_runtime_seconds"],
                )
            except NestedConvergenceError as exc:
                row.update(status="incomplete", diagnostics=exc.diagnostics)
            row["wall_seconds"] = time.perf_counter() - started
            rows.append(row)
            output.write_text(json.dumps(rows, indent=2))
            print(f"DONE {case} {arm}: {row}", flush=True)


if __name__ == "__main__":
    main()
