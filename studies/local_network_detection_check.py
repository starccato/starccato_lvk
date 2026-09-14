"""Run a small, convergence-gated H1-L1 detection sanity check.

The fixed local cohort contains three coherent held-out CCSN injections, three
real detector-local blips with coincident strain in the other detector, and
three distinct noise-only segments. Results are checkpointed after every case.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from starccato_lvk.analysis import run_bcr_posteriors

WORKSPACE = Path(__file__).resolve().parents[2]
CASES = (
    ("ccsne", "local_ppc_v044_mismatch/rn_H1_L1/e1076", "inj_ccsn"),
    ("ccsne", "local_ppc_v044_mismatch/rn_H1_L1/e1106", "inj_ccsn"),
    ("ccsne", "local_ppc_v044/rn_H1_L1/e618", "inj_ccsn"),
    ("real_blip", "local_ppc_tmarg_h1l1/rn_H1_L1/e0", "real_glitch"),
    ("real_blip", "local_ppc_v044_glitch/rn_H1_L1/e764", "real_glitch"),
    ("real_blip", "local_ppc_v044/rn_H1_L1/e968", "real_glitch"),
    ("noise", "local_ppc_v044_mismatch/rn_H1_L1/e1076", "noise"),
    ("noise", "local_ppc_v044_mismatch/rn_H1_L1/e1106", "noise"),
    ("noise", "local_ppc_v044/rn_H1_L1/e618", "noise"),
)


def _local_bundles(event_dir: Path, bundle_class: str) -> dict[str, str]:
    subdir = {
        "inj_ccsn": "ccsn",
        "real_glitch": "realg",
        "noise": "noise",
    }[bundle_class]
    bundles = {}
    for detector in ("H1", "L1"):
        candidates = sorted((event_dir / subdir / detector).glob("*.hdf5"))
        if not candidates:
            candidates = sorted((event_dir / subdir).glob(f"{detector}.hdf5"))
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one {detector} bundle for {event_dir}/{subdir}; "
                f"found {candidates}"
            )
        bundles[detector] = str(candidates[0])
    return bundles


def _case_key(category: str, event_dir: Path) -> str:
    return f"{category}_{event_dir.name}"


def _write_checkpoint(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("out_local_network_detection_check"),
    )
    parser.add_argument("--num-warmup", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=1000)
    # match the production default in run_bcr_posteriors
    parser.add_argument("--nested-live-points", type=int, default=250)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.outdir / "results.json"
    rows = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
    completed = {row["case"] for row in rows}

    for case_index, (category, relative_dir, bundle_class) in enumerate(CASES):
        event_dir = WORKSPACE / relative_dir
        key = _case_key(category, event_dir)
        if key in completed:
            print(f"[{key}] already complete", flush=True)
            continue

        manifest = json.loads((event_dir / "manifest.json").read_text())
        expected_detection = category == "ccsne"
        print(
            f"[{key}] starting; expected_detection={expected_detection} "
            f"snr={manifest.get('snr', {}).get(bundle_class)}",
            flush=True,
        )
        started = time.perf_counter()
        result = run_bcr_posteriors(
            detectors=["H1", "L1"],
            outdir=str(args.outdir / key),
            bundle_paths=_local_bundles(event_dir, bundle_class),
            extrinsic_params=manifest["sky"],
            signal_model="ccsne",
            glitch_model="blip",
            flow=300.0,
            fmax=800.0,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=2,
            target_accept_prob=0.8,
            max_tree_depth=10,
            # 32 reproduces the 128-start result exactly on this cohort
            # (same optima selected, same lnZ) for a third of the cost, and
            # the MAP search is now the largest fixed cost per term.
            map_num_starts=32,
            map_maxiter=400,
            rng_seed=200_000 + case_index,
            save_artifacts=False,
            save_diagnostics=True,
            nested_num_live_points=args.nested_live_points,
            allow_nested_fallback=False,
            verify_logz_threshold=None,
            noise_scale_marginal=True,
            amplitude_marginal=True,
            # Without this the signal hypothesis is pinned at t_c + dt_i while
            # the detector-local glitch sits at the trigger, so a glitch can be
            # rejected for being unreachable rather than for being the wrong
            # shape. Centred on the detector the trigger was measured at, the
            # known delay is applied rather than searched.
            time_marginal=True,
            tc_centre_detector=manifest["glitch_det"],
        )
        lno = float(result["bcr_log"])
        evidence_valid = result["evidence_failures"] == 0 and math.isfinite(
            lno
        )
        data_quality_failed = list(result.get("data_quality_failed", []))
        detected = lno > 0.0 if evidence_valid else None
        row = {
            "case": key,
            "category": category,
            "event_index": int(event_dir.name.removeprefix("e")),
            "bundle_class": bundle_class,
            "snr": manifest.get("snr", {}).get(bundle_class),
            "expected_detection": expected_detection,
            # Keep numerical evidence validity separate from the whitening
            # gate. A completed NUTS+LnZ calculation can still be unsuitable
            # for a detection claim when the supplied PSD does not describe
            # the cropped data.
            "analysis_valid": evidence_valid,
            "data_quality_valid": not data_quality_failed,
            "data_quality_failed": data_quality_failed,
            "data_quality": result.get("data_quality", {}),
            "detected": detected,
            "classification_correct": (
                detected == expected_detection if evidence_valid else None
            ),
            "lnO": lno,
            "logZ_signal": float(result["signal"]["logZ"]),
            "logZ_glitch": {
                name: float(value) for name, value in result["glitch"].items()
            },
            "evidence_status": result["evidence_status"],
            "nuts_diagnostics": result["nuts_diagnostics"],
            "component_runtime_seconds": result["component_runtime_seconds"],
            "wall_runtime_seconds": time.perf_counter() - started,
        }
        rows.append(row)
        completed.add(key)
        _write_checkpoint(checkpoint, rows)
        print(
            f"[{key}] evidence_valid={evidence_valid} "
            f"data_quality_valid={not data_quality_failed} "
            f"lnO={lno:.3f} detected={detected} "
            f"correct={row['classification_correct']} runtime="
            f"{row['wall_runtime_seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
