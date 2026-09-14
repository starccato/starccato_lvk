"""Reference-seeded IS diagnostic, with reference acquisition cost charged."""

import argparse, json, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import ndtr
from evidence_comparison_models import setup, vae_model, TERMS
from evidence_comparison import importance
from starccato_lvk.analysis import jim_likelihood as jl
from starccato_lvk.analysis.main import _compute_log_bcr

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--outdir", type=Path, required=True)
a = p.parse_args()
a.outdir.mkdir(exist_ok=False)
rows = []
for ci, ref in enumerate(
    json.loads((a.reference / "results.json").read_text())
):
    case = ref["case"]
    seed = 610000 + ci * 1000
    row = {
        "case": case,
        "model": "vae",
        "method": "importance_reference_pilot",
        "seed": seed,
        "terms": {},
        "production_validated": False,
    }
    for ti, term in enumerate(TERMS):
        print("START", case, term, flush=True)
        started = time.perf_counter()
        like, wf, fixed, kw, provenance = setup(case, term)
        model, names, loc, scale, uniform = vae_model(like, wf, fixed, kw)
        samples = dict(
            np.load(a.reference / f'{case}_{term}_{ref["seed"]}.npz')
        )
        setup_seconds = time.perf_counter() - started
        r, point = importance(
            model, names, loc, scale, uniform, samples, seed + ti * 100, 65536
        )
        r.update(
            pilot_seconds=ref["terms"][term]["seconds"],
            pilot_source=str(a.reference / f'{case}_{term}_{ref["seed"]}.npz'),
            seconds=ref["terms"][term]["seconds"]
            + r["fit_seconds"]
            + r["evaluation_seconds"],
            setup_seconds=setup_seconds,
            provenance=provenance,
            valid=False,
        )
        physical = loc + scale * np.where(uniform, ndtr(point), point)
        audit = {
            k: jnp.r_[samples[k][:16], physical[i]]
            for i, k in enumerate(names)
        }
        direct, _, _ = jl._build_numpyro_model(
            like,
            wf.latent_names,
            1.0,
            5.0,
            fixed,
            continuous_oversample=0,
            **kw,
        )
        delta = np.asarray(
            jax.jit(jax.vmap(jl.build_log_density_fn(model, {})))(audit)
            - jax.jit(jax.vmap(jl.build_log_density_fn(direct, {})))(audit)
        )
        r["projection_max_error"] = float(np.max(abs(delta)))
        r["wall_seconds_including_audit"] = (
            ref["terms"][term]["seconds"] + time.perf_counter() - started
        )
        row["terms"][term] = r
        print(
            "DONE",
            case,
            term,
            r["logZ"],
            r["error"],
            r["ess"],
            r["weight_screen_passed"],
            flush=True,
        )
        (a.outdir / f"{case}_{seed}.json").write_text(
            json.dumps(row, indent=2)
        )
    t = row["terms"]
    row["lnBCR"] = float(
        _compute_log_bcr(
            t["signal"]["logZ"],
            {d: t["glitch_" + d.lower()]["logZ"] for d in ["H1", "L1"]},
            {"H1": 0.0, "L1": 0.0},
            1.0,
            0.5,
        )
    )
    rows.append(row)
    (a.outdir / "results.json").write_text(json.dumps(rows, indent=2))
    jax.clear_caches()
