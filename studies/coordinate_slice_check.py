"""Experimental direction mixture; isolated process, unchanged prior/likelihood.

Patches a private JAXNS proposal helper in this process only. No site-package
files or production defaults are modified. Not a production sampler adapter.
"""

import argparse
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.contrib.nested_sampling import NestedSampler
from scipy.special import erf
from jaxns.samplers import uni_slice_sampler as us
from starccato_lvk.analysis.jim_likelihood import _nested_diagnostics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--outdir", type=Path, required=True)
p.add_argument("--coordinate-probability", type=float, default=0.8)
p.add_argument(
    "--strategy", choices=["coordinate", "covariance"], default="coordinate"
)
p.add_argument("--real-trigger", action="store_true")
p.add_argument("--nlive", type=int, default=500)
p.add_argument("--seeds", nargs="+", type=int, default=[540000, 540001])
args = p.parse_args()
if not 0 <= args.coordinate_probability <= 1:
    p.error("probability outside [0,1]")
args.outdir.mkdir(exist_ok=False)
original = us._sample_direction


def direction(key, ndim):
    if ndim == 1:
        return original(key, ndim)
    pick, coord, sign, sphere = jax.random.split(key, 4)
    axis = jax.nn.one_hot(
        jax.random.randint(coord, (), 0, ndim),
        ndim,
        dtype=us.mp_policy.measure_dtype,
    )
    axis = axis * jnp.where(jax.random.bernoulli(sign), 1.0, -1.0)
    return jnp.where(
        jax.random.uniform(pick) < args.coordinate_probability,
        axis,
        original(sphere, ndim),
    )


import numpyro.contrib.nested_sampling as ns_module

original_factory = ns_module.DefaultNestedSampler
if args.strategy == "covariance":
    from covariance_slice_sampler import factory

    ns_module.DefaultNestedSampler = factory(original_factory)
else:
    us._sample_direction = direction
try:
    if args.real_trigger:
        from integration_diagnosis import setup, model_fn
        from starccato_lvk.analysis import jim_likelihood as jl
        from starccato_lvk.analysis.main import _compute_log_bcr

        rows = []
        for seed in args.seeds:
            row = {
                "seed": seed,
                "strategy": args.strategy,
                "coordinate_probability": (
                    args.coordinate_probability
                    if args.strategy == "coordinate"
                    else 0.1
                ),
                "nlive": args.nlive,
                "terms": {},
            }
            for component in ["signal", "glitch_h1", "glitch_l1"]:
                like, wf, fixed, z, centre, kwargs, archive = setup(component)
                started = time.perf_counter()
                try:
                    r = jl.run_nested_sampling(
                        like,
                        latent_names=wf.latent_names,
                        fixed_params=fixed,
                        rng_key=jax.random.PRNGKey(
                            seed
                            + (
                                0
                                if component == "signal"
                                else 1 if component == "glitch_h1" else 2
                            )
                        ),
                        log_amp_sigma=5.0,
                        num_live_points=args.nlive,
                        max_samples=50000,
                        num_posterior_samples=1000,
                        gradient_guided=False,
                        difficult_model=True,
                        continuous_oversample=32,
                        verbose=False,
                        **kwargs,
                    )
                    row["terms"][component] = {
                        "logZ": r.logZ,
                        "error": r.logZ_err,
                        "seconds": time.perf_counter() - started,
                        "diagnostics": r.extra["nested_diagnostics"],
                    }
                    np.savez(
                        args.outdir / f"{component}_{seed}.npz", **r.samples
                    )
                except jl.NestedConvergenceError as e:
                    row["terms"][component] = {
                        "failed": True,
                        "diagnostics": e.diagnostics,
                    }
                (args.outdir / f"checkpoint_{seed}.json").write_text(
                    json.dumps(row, indent=2)
                )
                print(
                    "TERM",
                    seed,
                    component,
                    row["terms"][component],
                    flush=True,
                )
            if all("logZ" in t for t in row["terms"].values()):
                s = row["terms"]["signal"]["logZ"]
                g = {
                    d: row["terms"]["glitch_" + d.lower()]["logZ"]
                    for d in ["H1", "L1"]
                }
                row["lnBCR"] = float(
                    _compute_log_bcr(s, g, {"H1": 0.0, "L1": 0.0}, 1.0, 0.5)
                )
            rows.append(row)
            (args.outdir / "results.json").write_text(
                json.dumps(rows, indent=2)
            )
    else:
        rows = []
        for kind, scales in [
            ("isotropic", [0.08] * 7),
            ("anisotropic", [0.08] * 5 + [0.001, 0.0001]),
        ]:
            scales = np.asarray(scales)
            truth = float(
                np.sum(
                    np.log(
                        np.sqrt(2 * np.pi)
                        * scales
                        * erf(0.5 / (np.sqrt(2) * scales))
                    )
                )
            )

            def model():
                u = numpyro.sample(
                    "u", dist.Uniform(jnp.zeros(7), jnp.ones(7)).to_event(1)
                )
                numpyro.factor(
                    "likelihood",
                    -0.5 * jnp.sum(((u - 0.5) / jnp.asarray(scales)) ** 2),
                )

            for seed in args.seeds:
                ns = NestedSampler(
                    model,
                    constructor_kwargs={
                        "num_live_points": 250,
                        "max_samples": 20000,
                        "gradient_guided": False,
                        "difficult_model": True,
                        "verbose": False,
                    },
                    termination_kwargs={"dlogZ": 0.1, "max_samples": 20000},
                )
                started = time.perf_counter()
                ns.run(jax.random.PRNGKey(seed))
                d = _nested_diagnostics(ns._results, dlogz=0.1)
                row = {
                    "kind": kind,
                    "seed": seed,
                    "strategy": args.strategy,
                    "coordinate_probability": (
                        args.coordinate_probability
                        if args.strategy == "coordinate"
                        else 0.1
                    ),
                    "analytic_logZ": truth,
                    **d,
                    "difference": d["logZ"] - truth,
                    "seconds": time.perf_counter() - started,
                }
                rows.append(row)
                (args.outdir / "results.json").write_text(
                    json.dumps(rows, indent=2)
                )
                print(row, flush=True)
finally:
    us._sample_direction = original
    ns_module.DefaultNestedSampler = original_factory
