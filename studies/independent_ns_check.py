"""Independent, covariance-scaled NS on the unchanged full signal likelihood."""

import json
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.special import ndtri
import jax
import jax.numpy as jnp
import dynesty
from integration_diagnosis import setup, model_fn

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--outdir", type=Path, default=Path("out_independent_ns"))
p.add_argument("--nlive", type=int, default=250)
p.add_argument("--slices", type=int, default=10)
p.add_argument("--fixed-shape", action="store_true")
p.add_argument("--seeds", nargs="+", type=int, default=[520000, 520001])
args = p.parse_args()
like, wf, fixed, z, centre, kwargs, archive = setup("signal")
names = [] if args.fixed_shape else wf.latent_names
_, fn = model_fn(
    like, names, {**fixed, **z} if args.fixed_shape else fixed, kwargs, 32
)
n = len(names)


def loglike(v):
    sites = {k: v[i] for i, k in enumerate(names)}
    sites.update(t_c=v[n], psi=v[n + 1])
    logprior = (
        -0.5 * jnp.sum(v[:n] ** 2)
        - n * 0.5 * jnp.log(2 * jnp.pi)
        - jnp.log(0.02 * np.pi)
    )
    return fn(sites) - logprior


f = jax.jit(loglike)
f(
    jnp.asarray([*[z[k] for k in names], centre, fixed["psi"]])
).block_until_ready()


def transform(u):
    return np.r_[ndtri(u[:n]), centre + 0.02 * (u[n] - 0.5), np.pi * u[n + 1]]


out = args.outdir
out.mkdir(exist_ok=False)
rows = []
for seed in args.seeds:
    started = time.perf_counter()
    sampler = dynesty.NestedSampler(
        lambda v: float(f(jnp.asarray(v))),
        transform,
        n + 2,
        nlive=args.nlive,
        bound="multi",
        sample="rslice",
        slices=args.slices,
        rstate=np.random.default_rng(seed),
    )
    for it, state in enumerate(
        sampler.sample(
            dlogz=0.1, maxcall=4000000, maxiter=80000, save_bounds=False
        )
    ):
        if it % 1000 == 0:
            print(
                "PROGRESS", seed, it, state.logz, state.delta_logz, flush=True
            )
    remaining = float(
        np.logaddexp(
            0,
            np.max(sampler.live_logl)
            + sampler.saved_run["logvol"][-1]
            - sampler.saved_run["logz"][-1],
        )
    )
    for _ in sampler.add_live_points():
        pass
    r = sampler.results
    row = {
        "seed": seed,
        "backend": "dynesty " + dynesty.__version__,
        "nlive": args.nlive,
        "sample": "rslice",
        "slices": args.slices,
        "fixed_shape": args.fixed_shape,
        "bound": "multi",
        "remaining_dlogz": remaining,
        "dlogz_reached": remaining < 0.1,
        "logZ": float(r.logz[-1]),
        "error": float(r.logzerr[-1]),
        "calls": int(np.sum(r.ncall)),
        "seconds": time.perf_counter() - started,
    }
    rows.append(row)
    np.savez(
        out / f"samples_{seed}.npz",
        samples=r.samples,
        logwt=r.logwt,
        logl=r.logl,
    )
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    print("DONE", row, flush=True)
