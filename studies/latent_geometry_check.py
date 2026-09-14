"""Multistart geometry, precision and amplitude-quadrature audit; not evidence."""

import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from integration_diagnosis import setup, model_fn
from starccato_lvk.analysis import jim_likelihood as jl

like, wf, fixed, z, centre, kwargs, archive = setup("signal")
names = wf.latent_names
samples = np.load("out_integration_signal/fixed_shape_samples_400000.npz")
_, fn = model_fn(like, names, fixed, kwargs, 32)


def unpack(v):
    return {
        **{k: v[i] for i, k in enumerate(names)},
        "t_c": centre + 0.01 * v[-2],
        "psi": np.pi * v[-1],
    }


def target(v):
    return -fn(unpack(v))


fun = jax.jit(jax.value_and_grad(target))
base = np.array([z[k] for k in names])
rng = np.random.default_rng(510000)
rows = []
for i in range(24):
    pick = rng.integers(len(samples["t_c"]))
    start = np.r_[
        base
        + (
            rng.normal(size=len(base))
            * (0 if i == 0 else 0.3 if i < 12 else 1.0)
        ),
        (samples["t_c"][pick] - centre) / 0.01,
        samples["psi"][pick] / np.pi,
    ]
    fit = minimize(
        lambda v: tuple(
            np.asarray(a, dtype=float) for a in fun(jnp.asarray(v))
        ),
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-8, 8)] * len(base)
        + [(-0.999999, 0.999999), (1e-7, 1 - 1e-7)],
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-5, "maxls": 40},
    )
    rows.append(
        {
            "start": i,
            "success": bool(fit.success),
            "message": str(fit.message),
            "log_density": float(-fit.fun),
            "point": fit.x.tolist(),
            "iterations": int(fit.nit),
        }
    )
    print("OPT", i, -fit.fun, fit.success, flush=True)
rows.sort(key=lambda r: -r["log_density"])
points = np.array([r["point"] for r in rows])
checks = []
for nodes in [128, 512]:
    jl._AMP_COARSE_NODES = jl._AMP_LOCAL_NODES = nodes
    _, f = model_fn(like, names, fixed, kwargs, 32)
    values = np.asarray(jax.jit(jax.vmap(lambda v: f(unpack(v))))(points))
    checks.append(
        {
            "dtype": "float32",
            "nodes": 2 * nodes,
            "log_densities": values.tolist(),
        }
    )
jl._AMP_COARSE_NODES = jl._AMP_LOCAL_NODES = 128
# Same weights and architecture, promote inference arithmetic only.
wf._latent_vector = lambda params: jnp.asarray(
    [params[k] for k in names], dtype=jnp.float64
)[None, :]
_, f64 = model_fn(like, names, fixed, kwargs, 32)
values = np.asarray(jax.jit(jax.vmap(lambda v: f64(unpack(v))))(points))
checks.append(
    {"dtype": "float64", "nodes": 256, "log_densities": values.tolist()}
)
v = points[0]
grad = np.asarray(jax.grad(lambda v: f64(unpack(v)))(v))
fd = []
for step in [1e-3, 1e-4, 1e-5, 1e-6]:
    est = np.array(
        [
            (
                float(f64(unpack(v + np.eye(len(v))[i] * step)))
                - float(f64(unpack(v - np.eye(len(v))[i] * step)))
            )
            / (2 * step)
            for i in range(len(v))
        ]
    )
    fd.append(
        {
            "step": step,
            "gradient": est.tolist(),
            "max_absolute_error": float(abs(est - grad).max()),
        }
    )
Path("out_integration_signal/latent_geometry.json").write_text(
    json.dumps(
        {
            "optimization": rows,
            "numerics": checks,
            "autodiff_gradient": grad.tolist(),
            "finite_difference": fd,
        },
        indent=2,
    )
)
print("DONE", flush=True)
