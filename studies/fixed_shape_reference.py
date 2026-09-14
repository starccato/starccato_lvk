"""Adaptive polarization / refined continuous-time reference, fixed decoder shape."""

import json
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from integration_diagnosis import setup, model_fn

like, wf, fixed, z, centre, kwargs, archive = setup("signal")
_, fn = model_fn(like, [], {**fixed, **z}, kwargs, 32)
prior_log = -np.log(0.02 * np.pi)
roots = []
for det in like.detectors:
    a, b = [
        float(
            det.antenna_pattern(fixed["ra"], fixed["dec"], p, like.gmst)["p"]
        )
        for p in (0.0, np.pi / 4)
    ]
    r = (0.5 * np.arctan2(-a, b)) % np.pi
    roots.extend([r, (r + np.pi / 2) % np.pi])
points = np.unique(
    np.clip(
        np.r_[
            np.linspace(0, np.pi, 17),
            *[
                r + np.array([-0.02, -0.005, -0.001, 0, 0.001, 0.005, 0.02])
                for r in roots
            ],
        ],
        0,
        np.pi,
    )
)
result = {"roots": roots, "shape": z, "references": []}
out = Path("out_integration_signal/adaptive_reference.json")
for nt in [4096, 8192, 16384]:
    start = time.perf_counter()
    ts = jnp.asarray(centre - 0.01 + (np.arange(nt) + 0.5) * 0.02 / nt)

    def log_time_integral(psi):
        values = jax.vmap(lambda t: fn({"t_c": t, "psi": psi}))(ts) - prior_log
        return jax.scipy.special.logsumexp(values) - jnp.log(nt)

    f = jax.jit(log_time_integral)
    cache = {}

    def val(p):
        if float(p) not in cache:
            cache[float(p)] = float(f(float(p)))
        return cache[float(p)]

    peaks = []
    for r in roots:
        fit = minimize_scalar(
            lambda p: -val(p),
            bounds=(max(0, r - 0.02), min(np.pi, r + 0.02)),
            method="bounded",
            options={"xatol": 1e-10},
        )
        peaks.append(
            {"psi": float(fit.x), "log_time_integral": float(-fit.fun)}
        )
    shift = max(p["log_time_integral"] for p in peaks)
    parts = []
    for lo, hi in zip(points[:-1], points[1:]):
        area, error = quad(
            lambda p: np.exp(val(p) - shift),
            lo,
            hi,
            epsabs=1e-10,
            epsrel=1e-6,
            limit=100,
        )
        parts.append((area, error))
    area, error = np.sum(parts, axis=0)
    row = {
        "nt": nt,
        "logZ": float(shift + np.log(area / np.pi)),
        "relative_angular_quad_error": float(error / area),
        "psi_evaluations": len(cache),
        "peaks": peaks,
        "seconds": time.perf_counter() - start,
    }
    result["references"].append(row)
    out.write_text(json.dumps(result, indent=2))
    print(row, flush=True)
