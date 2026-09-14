"""Independent algebra and projection checks for the comparison baseline."""

import json
import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import cho_factor, cho_solve
from scipy.integrate import quad
from scipy.special import gammaln
from evidence_comparison_models import (
    LinearSurrogate,
    setup,
    linear_model,
    gaussian_coefficient_integral,
)
from starccato_lvk.analysis import jim_likelihood as jl

rng = np.random.default_rng(6741)
errors = []
for _ in range(20):
    h = rng.normal(size=(24, 5))
    d = rng.normal(size=24)
    h *= 10 ** rng.uniform(-2, 1)
    b = h.T @ d
    c = h.T @ h
    got = float(gaussian_coefficient_integral(jnp.asarray(b), jnp.asarray(c)))
    cov = np.eye(24) + h[:, 1:] @ h[:, 1:].T
    cf = cho_factor(cov)
    res = d - h[:, 0]
    expected = (
        -0.5 * res @ cho_solve(cf, res)
        - np.log(np.diag(cf[0])).sum()
        + 0.5 * d @ d
    )
    errors.append(abs(got - expected))
assert max(errors) < 1e-8
# The log-scale Jacobian is necessary for a normalized inverse-gamma measure.
a = 104.0
rate = 207.0
integral = quad(
    lambda x: np.exp(
        a * np.log(rate) - gammaln(a) - a * x - rate * np.exp(-x)
    ),
    -5,
    5,
    epsabs=1e-11,
)[0]
assert abs(integral - 1) < 1e-9
rows = []
for term, family in [("signal", "ccsne"), ("glitch_l1", "blip")]:
    linear = LinearSurrogate(family)
    like, wf, fixed, kwargs, prov = setup("blip_0", term, linear)
    *_, coeff = linear_model(like, wf, fixed, kwargs)
    max_b = 0.0
    max_c = 0.0
    for i in range(8):
        z = rng.normal(size=linear.latent_dim).astype(np.float32).astype(float)
        t = kwargs["tc_centre"] + rng.uniform(-0.01, 0.01)
        psi = rng.uniform(0, np.pi)
        params = {
            **fixed,
            **dict(zip(wf.latent_names, z)),
            "t_c": t,
            "psi": psi,
        }
        direct = np.asarray(jl._direct_amplitude_coefficients(like, params))
        b, c = coeff(t, psi)
        v = np.r_[1.0, z]
        b = np.asarray(b) @ v
        c = np.einsum("i,dij,j->d", v, np.asarray(c), v)
        max_b = max(max_b, float(np.max(abs(b - direct[:, 0]))))
        max_c = max(max_c, float(np.max(abs(c - direct[:, 1]))))
    rows.append(
        {
            "term": term,
            "max_b_error": max_b,
            "max_c_error": max_c,
            "linear_metadata": linear.metadata,
        }
    )
    assert max_b < 0.01 and max_c < 0.01, (max_b, max_c)
print(
    json.dumps(
        {
            "gaussian_integral_max_error": max(errors),
            "noise_scale_normalization": integral,
            "projection_checks": rows,
        },
        indent=2,
    )
)
