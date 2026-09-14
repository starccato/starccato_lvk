"""Analytic test of proposal density, coordinate Jacobians and IS normalization."""

import json
import numpy as np
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from scipy.special import erf
from evidence_comparison import importance

names = ["x", "y", "t", "p"]
loc = np.array([0.0, 0.0, -0.01, 0.0])
scale = np.array([1.0, 1.0, 0.02, np.pi])
uniform = np.array([False, False, True, True])
sigmas = np.array([0.08, 0.2, 0.0001, 0.00003])
mean = np.array([0.6, -0.4, 0.4, 0.8])


def model():
    values = []
    for k, l, s, u in zip(names, loc, scale, uniform):
        v = numpyro.sample(
            k, dist.Uniform(l, l + s) if u else dist.Normal(l, s)
        )
        values.append((v - l) / s)
    numpyro.factor(
        "likelihood",
        -0.5 * jnp.sum(((jnp.array(values) - mean) / sigmas) ** 2),
    )


truth = float(
    np.sum(
        np.log(sigmas[:2] / np.sqrt(1 + sigmas[:2] ** 2))
        - 0.5 * mean[:2] ** 2 / (1 + sigmas[:2] ** 2)
    )
    + np.sum(
        np.log(
            np.sqrt(2 * np.pi)
            * sigmas[2:]
            / 2
            * (
                erf((1 - mean[2:]) / (np.sqrt(2) * sigmas[2:]))
                + erf(mean[2:] / (np.sqrt(2) * sigmas[2:]))
            )
        )
    )
)
rng = np.random.default_rng(5406)
x = rng.normal(size=(3000, 4)) * sigmas + mean
x[:, :2] = rng.normal(size=(3000, 2)) * sigmas[:2] / np.sqrt(
    1 + sigmas[:2] ** 2
) + mean[:2] / (1 + sigmas[:2] ** 2)
pilot = {k: loc[i] + scale[i] * x[:, i] for i, k in enumerate(names)}
result, _ = importance(model, names, loc, scale, uniform, pilot, 67891, 8192)
result["analytic_logZ"] = truth
result["difference"] = result["logZ"] - truth
assert abs(result["difference"]) < max(0.03, 4 * result["error"]), result
print(json.dumps(result, indent=2))
