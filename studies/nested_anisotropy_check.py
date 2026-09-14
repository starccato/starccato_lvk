"""Analytic Gaussian control for constrained-prior slice exploration."""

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
from starccato_lvk.analysis.jim_likelihood import _nested_diagnostics

out = Path("out_nested_anisotropy")
out.mkdir(exist_ok=False)
rows = []
for kind, scales in [
    ("isotropic", [0.08] * 7),
    ("anisotropic", [0.08] * 5 + [0.001, 0.0001]),
]:
    scales = np.array(scales)
    truth = float(
        np.sum(
            np.log(
                np.sqrt(2 * np.pi) * scales * erf(0.5 / (np.sqrt(2) * scales))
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

    for seed in [530000, 530001]:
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
        diag = _nested_diagnostics(ns._results, dlogz=0.1)
        row = {
            "kind": kind,
            "seed": seed,
            "analytic_logZ": truth,
            **diag,
            "difference": diag["logZ"] - truth,
            "seconds": time.perf_counter() - started,
        }
        rows.append(row)
        (out / "results.json").write_text(json.dumps(rows, indent=2))
        print(row, flush=True)
