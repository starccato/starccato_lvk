"""Check actual independent-NS posterior points against direct evaluation."""

import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import logsumexp
from integration_diagnosis import setup, model_fn
from starccato_lvk.analysis import jim_likelihood as jl

like, wf, fixed, z, centre, kwargs, archive = setup("signal")
rows = []
for directory in ["out_independent_ns", "out_independent_ns_1000"]:
    for path in sorted(Path(directory).glob("samples_*.npz")):
        r = np.load(path)
        weights = np.exp(r["logwt"] - logsumexp(r["logwt"]))
        ix = np.searchsorted(np.cumsum(weights), (np.arange(16) + 0.5) / 16)
        x = r["samples"][ix]
        sites = {
            **{k: jnp.asarray(x[:, i]) for i, k in enumerate(wf.latent_names)},
            "t_c": jnp.asarray(x[:, -2]),
            "psi": jnp.asarray(x[:, -1]),
        }
        values = {}
        for factor, nodes in [(32, 128), (0, 128), (0, 512)]:
            jl._AMP_COARSE_NODES = jl._AMP_LOCAL_NODES = nodes
            _, f = model_fn(like, wf.latent_names, fixed, kwargs, factor)
            values[f"{factor}_{nodes}"] = np.asarray(
                jax.jit(jax.vmap(f))(sites)
            )
        rows.append(
            {
                "source": str(path),
                "draws": 16,
                "max_projection_error": float(
                    max(abs(values["32_128"] - values["0_128"]))
                ),
                "max_amplitude_refinement_error": float(
                    max(abs(values["0_512"] - values["0_128"]))
                ),
            }
        )
        print(rows[-1], flush=True)
Path("out_independent_ns/posterior_numerics.json").write_text(
    json.dumps(rows, indent=2)
)
