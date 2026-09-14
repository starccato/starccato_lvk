"""Validate the nested-sampling log-evidence against an analytic ground truth.

Nested sampling is the production evidence estimator for the BCR ranking
statistic, so it has to be shown *unbiased* -- not merely consistent with some
other sampler, which can be biased too. We do that on a linear-Gaussian model
whose log-evidence is known in closed form: a faithful stand-in for the real
problem, where (near ``z = 0``) the VAE decoder is approximately linear, the
latent prior is Gaussian, and the frequency-domain GW likelihood is Gaussian in
the noise-weighted inner product.

The tolerance is quoted in NATS, never as a percentage. ``ln O`` is a
*difference* of log-evidences and the noise class sits at |ln O| < 1, so "agrees
to 1%" is meaningless -- 1% of a log-evidence of 130 is 1.3 nats, easily enough
to move an event across the decision boundary. This is not hypothetical: the
estimator this harness previously validated was later measured 1.5 nats off on a
real glitch term that had passed every convergence check.

Model
-----
Latent ``theta`` in R^d with prior ``theta ~ N(0, sigma_p^2 I)``. Data ``d`` in
R^n generated as ``d = M theta_true + noise`` with ``noise ~ N(0, sigma_n^2 I)``
and a fixed design matrix ``M``. The Gaussian marginal likelihood gives

    log Z = log N(d; 0, C),   C = sigma_p^2 M M^T + sigma_n^2 I,

including all normalisation constants. The NumPyro model below uses the *same*
fully-normalised Gaussian log-likelihood, so the sampled estimate is directly
comparable to this analytic value.

Run
---
    uv run python studies/nested_validation.py --trials 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from numpyro.contrib.nested_sampling import NestedSampler

jax.config.update("jax_enable_x64", True)
numpyro.enable_x64()

# What run_bcr_posteriors actually uses, so the harness validates the shipped
# configuration rather than a more generous one.
PRODUCTION_LIVE_POINTS = 250


def analytic_log_evidence(
    data: np.ndarray, M: np.ndarray, sigma_p: float, sigma_n: float
) -> float:
    """Closed-form ``log Z`` for the linear-Gaussian model (all constants kept)."""
    n = data.shape[0]
    C = (sigma_p**2) * (M @ M.T) + (sigma_n**2) * np.eye(n)
    _, logdet = np.linalg.slogdet(C)
    quad = float(data @ np.linalg.solve(C, data))
    return float(-0.5 * (n * np.log(2.0 * np.pi) + logdet + quad))


def _build_model(data, M, sigma_p: float, sigma_n: float, dim: int):
    n = data.shape[0]
    const = -0.5 * (n * np.log(2.0 * np.pi) + n * np.log(sigma_n**2))
    inv_var = 1.0 / (sigma_n**2)

    def model():
        theta = jnp.stack(
            [
                numpyro.sample(f"theta_{i}", dist.Normal(0.0, sigma_p))
                for i in range(dim)
            ]
        )
        resid = data - M @ theta
        numpyro.factor(
            "log_likelihood", const - 0.5 * inv_var * jnp.sum(resid**2)
        )

    return model


def run_trial(
    seed: int,
    *,
    dim: int,
    n_data: int,
    sigma_p: float,
    sigma_n: float,
    live_points: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n_data, dim)) / np.sqrt(dim)
    theta_true = rng.standard_normal(dim) * sigma_p
    data = M @ theta_true + rng.standard_normal(n_data) * sigma_n
    logZ_true = analytic_log_evidence(data, M, sigma_p, sigma_n)

    model = _build_model(jnp.asarray(data), jnp.asarray(M), sigma_p, sigma_n, dim)
    ns = NestedSampler(
        model,
        constructor_kwargs=dict(num_live_points=live_points, verbose=False),
        termination_kwargs=dict(dlogZ=0.1),
    )
    ns.run(jax.random.PRNGKey(seed + 7))
    try:
        logZ, logZ_err = float(ns.evidence), float(ns.evidence_error)
    except AttributeError:  # older numpyro exposes the jaxns results object
        res = getattr(ns, "_results", None)
        logZ = float(getattr(res, "log_Z_mean", np.nan))
        logZ_err = float(getattr(res, "log_Z_uncert", np.nan))

    bias = logZ - logZ_true
    return {
        "seed": seed,
        "logZ_true": logZ_true,
        "logZ_nested": logZ,
        "logZ_nested_err": logZ_err,
        "bias": bias,
        # Is the quoted uncertainty honest? A well-calibrated estimator puts
        # |bias| within ~1 sigma about 68% of the time.
        "pull": bias / logZ_err if logZ_err > 0 else float("nan"),
    }


def _plot(rows, outpath: Path, tolerance: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true = np.array([r["logZ_true"] for r in rows])
    est = np.array([r["logZ_nested"] for r in rows])
    err = np.array([r["logZ_nested_err"] for r in rows])
    bias = est - true

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    lo, hi = float(np.min(true)), float(np.max(true))
    ax[0].plot([lo, hi], [lo, hi], "k--", lw=1, label="truth")
    ax[0].errorbar(true, est, yerr=err, fmt="o", ms=4, capsize=2, color="#2b6cb0")
    ax[0].set_xlabel("analytic log Z [nats]")
    ax[0].set_ylabel("nested-sampling log Z [nats]")
    ax[0].legend()
    ax[0].set_title("Nested sampling vs analytic truth")

    ax[1].axvline(0.0, color="k", ls="--", lw=1)
    ax[1].axvspan(-tolerance, tolerance, color="#2b6cb0", alpha=0.12,
                  label=f"+/-{tolerance} nat tolerance")
    ax[1].hist(bias, bins=max(5, len(rows) // 2), alpha=0.8, color="#2b6cb0")
    ax[1].set_xlabel("log Z bias (estimate - truth) [nats]")
    ax[1].set_ylabel("count")
    ax[1].legend()
    ax[1].set_title(f"bias {np.mean(bias):+.3f} +/- {np.std(bias):.3f} nats")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", type=int, default=20)
    # 5 matches the production latent dimension; the amplitude and transient
    # time are marginalised analytically, so 5 is what nested sampling sees.
    p.add_argument("--dim", type=int, default=5)
    p.add_argument("--n-data", type=int, default=64)
    p.add_argument("--sigma-p", type=float, default=1.0)
    p.add_argument("--sigma-n", type=float, default=1.0)
    p.add_argument("--live-points", type=int, default=PRODUCTION_LIVE_POINTS)
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Maximum acceptable |mean bias| in NATS (not percent).",
    )
    p.add_argument("--outdir", type=Path, default=Path("out_nested_val"))
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(args.trials):
        row = run_trial(
            seed,
            dim=args.dim,
            n_data=args.n_data,
            sigma_p=args.sigma_p,
            sigma_n=args.sigma_n,
            live_points=args.live_points,
        )
        print(
            f"[trial {seed:2d}] true={row['logZ_true']:+9.3f} "
            f"nested={row['logZ_nested']:+9.3f}+/-{row['logZ_nested_err']:.3f} "
            f"bias={row['bias']:+6.3f} nats  pull={row['pull']:+5.2f}",
            flush=True,
        )
        rows.append(row)

    bias = np.array([r["bias"] for r in rows])
    pull = np.array([r["pull"] for r in rows])
    mean_bias = float(np.mean(bias))
    # standard error on the mean: with n trials the mean bias is only resolved
    # to std/sqrt(n), so "consistent with zero" has to be judged against that
    stderr = float(np.std(bias, ddof=1) / np.sqrt(len(bias))) if len(bias) > 1 else float("nan")
    passed = abs(mean_bias) <= args.tolerance

    summary = {
        "config": vars(args) | {"outdir": str(args.outdir)},
        "bias_mean_nats": mean_bias,
        "bias_stderr_nats": stderr,
        "bias_std_nats": float(np.std(bias)),
        "bias_rms_nats": float(np.sqrt(np.mean(bias**2))),
        "pull_mean": float(np.mean(pull)),
        "pull_std": float(np.std(pull)),
        "tolerance_nats": args.tolerance,
        "passed": bool(passed),
        "rows": rows,
    }
    (args.outdir / "nested_validation.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    _plot(rows, args.outdir / "nested_validation.png", args.tolerance)

    print(
        f"\nnested-sampling bias = {mean_bias:+.3f} +/- {stderr:.3f} nats "
        f"(scatter {summary['bias_std_nats']:.3f}, RMS {summary['bias_rms_nats']:.3f})"
    )
    print(
        f"pull = {summary['pull_mean']:+.2f} +/- {summary['pull_std']:.2f} "
        "(should be ~0 +/- 1 if the quoted error bars are honest)"
    )
    print(
        f"{'PASS' if passed else 'FAIL'}: |mean bias| "
        f"{abs(mean_bias):.3f} vs {args.tolerance} nat tolerance"
    )
    print(f"Wrote {args.outdir / 'nested_validation.json'} and nested_validation.png")


if __name__ == "__main__":
    main()
