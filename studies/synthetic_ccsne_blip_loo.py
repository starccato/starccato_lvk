#!/usr/bin/env python
"""Scale-consistent synthetic CCSN-versus-blip predictive comparison.

This deliberately compares model families with PSIS-LOO expected log
predictive density (ELPD), not with a Bayes factor.  The data are synthetic
stationary white noise plus a CCSN decoder draw.  Waveforms and noise live in
the decoder's dimensionless, standardized units.

The pointwise likelihood contains one contribution per *interior complex
frequency bin*.  DC and Nyquist are omitted because they are real-valued and
therefore require different Gaussian normalizations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import arviz as az
import jax

# Configure precision and logical CPU devices before the first JAX computation.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpyro  # noqa: E402
import numpyro.distributions as dist  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

from starccato_jax.waveforms import StarccatoBlip, StarccatoCCSNe  # noqa: E402


def complex_whittle_loglik(
    data_fd: jax.Array,
    waveform_td: jax.Array,
    psd: jax.Array,
    *,
    dt: float,
    df: float,
) -> jax.Array:
    """Return correctly normalized log likelihood by complex frequency bin.

    For an interior positive-frequency bin, Re(d_tilde) and Im(d_tilde) are
    independent Normal variables with variance S_n(f)/(4 df).  Consequently,

      log p(d_k | h_k) = -log(2 pi sigma_k^2)
                         - |d_k-h_k|^2/(2 sigma_k^2).
    """

    waveform_fd = jnp.fft.rfft(waveform_td) * dt
    residual = data_fd[1:-1] - waveform_fd[1:-1]
    component_variance = psd[1:-1] / (4.0 * df)
    return -jnp.log(2.0 * jnp.pi * component_variance) - (
        jnp.abs(residual) ** 2 / (2.0 * component_variance)
    )


def make_model(
    decoder,
    data_fd: jax.Array,
    psd: jax.Array,
    *,
    dt: float,
    df: float,
    log_amp_loc: float,
    log_amp_scale: float,
):
    """Build one NumPyro model with the same amplitude prior for each family."""

    def model():
        z = numpyro.sample(
            "z",
            dist.Normal(0.0, 1.0).expand((decoder.latent_dim,)).to_event(1),
        )
        log_amp = numpyro.sample(
            "log_amp", dist.Normal(log_amp_loc, log_amp_scale)
        )
        unit_waveform = decoder.generate(z[None, :])[0]
        waveform = jnp.exp(log_amp) * unit_waveform
        pointwise = complex_whittle_loglik(
            data_fd, waveform, psd, dt=dt, df=df
        )
        numpyro.factor("whittle", jnp.sum(pointwise))

    return model


def run_mcmc(
    model,
    key: jax.Array,
    *,
    warmup: int,
    samples: int,
    chains: int,
    target_accept: float,
) -> tuple[MCMC, float]:
    kernel = NUTS(model, target_accept_prob=target_accept)
    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=True,
    )
    started = perf_counter()
    mcmc.run(key, extra_fields=("accept_prob", "energy", "num_steps"))
    return mcmc, perf_counter() - started


def posterior_products(
    mcmc: MCMC,
    decoder,
    data_fd: jax.Array,
    psd: jax.Array,
    *,
    dt: float,
    df: float,
) -> tuple[az.InferenceData, np.ndarray]:
    """Build ArviZ data with pointwise log likelihood and decoded waveforms."""

    grouped = mcmc.get_samples(group_by_chain=True)
    z = jnp.asarray(grouped["z"])
    log_amp = jnp.asarray(grouped["log_amp"])
    n_chains, n_draws, latent_dim = z.shape
    z_flat = z.reshape((-1, latent_dim))
    log_amp_flat = log_amp.reshape((-1,))

    def evaluate_one(z_i, log_amp_i):
        waveform = jnp.exp(log_amp_i) * decoder.generate(z_i[None, :])[0]
        loglik = complex_whittle_loglik(data_fd, waveform, psd, dt=dt, df=df)
        return waveform, loglik

    waveform_flat, loglik_flat = jax.jit(jax.vmap(evaluate_one))(
        z_flat, log_amp_flat
    )
    waveforms = np.asarray(waveform_flat.reshape((n_chains, n_draws, -1)))
    loglik = np.asarray(loglik_flat.reshape((n_chains, n_draws, -1)))

    # Construct this explicitly.  az.from_numpyro(log_likelihood=True) cannot
    # extract pointwise terms from a numpyro.factor site, and log_likelihood is
    # a boolean in current ArviZ rather than a factor-to-deterministic mapping.
    idata = az.from_dict(
        {
            "posterior": {
                "z": np.asarray(z),
                "log_amp": np.asarray(log_amp),
            },
            "log_likelihood": {"frequency_bin": loglik},
        },
        sample_dims=("chain", "draw"),
        coords={
            "latent": np.arange(latent_dim),
            "frequency": np.asarray(
                jnp.fft.rfftfreq(decoder.data_dim, d=dt)[1:-1]
            ),
        },
        dims={"z": ("latent",), "frequency_bin": ("frequency",)},
    )
    return idata, waveforms


def diagnostics(mcmc: MCMC, idata) -> dict[str, float | int]:
    summary = az.summary(
        idata,
        var_names=["z", "log_amp"],
        kind="diagnostics",
        round_to=None,
    )
    extra = mcmc.get_extra_fields(group_by_chain=True)
    energy = np.asarray(extra["energy"])
    energy_variance = np.var(energy, axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ebfmi = np.mean(np.diff(energy, axis=1) ** 2, axis=1) / energy_variance
    return {
        "divergences": int(np.asarray(extra["diverging"]).sum()),
        "mean_accept_prob": float(np.asarray(extra["accept_prob"]).mean()),
        "max_num_steps": int(np.asarray(extra["num_steps"]).max()),
        "fraction_at_max_tree_depth": float(
            np.mean(np.asarray(extra["num_steps"]) >= 2**10 - 1)
        ),
        "ebfmi_by_chain": [float(value) for value in ebfmi],
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess_bulk": float(summary["ess_bulk"].min()),
        "min_ess_tail": float(summary["ess_tail"].min()),
    }


def waveform_summary(waveforms: np.ndarray) -> tuple[np.ndarray, ...]:
    flattened = waveforms.reshape((-1, waveforms.shape[-1]))
    return tuple(np.percentile(flattened, [5.0, 50.0, 95.0], axis=0))


def make_plot(
    output: Path,
    times: np.ndarray,
    data_td: np.ndarray,
    true_td: np.ndarray,
    noise_sigma: float,
    summaries: dict[str, tuple[np.ndarray, ...]],
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
    colors = {"CCSN": "C0", "Blip": "C3"}
    for row, name in enumerate(("CCSN", "Blip")):
        low, median, high = summaries[name]
        axes[row, 0].plot(times, data_td, color="0.65", lw=0.8, label="data")
        axes[row, 0].plot(
            times, true_td, color="k", lw=1.2, label="injected CCSN"
        )
        axes[row, 0].plot(
            times, median, color=colors[name], lw=1.2, label=f"{name} median"
        )
        axes[row, 0].fill_between(
            times,
            low,
            high,
            color=colors[name],
            alpha=0.25,
            label="90% waveform interval",
        )
        axes[row, 0].set_ylabel("standardized amplitude")
        axes[row, 0].legend(fontsize=8, loc="upper right")
        axes[row, 0].grid(alpha=0.2)

        residual = (data_td - median) / noise_sigma
        axes[row, 1].plot(times, residual, color=colors[name], lw=0.8)
        axes[row, 1].axhline(0.0, color="k", lw=0.7)
        axes[row, 1].axhspan(-2.0, 2.0, color="0.8", alpha=0.35)
        axes[row, 1].set_ylabel("median residual / sigma")
        axes[row, 1].grid(alpha=0.2)
        axes[row, 0].set_title(f"{name} waveform fit")
        axes[row, 1].set_title(f"{name} residual")

    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("out_synthetic_loo")
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-snr", type=float, default=12.0)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=2)
    parser.add_argument("--target-accept", type=float, default=0.90)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    signal_decoder = StarccatoCCSNe()
    glitch_decoder = StarccatoBlip()
    if signal_decoder.data_dim != glitch_decoder.data_dim:
        raise ValueError("The two decoder waveform lengths must match.")

    sample_rate = float(signal_decoder.data_dim)
    duration = 1.0
    n_time = signal_decoder.data_dim
    dt = 1.0 / sample_rate
    df = 1.0 / duration
    times = np.arange(n_time) * dt

    key = jax.random.PRNGKey(args.seed)
    key, key_z, key_noise, key_ccsn, key_blip = jax.random.split(key, 5)
    z_true = jax.random.normal(key_z, (1, signal_decoder.latent_dim))
    unit_true = signal_decoder.generate(z_true)[0]

    # The decoders emit standardized waveforms with RMS ~= 1.  Work in those
    # units and choose amplitude from a requested optimal white-noise SNR.
    noise_sigma = 1.0
    unit_snr = jnp.linalg.norm(unit_true) / noise_sigma
    true_amplitude = args.target_snr / unit_snr
    true_td = true_amplitude * unit_true
    noise_td = noise_sigma * jax.random.normal(key_noise, (n_time,))
    data_td = true_td + noise_td
    data_fd = jnp.fft.rfft(data_td) * dt

    # One-sided PSD corresponding to iid time-domain noise with variance sigma^2.
    psd = jnp.full((n_time // 2 + 1,), 2.0 * noise_sigma**2 * dt)
    prior_median_snr = 10.0
    log_amp_loc = float(jnp.log(prior_median_snr / unit_snr))
    log_amp_scale = 1.5

    models = {
        "CCSN": make_model(
            signal_decoder,
            data_fd,
            psd,
            dt=dt,
            df=df,
            log_amp_loc=log_amp_loc,
            log_amp_scale=log_amp_scale,
        ),
        "Blip": make_model(
            glitch_decoder,
            data_fd,
            psd,
            dt=dt,
            df=df,
            log_amp_loc=log_amp_loc,
            log_amp_scale=log_amp_scale,
        ),
    }
    decoders = {"CCSN": signal_decoder, "Blip": glitch_decoder}
    keys = {"CCSN": key_ccsn, "Blip": key_blip}

    idatas = {}
    waveform_draws = {}
    results: dict[str, object] = {
        "design": {
            "seed": args.seed,
            "injection": "CCSN",
            "target_snr": args.target_snr,
            "realized_signal_norm_over_sigma": float(
                jnp.linalg.norm(true_td) / noise_sigma
            ),
            "noise_sigma_time": noise_sigma,
            "one_sided_white_psd": float(psd[0]),
            "n_time": n_time,
            "n_complex_frequency_bins": n_time // 2 - 1,
            "amplitude_prior": {
                "distribution": "LogNormal induced by Normal(log_amp)",
                "log_amp_loc": log_amp_loc,
                "log_amp_scale": log_amp_scale,
            },
        },
        "sampler": {
            "warmup": args.warmup,
            "samples_per_chain": args.samples,
            "chains": args.chains,
            "target_accept": args.target_accept,
            "chain_method": "vectorized",
        },
        "models": {},
    }

    for name in ("CCSN", "Blip"):
        print(f"\nRunning {name} model")
        mcmc, runtime = run_mcmc(
            models[name],
            keys[name],
            warmup=args.warmup,
            samples=args.samples,
            chains=args.chains,
            target_accept=args.target_accept,
        )
        idata, waveforms = posterior_products(
            mcmc,
            decoders[name],
            data_fd,
            psd,
            dt=dt,
            df=df,
        )
        loo = az.loo(idata, pointwise=True, var_name="frequency_bin")
        diag = diagnostics(mcmc, idata)
        flattened_waveforms = waveforms.reshape((-1, waveforms.shape[-1]))
        median_waveform = np.median(flattened_waveforms, axis=0)
        posterior_amplitudes = np.exp(
            np.asarray(idata.posterior["log_amp"]).reshape(-1)
        )
        idatas[name] = idata
        waveform_draws[name] = waveforms
        results["models"][name] = {
            "runtime_seconds": runtime,
            "diagnostics": diag,
            "fit_summary": {
                "posterior_median_amplitude": float(
                    np.median(posterior_amplitudes)
                ),
                "posterior_median_snr": float(
                    np.median(posterior_amplitudes) * unit_snr
                ),
                "median_waveform_rmse_against_truth": float(
                    np.sqrt(
                        np.mean((median_waveform - np.asarray(true_td)) ** 2)
                    )
                ),
                "median_residual_rms_over_noise_sigma": float(
                    np.sqrt(
                        np.mean((np.asarray(data_td) - median_waveform) ** 2)
                    )
                    / noise_sigma
                ),
            },
            "loo": {
                "elpd": float(loo.elpd),
                "se": float(loo.se),
                "p": float(loo.p),
                "pareto_good_k_threshold": float(loo.good_k),
                "pareto_k_max": float(np.asarray(loo.pareto_k).max()),
                "n_pareto_k_bad": int(
                    np.sum(np.asarray(loo.pareto_k) > loo.good_k)
                ),
            },
        }
        print(json.dumps(results["models"][name], indent=2))

    comparison = az.compare(
        idatas, method="stacking", var_name="frequency_bin", round_to="none"
    )
    comparison.to_csv(args.output_dir / "loo_comparison.csv")
    results["loo_comparison"] = {
        model: {
            key: (
                None
                if isinstance(value, float) and not np.isfinite(value)
                else value.item() if hasattr(value, "item") else value
            )
            for key, value in row.items()
        }
        for model, row in comparison.to_dict(orient="index").items()
    }

    summaries = {
        name: waveform_summary(waveform_draws[name])
        for name in ("CCSN", "Blip")
    }
    make_plot(
        args.output_dir / "waveform_and_residual_checks.png",
        times,
        np.asarray(data_td),
        np.asarray(true_td),
        noise_sigma,
        summaries,
    )
    (args.output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n"
    )

    print("\nPSIS-LOO comparison (higher ELPD is better):")
    print(comparison.to_string())
    print(f"\nWrote results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
