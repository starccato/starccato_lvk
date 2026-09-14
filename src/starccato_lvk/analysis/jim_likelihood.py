from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import time
from jax.scipy.special import logsumexp
from numpyro.contrib.nested_sampling import NestedSampler
from numpyro.infer import MCMC, NUTS, init_to_uniform
from numpyro.util import enable_x64
from numpyro.infer.util import log_density

from ..jimgw.core.single_event.likelihood import (
    BaseTransientLikelihoodFD as TransientLikelihoodFD,
)

jax.config.update("jax_enable_x64", True)
numpyro.enable_x64()
enable_x64()

# Transient-time marginalization. The signal hypothesis places its burst at
# t_c + dt_i (geocentre arrival delay) while the detector-local glitch
# hypothesis sits at the trigger, so with a FIXED transient time the two models
# are evaluated at different instants and a trigger-centred glitch can be
# rejected purely because the signal template cannot reach it. Marginalizing a
# common t_c over the same window in both hypotheses removes that asymmetry.
# The window only has to absorb the trigger's OWN timing error once the known
# geocentre delay is applied as a centre offset (see ``_time_grid``): measured
# on 49 real O3b blips, |peak - trigger| is 0.24 ms median, 0.59 ms at p90 and
# 12.1 ms at p99, so +-10 ms covers the population. The historical +-25 ms was
# sized to let an UNCENTRED grid reach -dt_i for any sky (|dt| <= ~21 ms); with
# ``tc_centre_detector`` set that span is applied, not searched, and the extra
# nodes are pure cost. Running below ~21 ms WITHOUT centring is unsafe, and
# ``run_bcr_posteriors`` refuses it.
_TC_HALF_WIDTH_S = 0.010
_TC_UNCENTRED_MIN_HALF_WIDTH_S = 0.021


@dataclass
class LikelihoodRunResult:
    samples: Mapping[str, np.ndarray]
    logZ: float
    logZ_err: float
    runtime: float
    extra: Dict[str, np.ndarray | float]


@dataclass
class MAPInitializationResult:
    """Best local MAP point and diagnostics from a cheap multistart search."""

    values: Dict[str, float]
    log_density: float
    attempts: list[Dict[str, object]]
    runtime_seconds: float = 0.0
    basins: list[Dict[str, object]] = field(default_factory=list)
    best_basin_broad_hits: int = 0
    best_basin_refinement_hits: int = 0
    best_basin_reproduced: bool = False
    next_basin_delta_log_density: float = np.inf
    selected_chain_basin_ranks: list[int] = field(default_factory=list)


def _summarize_map_basins(
    attempts: Sequence[Mapping[str, object]],
    parameter_names: Sequence[str],
    parameter_scales: np.ndarray,
    basin_radius: float,
) -> list[Dict[str, object]]:
    """Greedily cluster optimized points in prior-standardized coordinates."""
    finite = [
        attempt
        for attempt in attempts
        if np.isfinite(float(attempt["log_density"]))
    ]
    ranked = sorted(
        finite, key=lambda item: float(item["log_density"]), reverse=True
    )
    basins: list[Dict[str, object]] = []
    for attempt in ranked:
        values = attempt["values"]
        point = (
            np.asarray([float(values[name]) for name in parameter_names])
            / parameter_scales
        )
        match = None
        for basin in basins:
            if np.linalg.norm(point - basin["center_scaled"]) <= basin_radius:
                match = basin
                break
        if match is None:
            match = {
                "values": dict(values),
                "log_density": float(attempt["log_density"]),
                "center_scaled": point,
                "attempt_indices": [],
                "broad_hits": 0,
                "refinement_hits": 0,
                "successful_hits": 0,
            }
            basins.append(match)
        match["attempt_indices"].append(int(attempt["attempt_index"]))
        stage = str(attempt.get("stage", "broad"))
        hit_key = "refinement_hits" if stage == "refinement" else "broad_hits"
        match[hit_key] += 1
        match["successful_hits"] += int(bool(attempt["success"]))

    if not basins:
        return []
    best_log_density = float(basins[0]["log_density"])
    for rank, basin in enumerate(basins):
        basin["rank"] = rank
        basin["delta_log_density"] = best_log_density - float(
            basin["log_density"]
        )
        basin["total_hits"] = int(
            basin["broad_hits"] + basin["refinement_hits"]
        )
        del basin["center_scaled"]
    return basins


def build_log_density_fn(model, model_kwargs):
    model_kwargs = jax.tree_util.tree_map(jnp.asarray, model_kwargs)

    def _logpost(params):
        log_prob, _ = log_density(model, (), model_kwargs, params)
        return log_prob

    return jax.jit(_logpost)


def find_multistart_map(
    likelihood: TransientLikelihoodFD,
    *,
    latent_names: Iterable[str],
    fixed_params: Mapping[str, float],
    rng_key: jax.Array,
    latent_sigma: float | Iterable[float] = 1.0,
    log_amp_sigma: float = 5.0,
    num_starts: int = 16,
    start_design: str = "sobol",
    log_amp_starts: Sequence[float] = (-2.0, 0.0, 2.0, 4.0),
    initial_values: Optional[Sequence[Mapping[str, float]]] = None,
    maxiter: int = 300,
    num_refine_candidates: int = 0,
    refine_starts_per_candidate: int = 0,
    refine_scale: float = 0.1,
    basin_radius: float = 0.25,
    minimum_broad_hits: int = 2,
    noise_scale_marginal: bool = False,
    nsm_a: float = 100.0,
    nsm_b: float | None = None,
    nsm_per_detector: bool = True,
    marginalize_amplitude: bool = False,
    marginalize_time: bool = False,
    tc_half_width: float = _TC_HALF_WIDTH_S,
    tc_centre: float = 0.0,
) -> MAPInitializationResult:
    """Find a local posterior mode for NUTS without nested sampling.

    The posterior is only ``len(latent_names) + 1`` dimensional for the
    single-detector glitch model, so several bounded L-BFGS searches are much
    cheaper than an evidence run. The search includes the all-zero latent
    point, a low-discrepancy Sobol design (or random prior draws), and a small
    grid in ``log_amp``. Caller-supplied starts (for example an encoder mean)
    are tried first.

    Optionally, the highest-density distinct basins are refined from nearby
    jittered points without rebuilding or recompiling the objective. Basin
    diagnostics report whether the winning basin was reached by multiple broad
    starts, rather than merely confirmed by local refinement.

    This locates high-density basins; it does not estimate their posterior
    masses. Separate NUTS runs should be used when multiple competitive MAP
    solutions are found.
    """
    from scipy.optimize import minimize
    from scipy.special import ndtri
    from scipy.stats import qmc

    started = time.perf_counter()
    latent_names = list(latent_names)
    if num_starts < 1:
        raise ValueError("num_starts must be at least 1.")
    if start_design not in {"random", "sobol"}:
        raise ValueError("start_design must be 'random' or 'sobol'.")
    if maxiter < 1:
        raise ValueError("maxiter must be at least 1.")
    if not log_amp_starts:
        raise ValueError("log_amp_starts must contain at least one value.")
    if num_refine_candidates < 0 or refine_starts_per_candidate < 0:
        raise ValueError("MAP refinement counts must be non-negative.")
    if refine_scale <= 0.0:
        raise ValueError("refine_scale must be positive.")
    if basin_radius <= 0.0:
        raise ValueError("basin_radius must be positive.")
    if minimum_broad_hits < 1:
        raise ValueError("minimum_broad_hits must be at least 1.")

    latent_sigma_arr = _normalise_latent_sigma(latent_sigma, latent_names)
    model, _, log_amp_sigma_val = _build_numpyro_model(
        likelihood,
        latent_names,
        latent_sigma_arr,
        log_amp_sigma,
        fixed_params,
        noise_scale_marginal=noise_scale_marginal,
        nsm_a=nsm_a,
        nsm_b=nsm_b,
        nsm_per_detector=nsm_per_detector,
        marginalize_amplitude=marginalize_amplitude,
        marginalize_time=marginalize_time,
        tc_half_width=tc_half_width,
        tc_centre=tc_centre,
    )
    logpost = build_log_density_fn(model, {})
    parameter_names = list(latent_names)
    if not marginalize_amplitude:
        parameter_names.append("log_amp")

    def vector_logpost(vector):
        return logpost(
            {name: vector[idx] for idx, name in enumerate(parameter_names)}
        )

    value_and_grad = jax.jit(jax.value_and_grad(lambda x: -vector_logpost(x)))

    def objective(vector):
        value, grad = value_and_grad(jnp.asarray(vector, dtype=jnp.float64))
        return float(value), np.asarray(grad, dtype=np.float64)

    starts: list[np.ndarray] = []
    for supplied in initial_values or ():
        starts.append(
            np.asarray(
                [supplied[name] for name in parameter_names], dtype=np.float64
            )
        )

    if start_design == "sobol":
        key_words = np.asarray(rng_key, dtype=np.uint32).reshape(-1)
        design_seed = int(
            np.bitwise_xor.reduce(key_words, initial=np.uint32(0))
        )
        design = qmc.Sobol(
            d=len(latent_names), scramble=True, seed=design_seed
        )
        exponent = int(np.ceil(np.log2(max(num_starts, 2))))
        unit_points = design.random_base2(exponent)[:num_starts]
        eps = np.finfo(np.float64).eps
        prior_latents = ndtri(np.clip(unit_points, eps, 1.0 - eps))
        prior_latents *= latent_sigma_arr
    else:
        prior_latents = (
            np.asarray(
                jax.random.normal(rng_key, (num_starts, len(latent_names))),
                dtype=np.float64,
            )
            * latent_sigma_arr
        )
    prior_latents[0] = 0.0
    for idx in range(num_starts):
        if marginalize_amplitude:
            starts.append(np.asarray(prior_latents[idx], dtype=np.float64))
        else:
            starts.append(
                np.concatenate(
                    [
                        prior_latents[idx],
                        [float(log_amp_starts[idx % len(log_amp_starts)])],
                    ]
                )
            )

    bounds = [
        (-8.0 * float(sigma), 8.0 * float(sigma)) for sigma in latent_sigma_arr
    ]
    if not marginalize_amplitude:
        bounds.append(
            (-4.0 * float(log_amp_sigma_val), 4.0 * float(log_amp_sigma_val))
        )

    attempts: list[Dict[str, object]] = []

    def optimize_start(
        start: np.ndarray, stage: str, candidate_rank: int | None = None
    ) -> None:
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": int(maxiter), "ftol": 1e-10, "gtol": 1e-6},
        )
        log_density_value = -float(result.fun)
        attempts.append(
            {
                "attempt_index": len(attempts),
                "stage": stage,
                "candidate_rank": candidate_rank,
                "initial_values": {
                    name: float(start[idx])
                    for idx, name in enumerate(parameter_names)
                },
                "values": {
                    name: float(result.x[idx])
                    for idx, name in enumerate(parameter_names)
                },
                "log_density": log_density_value,
                "success": bool(result.success),
                "iterations": int(result.nit),
                "message": str(result.message),
            }
        )

    for start in starts:
        optimize_start(start, "broad")

    parameter_scales = (
        np.asarray(latent_sigma_arr, dtype=np.float64)
        if marginalize_amplitude
        else np.concatenate([latent_sigma_arr, [float(log_amp_sigma_val)]])
    )
    broad_basins = _summarize_map_basins(
        attempts, parameter_names, parameter_scales, basin_radius
    )
    n_refine_candidates = min(num_refine_candidates, len(broad_basins))
    if n_refine_candidates and refine_starts_per_candidate:
        n_refinements = n_refine_candidates * refine_starts_per_candidate
        jitter = np.asarray(
            jax.random.normal(
                jax.random.fold_in(rng_key, 1),
                (n_refinements, len(parameter_names)),
            ),
            dtype=np.float64,
        ) * (refine_scale * parameter_scales)
        refinement_index = 0
        lower = np.asarray([bound[0] for bound in bounds])
        upper = np.asarray([bound[1] for bound in bounds])
        for candidate_rank in range(n_refine_candidates):
            center_values = broad_basins[candidate_rank]["values"]
            center = np.asarray(
                [center_values[name] for name in parameter_names],
                dtype=np.float64,
            )
            for _ in range(refine_starts_per_candidate):
                start = np.clip(
                    center + jitter[refinement_index], lower, upper
                )
                refinement_index += 1
                optimize_start(start, "refinement", candidate_rank)

    finite = [
        attempt for attempt in attempts if np.isfinite(attempt["log_density"])
    ]
    if not finite:
        raise RuntimeError(
            "All multistart MAP optimizations returned non-finite values."
        )
    basins = _summarize_map_basins(
        attempts, parameter_names, parameter_scales, basin_radius
    )
    best = max(finite, key=lambda attempt: float(attempt["log_density"]))
    best_basin = basins[0]
    next_delta = (
        float(basins[1]["delta_log_density"]) if len(basins) > 1 else np.inf
    )
    return MAPInitializationResult(
        values=dict(best["values"]),
        log_density=float(best["log_density"]),
        attempts=attempts,
        runtime_seconds=time.perf_counter() - started,
        basins=basins,
        best_basin_broad_hits=int(best_basin["broad_hits"]),
        best_basin_refinement_hits=int(best_basin["refinement_hits"]),
        best_basin_reproduced=(
            int(best_basin["broad_hits"]) >= minimum_broad_hits
        ),
        next_basin_delta_log_density=next_delta,
    )


def build_transient_likelihood(
    detectors,
    waveform,
    *,
    trigger_time: float,
    duration: float,
    post_trigger_duration: float,
) -> TransientLikelihoodFD:
    """Construct a JIM transient likelihood from prepared detectors and waveform.

    NOTE: the likelihood evaluates over the *full* rfft grid (its ``__init__``
    resets the detector frequency bounds to ``[0, inf]``, and the Starccato
    waveform requires the full grid anyway). The analysis band ``[flow, fmax]``
    and line notches are therefore enforced through the detector PSD, whose values
    are set to ``+inf`` outside the band and at lines (see
    ``multidet_data_prep._frequency_domain_representation``); those bins then
    contribute zero to the matched-filter inner product.
    """
    return TransientLikelihoodFD(
        detectors=detectors,
        waveform=waveform,
        trigger_time=float(trigger_time),
    )


def _normalise_latent_sigma(
    latent_sigma: float | Iterable[float], latent_names: Iterable[str]
) -> np.ndarray:
    latent_sigma = np.asarray(latent_sigma, dtype=np.float64)
    latent_names = list(latent_names)
    if latent_sigma.ndim == 0:
        latent_sigma = np.full((len(latent_names),), float(latent_sigma))
    elif latent_sigma.shape != (len(latent_names),):
        raise ValueError(
            "latent_sigma must be scalar or match number of latent dimensions."
        )
    return latent_sigma


_LN2 = float(np.log(2.0))
# log_amp marginalization grid: uniform in u = log_amp over +/-5 prior sigmas.
# 4096 nodes resolve likelihood peaks of width ~1/rho for rho up to ~300 at
# the production log_amp_sigma = 5.
_AMP_GRID_POINTS = 4096
_AMP_GRID_HALF_WIDTH_SIGMAS = 5.0

# --- adaptive log_amp quadrature -------------------------------------------
# The uniform grid above spends all 4096 nodes on the full +/-5 sigma prior
# range, but the integrand is a peak of width ~1/rho at u* = log(b/c) sitting
# on a plateau (the likelihood tends to 1 as A -> 0, so the low-u prior mass
# always contributes and can never be truncated away). Two consequences,
# both measured against a 4e6-node reference:
#
#   * the uniform grid UNDER-resolves the peak at high SNR -- error 1.2e-2
#     nats at rho = 180, 0.19 at rho = 400, 2.9 at rho = 1000. Real glitch
#     events in this campaign run at rho ~ 180, so the production setting is
#     already paying a small quadrature bias where it matters most.
#   * a purely peak-centred window is worse, not better: it truncates the
#     A -> 0 plateau and errs by ~0.1 nats at low SNR and ~0.8 nats for b < 0.
#
# The mesh below is the union of a coarse full-range set (which always covers
# the plateau) and a fine peak-local set (which resolves the peak wherever it
# is), integrated with composite-trapezoid weights on the merged, non-uniform
# mesh -- so there is no regime switch to get wrong. Measured worst-case error
# 2.2e-4 nats over rho in [0.1, 2000] and b < 0, with 256 nodes instead of
# 4096. That 16x is the dominant inner-loop cost when time marginalization is
# on, because the amplitude and time grids enter as an outer product.
_AMP_COARSE_NODES = 128
_AMP_LOCAL_NODES = 128
_AMP_LOCAL_HALF_WIDTHS = 10.0
# "uniform" reproduces the historical path exactly; "union" is the adaptive
# mesh, and is the default because it is both cheaper and more accurate.
#
# A/B on one real H1 event (all three classes, identical strain, time
# marginalization on) gave, against the uniform path:
#
#   class        rho     dlnZ_signal   dlnZ_glitch   |d|/sigma   speedup
#   noise        0.0        -0.0016       +0.0015       0.27      3.44x
#   inj_ccsn    20.6        -0.0202       -0.2852       1.04      2.32x
#   real_glitch 172.3       -0.0969       -0.1075       0.47      1.88x
#
# i.e. every difference sits inside the evidence estimator's own Monte Carlo
# error, which is 0.1-0.2 nats here -- an end-to-end "agrees to 1e-3 nats" test
# is not constructible, because re-running NUTS cannot reproduce itself to that
# precision. The tight statement lives in tests/test_amplitude_quadrature.py,
# which pins the quadrature itself at 2.2e-4 nats against a brute-force
# reference. Set STARCCATO_AMP_QUAD=uniform to reproduce pre-2026-08 runs.
_AMP_QUAD_MODE = os.environ.get("STARCCATO_AMP_QUAD", "union")


def _amplitude_union_nodes(b_t, c, log_amp_sigma: float):
    """``(u, log_w)`` of shape ``(n_nodes, n_t)`` for the log_amp integral.

    ``b_t`` carries one matched-filter coefficient per time node, so the peak
    location ``u* = log(b/c)`` and its width move with ``t`` and the local mesh
    has to follow them -- hence a per-time-node mesh rather than a shared one.

    Nodes are concatenated and sorted rather than de-duplicated: ``jnp.unique``
    has a data-dependent output shape and cannot be jitted, and a duplicated
    node contributes a zero-width trapezoid interval, which is harmless.
    """
    full_lo = -_AMP_GRID_HALF_WIDTH_SIGMAS * log_amp_sigma
    full_hi = _AMP_GRID_HALF_WIDTH_SIGMAS * log_amp_sigma
    n_t = b_t.shape[0]

    coarse = jnp.broadcast_to(
        jnp.linspace(full_lo, full_hi, _AMP_COARSE_NODES)[:, None],
        (_AMP_COARSE_NODES, n_t),
    )

    c = jnp.maximum(c, 1e-300)
    snr2 = jnp.maximum(b_t**2 / c, 1e-30)
    # b <= 0 has no positive-amplitude peak (the likelihood is maximal as
    # A -> 0), so anchor the local set at the bottom of the range instead of
    # taking the log of a non-positive number.
    u_star = jnp.where(
        b_t > 0.0, jnp.log(jnp.maximum(b_t, 1e-300) / c), full_lo
    )
    width = 1.0 / jnp.sqrt(snr2 + 1.0 / log_amp_sigma**2)
    lo = jnp.clip(u_star - _AMP_LOCAL_HALF_WIDTHS * width, full_lo, full_hi)
    hi = jnp.clip(u_star + _AMP_LOCAL_HALF_WIDTHS * width, full_lo, full_hi)
    frac = jnp.linspace(0.0, 1.0, _AMP_LOCAL_NODES)[:, None]
    local = lo[None, :] + frac * (hi - lo)[None, :]

    u = jnp.sort(jnp.concatenate([coarse, local], axis=0), axis=0)
    interior = 0.5 * (u[2:, :] - u[:-2, :])
    first = 0.5 * (u[1:2, :] - u[0:1, :])
    last = 0.5 * (u[-1:, :] - u[-2:-1, :])
    weights = jnp.concatenate([first, interior, last], axis=0)
    log_w = jnp.log(jnp.maximum(weights, 1e-300))

    # Detach the mesh from the parameters. The node positions depend on b, so
    # without this the gradient picks up mesh-motion terms routed through sort
    # and clip, whose kinks make the log-density measurably rougher -- measured
    # at ~400x the uniform grid's median gradient roughness, which is precisely
    # what provokes NUTS divergences and shrinks the step size (paying back the
    # speedup, or worse, biasing the chain). Holding the mesh fixed gives the
    # derivative of the integral at fixed nodes; the omitted mesh-motion term
    # vanishes for an accurate quadrature, since the value of a converged
    # integral does not depend on where its nodes sit. The estimator then has
    # the same smooth structure as the fixed uniform grid it replaces.
    return jax.lax.stop_gradient(u), jax.lax.stop_gradient(log_w)


def _amplitude_grid(log_amp_sigma: float):
    """Return (u nodes, log-prior at nodes, log du) for the log_amp marginal."""
    u = jnp.linspace(
        -_AMP_GRID_HALF_WIDTH_SIGMAS * log_amp_sigma,
        _AMP_GRID_HALF_WIDTH_SIGMAS * log_amp_sigma,
        _AMP_GRID_POINTS,
    )
    log_prior = dist.Normal(0.0, log_amp_sigma).log_prob(u)
    log_du = jnp.log(u[1] - u[0])
    return u, log_prior, log_du


def _amplitude_quadratic(likelihood, params):
    """Coefficients of ``log L(A) = A b - A^2 c / 2`` from two evaluations.

    The template enters the Gaussian JIM likelihood linearly in the amplitude
    ``A = exp(log_amp)``, so two likelihood calls determine the quadratic
    exactly without touching the vendored likelihood internals.
    """
    l1 = likelihood.evaluate({**params, "log_amp": 0.0}, None)
    l2 = likelihood.evaluate({**params, "log_amp": _LN2}, None)
    b = (4.0 * l1 - l2) / 2.0
    c = 2.0 * (b - l1)
    return b, c


def _direct_amplitude_coefficients(likelihood, params):
    """One unit waveform yields every detector's exact amplitude quadratic."""
    base = {
        **params, **getattr(likelihood, "fixed_parameters", {}),
        "log_amp": 0.0, "trigger_time": likelihood.trigger_time,
        "gmst": likelihood.gmst,
    }
    sky = likelihood.waveform(likelihood.frequencies, base)
    df = likelihood.frequencies[1] - likelihood.frequencies[0]
    coefficients = []
    for detector, band in zip(likelihood.detectors, likelihood.bands):
        h = band.response(detector, sky, base)
        b = 4 * df * jnp.sum(jnp.real(jnp.conj(h) * band.fd_data) / band.psd)
        c = 4 * df * jnp.sum(jnp.abs(h)**2 / band.psd)
        coefficients.append((b, c))
    return coefficients


def _time_grid(likelihood, tc_half_width: float, tc_centre: float = 0.0):
    """Static FFT time grid for the t_c marginal, centred on ``tc_centre``.

    Returns the in-window sample indices (a concrete NumPy array, so the gather
    stays jit-friendly), the FFT length, the frequency spacing, and the
    corresponding t_c values.

    ``tc_centre`` exists because the two hypotheses predict the transient at
    DIFFERENT times, by a known amount. The glitch is detector-local and sits
    at the trigger (centre 0). The coherent signal reaches the detector at
    ``t_c + dt_i``, so to put it on the same trigger its geocentre time must be
    ``-dt_i`` -- and with the sky held fixed (as the campaign does; the
    manifest carries ra/dec/psi) ``dt_i`` is a constant that can be COMPUTED
    rather than searched over. Centring each hypothesis on its own predicted
    arrival is what removes the timing asymmetry; the +-25 ms window was only
    ever wide enough to let a zero-centred grid reach ``-dt_i`` for any sky
    (|dt| <= ~21 ms), which is a very expensive way to apply a known offset.

    With the centring done, the window only has to absorb the trigger's own
    timing error. Measured on 49 real O3b blips with in-band peak/floor >= 10:
    |peak - trigger| is 0.24 ms median, 0.59 ms at p90, and 94% / 98% fall
    within +-2 / +-3 ms. So a few ms of freedom is physical; 25 ms is ~100x the
    measured uncertainty and buys nothing but grid points.
    """
    freqs = likelihood.detectors[0].sliced_frequencies
    n_freq = int(freqs.shape[0])
    n_time = 2 * (n_freq - 1)
    df = float(freqs[1] - freqs[0])
    dt = 1.0 / (n_time * df)
    index = np.arange(n_time)
    t = np.where(index < n_time // 2, index, index - n_time) * dt
    keep = np.flatnonzero(np.abs(t - float(tc_centre)) <= float(tc_half_width))
    if keep.size == 0:
        raise ValueError(
            f"tc_half_width={tc_half_width} s about tc_centre={tc_centre} s "
            f"spans no FFT sample (spacing {dt * 1e3:.3f} ms)."
        )
    return keep, n_time, df, t[keep]


class CompactProjection:
    """Matched-filter coefficients for a template that occupies part of the segment.

    The Starccato decoders emit 512 samples (0.125 s at 4096 Hz) which are
    zero-padded to the analysis segment before the FFT, so every likelihood
    evaluation pays for an rfft of the whole segment -- measured at 46% of the
    per-evaluation cost at 4 s, and linear in a segment length we would like to
    make LONGER (length is what gives the PSD the resolution to whiten lines).

    Nothing in the matched filter needs that FFT. Bring the whitened data into
    the time domain once and both inner products collapse onto the template's
    own support:

        <h|d>(lag m) = 2 F  sum_k core(k) y(start + k + m)
        <h|h>        = 2 F^2 dt  core^T T core,   T(k,l) = R(|k - l|)

    with ``y = irfft(d / S)`` carrying the detector's fixed delay and
    ``R = irfft(1 / S)``. Both are exact rearrangements of the frequency-domain
    sums (Parseval; the band is imposed by S = +inf, so the DC and Nyquist bins
    vanish and the one-sided sum closes), not approximations -- the test suite
    pins them against the frequency-domain path.

    The precondition is a FIXED sky: the delay and antenna pattern are baked
    into ``y`` at construction. With ``sample_sky`` the delay moves per sample
    and this cannot be used.
    """

    def __init__(
        self,
        *,
        frequencies: np.ndarray,
        fd_data: np.ndarray,
        psd: np.ndarray,
        n_time: int,
        core_start: int,
        core_length: int,
        lags: np.ndarray,
        antenna: float,
        delay: float,
        dt: float,
        continuous_oversample: int = 0,
    ) -> None:
        band = np.isfinite(psd)
        inv_psd = np.where(band, 1.0 / np.where(band, psd, 1.0), 0.0)
        whitened = np.where(band, fd_data, 0.0) * inv_psd
        # the fixed delay is a pure phase, applied once here instead of on
        # every evaluation
        whitened = whitened * np.exp(2j * np.pi * frequencies * delay)
        y = np.fft.irfft(whitened, n=n_time)
        rows = (
            core_start
            + np.arange(core_length)[None, :]
            + np.asarray(lags, dtype=np.int64)[:, None]
        ) % n_time
        self.y_lags = jnp.asarray(y[rows], dtype=jnp.float64)

        kernel = np.fft.irfft(inv_psd, n=n_time)
        # Exact circulant embedding of the symmetric Toeplitz quadratic.
        embedding = np.concatenate([kernel[:core_length], [0.0], kernel[1:core_length][::-1]])
        self.norm_spectrum = jnp.asarray(np.fft.rfft(embedding))
        self.core_length = core_length
        self.continuous_oversample = continuous_oversample
        if continuous_oversample:
            self.y_continuous = jnp.asarray(continuous_oversample * np.fft.irfft(whitened, n=n_time*continuous_oversample))
            self.continuous_indices = jnp.asarray((core_start + np.arange(core_length))*continuous_oversample)
            self.continuous_dt = dt / continuous_oversample
        self.b_scale = 2.0 * float(antenna)
        self.c_scale = 2.0 * float(antenna) ** 2 * float(dt)

    def coefficients(self, core: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """``(b(lag), c)`` for the unit-amplitude template ``core``."""
        return (
            self.b_scale * (self.y_lags @ core),
            self.norm(core),
        )


    def norm(self, core):
        padded = jnp.pad(core, (0, self.core_length))
        convolution = jnp.fft.irfft(jnp.fft.rfft(padded) * self.norm_spectrum, n=2*self.core_length)
        return self.c_scale * jnp.dot(core, convolution[:self.core_length])

    def continuous_coefficients(self, core, time):
        """Cubic interpolation of oversampled band-limited data, exact norm.

        This interpolates the smooth matched-filter coefficients, not the
        sharply peaked likelihood. Its accuracy is checked against direct
        Fourier phase shifts, including between original data samples.
        """
        position = time / self.continuous_dt
        integer = jnp.floor(position).astype(jnp.int32)
        fraction = position - integer
        indices = self.continuous_indices + integer
        y = self.y_continuous
        values = (
            -fraction*(fraction-1)*(fraction-2)/6 * y[(indices-1) % y.size]
            + (fraction+1)*(fraction-1)*(fraction-2)/2 * y[indices % y.size]
            - (fraction+1)*fraction*(fraction-2)/2 * y[(indices+1) % y.size]
            + (fraction+1)*fraction*(fraction-1)/6 * y[(indices+2) % y.size]
        )
        return self.b_scale*jnp.dot(core, values), self.norm(core)


def _compact_projections(likelihood, params, keep, n_time, waveform, *, unit_antenna=False, continuous_oversample=0):
    """One :class:`CompactProjection` per detector, or ``None`` if unusable."""
    core_length = int(getattr(waveform, "original_num_samples", 0))
    n_padded = int(getattr(waveform, "num_samples", 0))
    window = getattr(waveform, "_window_jnp", None)
    if core_length == 0 or n_padded != n_time or core_length > n_padded:
        return None
    core_start = (n_padded - core_length) // 2
    if window is not None:
        # the compact form assumes the segment window does not touch the
        # template; at roll_off=0.01 over 4 s the taper is ~41 samples and the
        # template sits in the middle, but check rather than assume
        if not bool(
            np.allclose(
                np.asarray(window)[core_start : core_start + core_length], 1.0
            )
        ):
            return None
    projections = []
    for ifo, band in zip(likelihood.detectors, likelihood.bands):
        if np.isfinite(np.asarray(ifo.sliced_psd)[[0, -1]]).any():
            return None  # the real-FFT normalization here excludes DC/Nyquist
        if "fd_response" not in vars(ifo) and not {
            "ra", "dec", "psi", "gmst", "trigger_time"
        } <= set(params):
            return None  # responding detector without a fixed sky
        # _clone_no_response_detector patches fd_response onto the INSTANCE,
        # so an instance attribute means the detector-local glitch clone
        responds = "fd_response" not in vars(ifo)
        if responds and hasattr(ifo, "antenna_pattern"):
            pattern = ifo.antenna_pattern(
                params["ra"], params["dec"], params["psi"], params["gmst"]
            )
            antenna = 1.0 if unit_antenna else float(pattern["p"])
            # (trigger_time - epoch) FIRST: both are ~1.26e9, so adding the
            # sub-millisecond geocentre delay before subtracting them costs
            # seven digits and lands a ~1e-7 s timing error in the phase
            delay = float(
                ifo.delay_from_geocenter(
                    params["ra"], params["dec"], params["gmst"]
                )
            ) + (float(params["trigger_time"]) - float(ifo.epoch))
        else:                       # detector-local glitch: no response at all
            antenna, delay = 1.0, 0.0
        projections.append(
            CompactProjection(
                frequencies=np.asarray(ifo.sliced_frequencies),
                fd_data=np.asarray(ifo.sliced_fd_data),
                psd=np.asarray(ifo.sliced_psd),
                n_time=n_time,
                core_start=core_start,
                core_length=core_length,
                lags=keep,
                continuous_oversample=continuous_oversample,
                antenna=antenna,
                delay=delay,
                dt=float(waveform.dt),
            )
        )
    return projections


def _amplitude_time_coefficients(likelihood, params, keep, n_time, df):
    """Per-detector ``(b(t), c)`` for the unit-amplitude template.

    ``log L(A, t) = A b(t) - A^2 c / 2`` with ``b(t) = <h_t|d>`` and
    ``c = <h|h>`` (independent of the shift, which is a pure phase). Every
    ``b(t)`` comes from one inverse real FFT rather than one likelihood call per
    grid point.

    With ``X(f) = h*(f) d(f) / S(f)`` on the full rfft grid,
    ``b(t_m) = 4 df Re sum_f X(f) e^{2 pi i f t_m}``, and because the analysis
    band is imposed by setting the PSD to ``+inf`` outside it, the zero and
    Nyquist bins of ``X`` vanish and the Hermitian sum reduces exactly to
    ``b(t_m) = 2 N df * irfft(X, n=N)[m]``.
    """
    base = {
        **params,
        "log_amp": 0.0,
        # The FFT supplies the shift, so the template is built unshifted; the
        # marginal is therefore over the absolute geocentre offset from the
        # trigger, whatever t_c the caller's fixed parameters carried.
        "t_c": 0.0,
        "trigger_time": likelihood.trigger_time,
        "gmst": likelihood.gmst,
    }
    waveform_sky = likelihood.waveform(likelihood.frequencies, base)
    n_freq = int(likelihood.frequencies.shape[0])
    coefficients = []
    for ifo, band in zip(likelihood.detectors, likelihood.bands):
        h = band.response(ifo, waveform_sky, base)
        # The irfft needs the full rfft grid, but only the in-band bins are
        # non-zero there (the notched/out-of-band PSD is +inf), so the
        # projection and the sums stay on the gathered band and only the
        # scatter pays for the full length.
        x = band.scatter(jnp.conj(h) * band.fd_data / band.psd, n_freq)
        b_t = 2.0 * n_time * df * jnp.fft.irfft(x, n=n_time)
        c = 4.0 * jnp.sum(jnp.real(jnp.conj(h) * h) / band.psd) * df
        coefficients.append((b_t[keep], c))
    return coefficients


def _coefficient_fn(likelihood, fixed_params, keep, n_time, df, sample_sky, sample_polarization=False, continuous_oversample=0):
    """``params -> [(b(lag), c), ...]``, using the compact path when it applies.

    Falls back to the frequency-domain path whenever the compact form's
    preconditions do not hold (a sampled sky, a template that fills the
    segment, a window that touches it). The two agree to ~1e-16.
    """
    compact = None
    if not sample_sky:
        compact = _compact_projections(
            likelihood,
            {
                **dict(fixed_params),
                "psi": fixed_params.get("psi", 0.0),
                "trigger_time": likelihood.trigger_time,
                "gmst": likelihood.gmst,
            },
            keep,
            n_time,
            likelihood.waveform,
            unit_antenna=sample_polarization,
            continuous_oversample=continuous_oversample,
        )
    if compact is None:
        def _frequency_domain(params):
            if continuous_oversample:
                return _direct_amplitude_coefficients(likelihood, params)
            return _amplitude_time_coefficients(
                likelihood, params, keep, n_time, df
            )

        return _frequency_domain

    core_waveform = likelihood.waveform.core_waveform
    polarization_responses = []
    if sample_polarization:
        # For this plus-only source, F_plus(psi) is a spin-2 rotation. Delay
        # stays fixed; the costly projections need only be computed once.
        for ifo in likelihood.detectors:
            if "fd_response" in vars(ifo):
                polarization_responses.append(None)
            else:
                polarization_responses.append(tuple(
                    float(ifo.antenna_pattern(fixed_params["ra"], fixed_params["dec"], angle, likelihood.gmst)["p"])
                    for angle in (0.0, np.pi / 4)
                ))

    def _compact(params):
        core = core_waveform({**params, "log_amp": 0.0})
        coefficients = [
            projection.continuous_coefficients(core, params["t_c"])
            if continuous_oversample else projection.coefficients(core)
            for projection in compact
        ]
        if sample_polarization:
            rotated = []
            for (b, c), response in zip(coefficients, polarization_responses):
                f = 1.0 if response is None else (
                    response[0] * jnp.cos(2 * params["psi"])
                    + response[1] * jnp.sin(2 * params["psi"])
                )
                rotated.append((f * b, f**2 * c))
            return rotated
        return coefficients

    return _compact


def _build_numpyro_model(
    likelihood: TransientLikelihoodFD,
    latent_names,
    latent_sigma,
    log_amp_sigma,
    fixed_params,
    noise_scale_marginal: bool = False,
    nsm_a: float = 100.0,
    nsm_b: float | None = None,
    nsm_per_detector: bool = True,
    sample_sky: bool = False,
    sample_polarization: bool = False,
    sample_time: bool = False,
    continuous_oversample: int = 0,
    t_c_sigma: float = 0.01,
    marginalize_amplitude: bool = False,
    marginalize_time: bool = False,
    tc_half_width: float = _TC_HALF_WIDTH_S,
    tc_centre: float = 0.0,
):
    """Build the NumPyro model for the signal/glitch posterior.

    With ``noise_scale_marginal`` the Gaussian likelihood is replaced by its
    PSD-amplitude-marginalised form: a single global noise scale ``eta`` (PSD =
    ``eta * S``) with an inverse-gamma prior is integrated out analytically,
    yielding the noise-relative log-likelihood

        log L = -(N + a) [ log(R/2 + b) - log(<d|d>/2 + b) ],   R = <d|d> - 2 log L_jim

    where ``N`` is the total in-band bin count and ``<d|d>`` is summed over
    detectors. This is 0 at ``h = 0`` (so ``logZ_noise = 0`` still holds), reduces
    to the Gaussian when the PSD is correct, and discounts spurious residual
    reduction by ~``1/eta`` when the data are louder than the PSD -- making the
    evidences robust to mis-estimated / non-stationary PSDs.

    With ``marginalize_amplitude`` the ``log_amp`` dimension is integrated out
    numerically under its exact N(0, log_amp_sigma) prior (dense trapezoid grid
    in ``log_amp``; the likelihood is an exact quadratic in ``A = exp(log_amp)``
    so the grid needs only two likelihood evaluations per latent point). This
    removes the low-amplitude funnel that makes NUTS diverge whenever the data
    do not constrain the amplitude, leaving a smooth ``len(latent_names)``-D
    posterior. The evidence is unchanged: Z = int p(z) L_marg(z) dz.

    With ``marginalize_time`` the transient time is additionally integrated out
    under a uniform prior on ``|t_c| <= tc_half_width``, using one inverse FFT
    per detector rather than one likelihood call per grid node. This is what
    makes the signal and glitch hypotheses commensurable: with a fixed transient
    time the signal burst sits at ``t_c + dt_i`` (geocentre delay) while the
    detector-local glitch sits at the trigger, so a trigger-centred glitch can
    be rejected because the signal template cannot reach it rather than because
    it is the wrong shape. Both hypotheses get the same window, so the Occam
    factor is identical; for the coherent signal a single shared ``t_c`` moves
    every detector together and inter-detector coherence is preserved.
    """
    if continuous_oversample < 0 or int(continuous_oversample) != continuous_oversample:
        raise ValueError("continuous_oversample must be a nonnegative integer")
    if continuous_oversample and not sample_time:
        raise ValueError("continuous_oversample requires sampled continuous time")
    if sample_time and (marginalize_time or sample_sky):
        raise ValueError("sample_time cannot be combined with grid time or sampled sky")
    latent_names = list(latent_names)
    latent_sigma_arr = _normalise_latent_sigma(latent_sigma, latent_names)
    log_amp_sigma = float(log_amp_sigma)

    dd_total = n_total = b_val = None
    nsm_terms = None
    if noise_scale_marginal:
        from .noise_evidence import band_quantities

        qs = [band_quantities(det) for det in likelihood.detectors]
        dd_total = float(sum(q.dd for q in qs))
        n_total = int(sum(q.n_bins for q in qs))
        b_val = float(nsm_a - 1.0) if nsm_b is None else float(nsm_b)
        if nsm_per_detector and len(likelihood.detectors) > 1:
            # PER-DETECTOR eta. A single global eta is inferred from the pooled
            # <d|d>, so one detector whose analysis chunk is poorly whitened
            # (unnotched violin modes ring up between the off-source PSD estimate
            # and the segment) inflates eta for EVERY detector and suppresses a
            # perfectly clean signal elsewhere: measured on event e31, a coherent
            # fit worth 780 nats was compressed to 6.9 because L1 carried
            # <d|d>/2N = 457 while H1 sat at 1.35. Independent per-detector eta
            # confines that penalty to the detector that earned it, which is what
            # makes a two-detector analysis no worse than the best single one.
            nsm_terms = [
                (
                    type(likelihood)(
                        detectors=[det],
                        waveform=likelihood.waveform,
                        trigger_time=likelihood.trigger_time,
                    ),
                    float(q.dd),
                    int(q.n_bins),
                )
                for det, q in zip(likelihood.detectors, qs)
            ]

    def _nsm(resid, dd, n_bins):
        """eta-marginalised log-likelihood for one noise scale (0 at h=0)."""
        return -(n_bins + nsm_a) * (
            jnp.log(resid / 2.0 + b_val) - jnp.log(dd / 2.0 + b_val)
        )

    if marginalize_amplitude:
        u_grid, u_log_prior, u_log_du = _amplitude_grid(log_amp_sigma)
        amp_grid = jnp.exp(u_grid)

    if marginalize_time:
        if sample_sky:
            raise ValueError(
                "marginalize_time and sample_sky both control t_c; enable only one."
            )
        tc_keep, tc_n_time, tc_df, tc_values = _time_grid(
            likelihood, tc_half_width, tc_centre
        )
        tc_coefficients = _coefficient_fn(
            likelihood, fixed_params, tc_keep, tc_n_time, tc_df, sample_sky, sample_polarization
        )
        # Uniform prior over the in-window grid nodes: the 1/n_t weight is the
        # Occam factor for the time freedom, and it is identical in both
        # hypotheses because both use the same window.
        tc_log_weight = -np.log(float(tc_keep.size))
        # _amplitude_time_coefficients already returns one (b(t), c) pair per
        # detector, so the per-detector eta marginal needs the (dd, n_bins)
        # bookkeeping only -- not the single-detector sub-likelihoods that the
        # scalar amplitude path has to build.
        nsm_time_bookkeeping = (
            [(dd_i, n_i) for _, dd_i, n_i in nsm_terms]
            if nsm_terms is not None
            else None
        )

    continuous_coefficients = None
    if sample_time and continuous_oversample:
        n_time = 2 * (len(likelihood.frequencies) - 1)
        continuous_coefficients = _coefficient_fn(
            likelihood, fixed_params, np.array([0]), n_time,
            float(likelihood.frequencies[1] - likelihood.frequencies[0]),
            sample_sky, sample_polarization, continuous_oversample,
        )

    def model():
        params = {}
        for idx, name in enumerate(latent_names):
            params[name] = numpyro.sample(
                name, dist.Normal(0.0, latent_sigma_arr[idx])
            )
        if not marginalize_amplitude:
            params["log_amp"] = numpyro.sample(
                "log_amp", dist.Normal(0.0, log_amp_sigma)
            )
        params.update(fixed_params)
        if sample_polarization and not sample_sky:
            params["psi"] = numpyro.sample("psi", dist.Uniform(0.0, jnp.pi))
        if sample_time:
            params["t_c"] = numpyro.sample("t_c", dist.Uniform(tc_centre - tc_half_width, tc_centre + tc_half_width))
        if sample_sky:
            # Isotropic sky + small time offset, sampled so the COHERENT signal must
            # explain every detector jointly (an incoherent single-detector glitch
            # cannot, regardless of the network geometry at the trigger time).
            # Sample sky on the 2-sphere via ProjectedNormal to avoid the ra wrap
            # boundary and the arcsin(dec) pole singularity that wreck NUTS.
            u_sky = numpyro.sample("u_sky", dist.ProjectedNormal(jnp.zeros(3)))
            params["ra"] = jnp.arctan2(u_sky[1], u_sky[0]) % (2.0 * jnp.pi)
            params["dec"] = jnp.arcsin(u_sky[2])
            params["psi"] = numpyro.sample("psi", dist.Uniform(0.0, jnp.pi))
            params["t_c"] = numpyro.sample("t_c", dist.Normal(0.0, t_c_sigma))
        if marginalize_time:
            coefficients = tc_coefficients(params)
            if marginalize_amplitude:
                b_t_total = sum(b for b, _ in coefficients)
                c_total = sum(c for _, c in coefficients)
                if _AMP_QUAD_MODE == "union":
                    # Per-time-node adaptive mesh. Node placement uses the
                    # summed (b, c) even in the noise-scale-marginal case: the
                    # per-detector nsm transform is monotone in the Gaussian
                    # exponent, so the summed peak still locates it well, and
                    # the coarse component covers the mesh regardless if that
                    # estimate is off -- the accuracy comes from the mesh, not
                    # from the centring being exact.
                    u_nodes, u_log_w = _amplitude_union_nodes(
                        b_t_total, c_total, log_amp_sigma
                    )
                    amp = jnp.exp(u_nodes)
                    node_log_prior = dist.Normal(0.0, log_amp_sigma).log_prob(
                        u_nodes
                    )
                    quad_log_weight = node_log_prior + u_log_w
                else:
                    # log L(A, t) on the outer product of the two grids:
                    # (n_amp, n_t). c is time-independent, so only b carries t.
                    amp = amp_grid[:, None]
                    quad_log_weight = u_log_prior[:, None] + u_log_du

                if nsm_time_bookkeeping is not None:
                    log_like_ut = 0.0
                    for (b_i, c_i), (dd_i, n_i) in zip(
                        coefficients, nsm_time_bookkeeping
                    ):
                        gauss_i = amp * b_i[None, :] - 0.5 * amp**2 * c_i
                        log_like_ut = log_like_ut + _nsm(
                            dd_i - 2.0 * gauss_i, dd_i, n_i
                        )
                else:
                    log_like_ut = (
                        amp * b_t_total[None, :] - 0.5 * amp**2 * c_total
                    )
                    if noise_scale_marginal:
                        log_like_ut = _nsm(
                            dd_total - 2.0 * log_like_ut, dd_total, n_total
                        )
                log_like = (
                    jax.scipy.special.logsumexp(log_like_ut + quad_log_weight)
                    + tc_log_weight
                )
            else:
                amp = jnp.exp(params["log_amp"])
                if nsm_time_bookkeeping is not None:
                    log_like_t = 0.0
                    for (b_i, c_i), (dd_i, n_i) in zip(
                        coefficients, nsm_time_bookkeeping
                    ):
                        gauss_i = amp * b_i - 0.5 * amp**2 * c_i
                        log_like_t = log_like_t + _nsm(
                            dd_i - 2.0 * gauss_i, dd_i, n_i
                        )
                else:
                    b_t = sum(b for b, _ in coefficients)
                    c_val = sum(c for _, c in coefficients)
                    log_like_t = amp * b_t - 0.5 * amp**2 * c_val
                    if noise_scale_marginal:
                        log_like_t = _nsm(
                            dd_total - 2.0 * log_like_t, dd_total, n_total
                        )
                log_like = (
                    jax.scipy.special.logsumexp(log_like_t) + tc_log_weight
                )
        elif marginalize_amplitude:
            per_detector = (continuous_coefficients(params) if continuous_coefficients is not None
                            else _direct_amplitude_coefficients(likelihood, params))
            coefficients = per_detector if nsm_terms is not None else [
                (sum(b for b, _ in per_detector), sum(c for _, c in per_detector))
            ]
            if _AMP_QUAD_MODE == "union":
                b_total = sum(b for b, _ in coefficients)
                c_total = sum(c for _, c in coefficients)
                u, log_w = _amplitude_union_nodes(jnp.atleast_1d(b_total), c_total, log_amp_sigma)
                u, log_w = u[:, 0], log_w[:, 0]
                amplitude = jnp.exp(u)
                weights = dist.Normal(0.0, log_amp_sigma).log_prob(u) + log_w
            else:
                amplitude = amp_grid
                weights = u_log_prior + u_log_du
            if nsm_terms is not None:
                log_like_u = 0.0
                for (b_i, c_i), (_, dd_i, n_i) in zip(coefficients, nsm_terms):
                    gauss_i = amplitude * b_i - .5 * amplitude**2 * c_i
                    log_like_u = log_like_u + _nsm(dd_i - 2 * gauss_i, dd_i, n_i)
            else:
                b, c = coefficients[0]
                log_like_u = amplitude * b - .5 * amplitude**2 * c
                if noise_scale_marginal:
                    log_like_u = _nsm(dd_total - 2 * log_like_u, dd_total, n_total)
            log_like = jax.scipy.special.logsumexp(log_like_u + weights)
        else:
            if nsm_terms is not None:
                log_like = 0.0
                for sub_like, dd_i, n_i in nsm_terms:
                    gauss_i = sub_like.evaluate(params, None)
                    log_like = log_like + _nsm(
                        dd_i - 2.0 * gauss_i, dd_i, n_i
                    )
            else:
                log_like = likelihood.evaluate(params, None)
                if noise_scale_marginal:
                    # R(theta) = <d-h|d-h>
                    log_like = _nsm(
                        dd_total - 2.0 * log_like, dd_total, n_total
                    )
        numpyro.factor("log_likelihood", log_like)

    if sample_sky:
        from numpyro.infer.reparam import ProjectedNormalReparam

        model = numpyro.handlers.reparam(
            model, config={"u_sky": ProjectedNormalReparam()}
        )

    return model, latent_sigma_arr, log_amp_sigma


def draw_conditional_log_amp(
    likelihood: TransientLikelihoodFD,
    samples: Mapping[str, np.ndarray],
    latent_names,
    fixed_params: Mapping[str, float],
    rng_key: jax.Array,
    *,
    log_amp_sigma: float = 5.0,
    noise_scale_marginal: bool = False,
    nsm_a: float = 100.0,
    nsm_b: float | None = None,
    nsm_per_detector: bool = True,
) -> np.ndarray:
    """Draw ``log_amp`` from its exact 1-D conditional for each latent sample.

    Used after amplitude-marginalized NUTS so the returned posterior keeps a
    ``log_amp`` column for plotting, railing checks, and saved samples. The
    conditional p(log_amp | z, d) is categorical on the same grid the marginal
    used, which is exact to the grid resolution.
    """
    latent_names = list(latent_names)
    u_grid, u_log_prior, _ = _amplitude_grid(float(log_amp_sigma))
    amp_grid = jnp.exp(u_grid)

    dd_total = n_total = b_val = None
    if noise_scale_marginal:
        from .noise_evidence import band_quantities

        qs = [band_quantities(det) for det in likelihood.detectors]
        dd_total = float(sum(q.dd for q in qs))
        n_total = int(sum(q.n_bins for q in qs))
        b_val = float(nsm_a - 1.0) if nsm_b is None else float(nsm_b)

    fixed = {
        key: jnp.asarray(value) for key, value in dict(fixed_params).items()
    }

    def conditional_draw(z_row, key):
        params = {name: z_row[idx] for idx, name in enumerate(latent_names)}
        b, c = _amplitude_quadratic(likelihood, {**params, **fixed})
        log_like_u = amp_grid * b - 0.5 * amp_grid**2 * c
        if noise_scale_marginal:
            resid = dd_total - 2.0 * log_like_u
            log_like_u = -(n_total + nsm_a) * (
                jnp.log(resid / 2.0 + b_val) - jnp.log(dd_total / 2.0 + b_val)
            )
        logits = log_like_u + u_log_prior
        return u_grid[dist.Categorical(logits=logits).sample(key)]

    z_matrix = jnp.stack(
        [jnp.asarray(samples[name]) for name in latent_names], axis=1
    )
    keys = jax.random.split(rng_key, z_matrix.shape[0])
    draws = jax.lax.map(
        lambda args: conditional_draw(args[0], args[1]), (z_matrix, keys)
    )
    return np.asarray(draws, dtype=np.float64)


def draw_conditional_time_and_log_amp(
    likelihood: TransientLikelihoodFD,
    samples: Mapping[str, np.ndarray],
    latent_names,
    fixed_params: Mapping[str, float],
    rng_key: jax.Array,
    *,
    log_amp_sigma: float = 5.0,
    tc_half_width: float = _TC_HALF_WIDTH_S,
    tc_centre: float = 0.0,
    noise_scale_marginal: bool = False,
    nsm_a: float = 100.0,
    nsm_b: float | None = None,
    nsm_per_detector: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint ``(t_c, log_amp)`` draw from the exact 2-D conditional per sample.

    The time-marginalized sampler explores the latent only, so the saved
    posterior needs both columns restored or every downstream reconstruction
    would place the template at ``t_c = 0`` -- which is precisely the pinned
    time the marginalization exists to remove. Drawing jointly (rather than
    ``t_c`` then ``log_amp``) matters because the two are correlated: a
    template sitting slightly off the burst compensates with a smaller
    amplitude.
    """
    latent_names = list(latent_names)
    u_grid, u_log_prior, _ = _amplitude_grid(float(log_amp_sigma))
    amp_grid = jnp.exp(u_grid)
    keep, n_time, df, t_values = _time_grid(likelihood, tc_half_width, tc_centre)
    coefficient_fn = _coefficient_fn(
        likelihood, fixed_params, keep, n_time, df, False
    )
    n_u, n_t = u_grid.shape[0], int(keep.size)

    dd_total = n_total = b_val = None
    nsm_book = None
    if noise_scale_marginal:
        from .noise_evidence import band_quantities

        qs = [band_quantities(det) for det in likelihood.detectors]
        dd_total = float(sum(q.dd for q in qs))
        n_total = int(sum(q.n_bins for q in qs))
        b_val = float(nsm_a - 1.0) if nsm_b is None else float(nsm_b)
        if nsm_per_detector and len(likelihood.detectors) > 1:
            nsm_book = [(float(q.dd), int(q.n_bins)) for q in qs]

    fixed = {
        key: jnp.asarray(value) for key, value in dict(fixed_params).items()
    }
    t_grid = jnp.asarray(t_values)

    def _nsm(resid, dd, n_bins):
        return -(n_bins + nsm_a) * (
            jnp.log(resid / 2.0 + b_val) - jnp.log(dd / 2.0 + b_val)
        )

    def conditional_draw(z_row, key):
        params = {name: z_row[idx] for idx, name in enumerate(latent_names)}
        coefficients = coefficient_fn({**params, **fixed})
        amp = amp_grid[:, None]
        if nsm_book is not None:
            log_like = 0.0
            for (b_i, c_i), (dd_i, n_i) in zip(coefficients, nsm_book):
                gauss_i = amp * b_i[None, :] - 0.5 * amp**2 * c_i
                log_like = log_like + _nsm(dd_i - 2.0 * gauss_i, dd_i, n_i)
        else:
            b_t = sum(b for b, _ in coefficients)
            c_val = sum(c for _, c in coefficients)
            log_like = amp * b_t[None, :] - 0.5 * amp**2 * c_val
            if noise_scale_marginal:
                log_like = _nsm(dd_total - 2.0 * log_like, dd_total, n_total)
        logits = (log_like + u_log_prior[:, None]).reshape(-1)
        flat = dist.Categorical(logits=logits).sample(key)
        return t_grid[flat % n_t], u_grid[flat // n_t]

    z_matrix = jnp.stack(
        [jnp.asarray(samples[name]) for name in latent_names], axis=1
    )
    keys = jax.random.split(rng_key, z_matrix.shape[0])
    t_draws, u_draws = jax.lax.map(
        lambda args: conditional_draw(args[0], args[1]), (z_matrix, keys)
    )
    return (
        np.asarray(t_draws, dtype=np.float64),
        np.asarray(u_draws, dtype=np.float64),
    )


def run_numpyro_sampling(
    likelihood: TransientLikelihoodFD,
    *,
    latent_names,
    fixed_params: Mapping[str, float],
    rng_key: jax.Array,
    latent_sigma: float | Iterable[float] = 1.0,
    log_amp_sigma: float = 1.0,
    num_warmup: int = 500,
    num_samples: int = 1000,
    num_chains: int = 1,
    dense_mass: bool = True,
    chain_method: str = "parallel",
    target_accept_prob: float = 0.8,
    max_tree_depth: int = 10,
    progress_bar: bool = True,
    init_strategy=None,
    init_params: Optional[Mapping[str, jax.Array]] = None,
    noise_scale_marginal: bool = False,
    nsm_a: float = 100.0,
    nsm_b: float | None = None,
    nsm_per_detector: bool = True,
    sample_sky: bool = False,
    marginalize_amplitude: bool = False,
    marginalize_time: bool = False,
    tc_half_width: float = _TC_HALF_WIDTH_S,
    tc_centre: float = 0.0,
) -> LikelihoodRunResult:
    """Run NumPyro NUTS sampling for the supplied likelihood."""
    if not 0.0 < target_accept_prob < 1.0:
        raise ValueError(
            "target_accept_prob must lie strictly between 0 and 1."
        )
    if max_tree_depth < 1:
        raise ValueError("max_tree_depth must be at least 1.")
    if chain_method not in {"parallel", "sequential", "vectorized"}:
        raise ValueError(
            "chain_method must be 'parallel', 'sequential', or 'vectorized'."
        )
    if init_strategy is not None and init_params is not None:
        raise ValueError("Specify only one of init_strategy and init_params.")

    model, latent_sigma_arr, log_amp_sigma_val = _build_numpyro_model(
        likelihood,
        latent_names,
        latent_sigma,
        log_amp_sigma,
        fixed_params,
        noise_scale_marginal=noise_scale_marginal,
        nsm_a=nsm_a,
        nsm_b=nsm_b,
        nsm_per_detector=nsm_per_detector,
        sample_sky=sample_sky,
        marginalize_amplitude=marginalize_amplitude,
        marginalize_time=marginalize_time,
        tc_half_width=tc_half_width,
        tc_centre=tc_centre,
    )

    strategy = (
        init_strategy if init_strategy is not None else init_to_uniform()
    )
    kernel = NUTS(
        model,
        dense_mass=dense_mass,
        init_strategy=strategy,
        target_accept_prob=float(target_accept_prob),
        max_tree_depth=int(max_tree_depth),
    )
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
    )
    t0 = time.perf_counter()
    mcmc.run(
        rng_key,
        init_params=init_params,
        extra_fields=(
            "diverging",
            "accept_prob",
            "num_steps",
            "energy",
            "potential_energy",
        ),
    )
    runtime = time.perf_counter() - t0
    samples = {
        name: np.asarray(value) for name, value in mcmc.get_samples().items()
    }
    samples_grouped = {
        name: np.asarray(value)
        for name, value in mcmc.get_samples(group_by_chain=True).items()
    }
    sample_stats = {
        name: np.asarray(value)
        for name, value in mcmc.get_extra_fields().items()
    }

    logpost_single = build_log_density_fn(model, {})
    logpost_vectorized = jax.vmap(logpost_single)
    log_posterior = np.asarray(
        logpost_vectorized({k: jnp.asarray(v) for k, v in samples.items()})
    )

    return LikelihoodRunResult(
        samples=samples,
        logZ=np.nan,
        logZ_err=np.nan,
        runtime=float(runtime),
        extra={
            "num_chains": num_chains,
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "dense_mass": bool(dense_mass),
            "chain_method": chain_method,
            "target_accept_prob": float(target_accept_prob),
            "max_tree_depth": int(max_tree_depth),
            "samples_grouped": samples_grouped,
            "log_posterior": log_posterior,
            "latent_sigma": np.asarray(latent_sigma_arr),
            "log_amp_sigma": float(log_amp_sigma_val),
            **sample_stats,
        },
    )


class NestedConvergenceError(RuntimeError):
    """An evidence run stopped without satisfying its evidence criterion."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(f"Nested evidence incomplete: {diagnostics}")


def _nested_diagnostics(results, *, dlogz):
    # JAXNS exposes a bitmask; bit 2 means the remaining-evidence test passed.
    reason = int(getattr(results, "termination_reason", 0))
    logz = float(getattr(results, "log_Z_mean", np.nan))
    error = float(getattr(results, "log_Z_uncert", np.nan))
    return {
        "termination_reason": reason,
        "dlogz_target": float(dlogz),
        "dlogz_reached": bool(reason & (1 << 2)),
        "sample_budget_reached": bool(reason & 1),
        "converged": bool(reason & (1 << 2)) and bool(
            np.isfinite(logz) and np.isfinite(error) and error >= 0
        ),
        "logZ": logz,
        "logZ_err": error,
        "ess": float(getattr(results, "ESS", np.nan)),
        "num_samples": int(getattr(results, "total_num_samples", 0)),
        "num_likelihood_evaluations": int(
            getattr(results, "total_num_likelihood_evaluations", 0)
        ),
    }


def run_nested_sampling(
    likelihood: TransientLikelihoodFD,
    *,
    latent_names,
    fixed_params: Mapping[str, float],
    rng_key: jax.Array,
    latent_sigma: float | Iterable[float] = 1.0,
    log_amp_sigma: float = 1.0,
    num_live_points: int = 100,
    max_samples: int = 2000,
    num_posterior_samples: int = 200,
    verbose: bool = True,
    dlogz: float = 0.1,
    gradient_guided: bool = True,
    difficult_model: bool = False,
    noise_scale_marginal: bool = False,
    nsm_a: float = 100.0,
    nsm_b: float | None = None,
    nsm_per_detector: bool = True,
    sample_sky: bool = False,
    sample_polarization: bool = False,
    sample_time: bool = False,
    continuous_oversample: int = 0,
    marginalize_amplitude: bool = False,
    marginalize_time: bool = False,
    tc_half_width: float = _TC_HALF_WIDTH_S,
    tc_centre: float = 0.0,
) -> LikelihoodRunResult:
    """Integrate until the remaining-evidence criterion is met.

    The sample limit is a resource cap, never a successful convergence test.
    ESS is recorded as a diagnostic and does not stop evidence integration.
    """
    if not np.isfinite(dlogz) or dlogz <= 0:
        raise ValueError("dlogz must be finite and positive")
    if num_live_points < 1 or max_samples <= num_live_points:
        raise ValueError("max_samples must exceed positive num_live_points")
    model, _, _ = _build_numpyro_model(
        likelihood,
        latent_names,
        latent_sigma,
        log_amp_sigma,
        fixed_params,
        noise_scale_marginal=noise_scale_marginal,
        nsm_a=nsm_a,
        nsm_b=nsm_b,
        nsm_per_detector=nsm_per_detector,
        sample_sky=sample_sky,
        sample_polarization=sample_polarization,
        sample_time=sample_time,
        continuous_oversample=continuous_oversample,
        marginalize_amplitude=marginalize_amplitude,
        marginalize_time=marginalize_time,
        tc_half_width=tc_half_width,
        tc_centre=tc_centre,
    )

    ns = NestedSampler(
        model,
        constructor_kwargs=dict(
            num_live_points=num_live_points,
            gradient_guided=gradient_guided,
            difficult_model=difficult_model,
            max_samples=max_samples,
            verbose=verbose,
        ),
        termination_kwargs=dict(dlogZ=dlogz, max_samples=max_samples),
    )
    run_key, sample_key = jax.random.split(rng_key)
    t0 = time.perf_counter()
    ns.run(run_key)
    runtime = time.perf_counter() - t0

    raw = getattr(ns, "_results", None)
    diagnostics = _nested_diagnostics(raw, dlogz=dlogz)
    diagnostics.update(
        sample_time=sample_time, sample_polarization=sample_polarization,
        continuous_oversample=continuous_oversample,
        gradient_guided=gradient_guided, difficult_model=difficult_model,
        num_live_points=num_live_points,
        max_samples=max_samples,
    )
    if not diagnostics["converged"]:
        raise NestedConvergenceError(diagnostics)

    weighted_samples, log_weights = ns.get_weighted_samples()
    log_weights = np.asarray(log_weights)
    weights = np.exp(log_weights - logsumexp(log_weights))
    posterior_samples = ns.get_samples(
        sample_key,
        num_posterior_samples,
        group_by_chain=False,
    )
    samples = {
        name: np.asarray(values) for name, values in posterior_samples.items()
    }

    try:
        logZ = float(ns.evidence)
        logZ_err = float(ns.evidence_error)
    except AttributeError:
        results = getattr(ns, "_results", None)
        if results is not None and hasattr(results, "log_Z_mean"):
            logZ = float(results.log_Z_mean)
            logZ_err = float(results.log_Z_uncert)
        else:
            logZ = float("nan")
            logZ_err = float("nan")

    if continuous_oversample:
        reference_model, _, _ = _build_numpyro_model(
            likelihood, latent_names, latent_sigma, log_amp_sigma, fixed_params,
            noise_scale_marginal=noise_scale_marginal, nsm_a=nsm_a, nsm_b=nsm_b,
            nsm_per_detector=nsm_per_detector, sample_sky=sample_sky,
            sample_polarization=sample_polarization, sample_time=sample_time,
            marginalize_amplitude=marginalize_amplitude,
            marginalize_time=marginalize_time, tc_half_width=tc_half_width,
            tc_centre=tc_centre, continuous_oversample=0,
        )
        audit = {name: jnp.asarray(values[:16]) for name, values in samples.items()}
        fast = jax.jit(jax.vmap(build_log_density_fn(model, {})))(audit)
        exact = jax.jit(jax.vmap(build_log_density_fn(reference_model, {})))(audit)
        delta = float(jnp.max(jnp.abs(fast-exact)))
        diagnostics["projection_check_max_abs_log_density_error"] = delta
        diagnostics["projection_check_draws"] = int(fast.size)
        diagnostics["projection_valid"] = bool(np.isfinite(delta) and delta < .01)
        if not diagnostics["projection_valid"]:
            diagnostics["converged"] = False
            raise NestedConvergenceError(diagnostics)

    extra = {
        "nested_diagnostics": diagnostics,
        "gradient_guided": gradient_guided,
        "dlogz": dlogz,
        "weighted_samples": {
            name: np.asarray(values)
            for name, values in weighted_samples.items()
        },
        "weights": weights,
        "log_weights": log_weights,
        "num_live_points": num_live_points,
        "max_samples": max_samples,
        "num_posterior_samples": num_posterior_samples,
    }

    return LikelihoodRunResult(
        samples=samples,
        logZ=logZ,
        logZ_err=logZ_err,
        runtime=float(runtime),
        extra=extra,
    )


def posterior_means(
    samples: Mapping[str, np.ndarray], parameter_names: Iterable[str]
) -> Dict[str, float | list[float]]:
    """Return posterior mean for listed parameters (scalars or vectors)."""
    means: Dict[str, float | list[float]] = {}
    for name in parameter_names:
        if name not in samples:
            continue
        value = np.asarray(samples[name])
        mean_val = np.mean(value, axis=0)
        if np.isscalar(mean_val) or mean_val.ndim == 0:
            means[name] = float(mean_val)
        else:
            means[name] = mean_val.tolist()
    return means
