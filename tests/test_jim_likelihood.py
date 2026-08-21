from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from starccato_lvk.analysis import jim_likelihood
from starccato_lvk.analysis import main as analysis_main


class _FakeMCMC:
    def __init__(self, kernel, **kwargs):
        self.kernel = kernel
        self.kwargs = kwargs
        self.extra_fields = None

    def run(self, rng_key, *, extra_fields, init_params=None):
        self.extra_fields = extra_fields
        self.init_params = init_params

    def get_samples(self, group_by_chain=False):
        if group_by_chain:
            return {"z0": jnp.zeros((1, 2)), "log_amp": jnp.zeros((1, 2))}
        return {"z0": jnp.zeros(2), "log_amp": jnp.zeros(2)}

    def get_extra_fields(self):
        return {name: np.zeros(2) for name in self.extra_fields}


def test_run_numpyro_sampling_forwards_nuts_controls_and_diagnostics(
    monkeypatch,
):
    nuts_kwargs = {}
    mcmc_instances = []

    def fake_build_model(*args, **kwargs):
        return object(), np.ones(1), 5.0

    def fake_nuts(model, **kwargs):
        nuts_kwargs.update(kwargs)
        return object()

    def fake_mcmc(kernel, **kwargs):
        instance = _FakeMCMC(kernel, **kwargs)
        mcmc_instances.append(instance)
        return instance

    monkeypatch.setattr(
        jim_likelihood, "_build_numpyro_model", fake_build_model
    )
    monkeypatch.setattr(jim_likelihood, "NUTS", fake_nuts)
    monkeypatch.setattr(jim_likelihood, "MCMC", fake_mcmc)
    monkeypatch.setattr(
        jim_likelihood,
        "build_log_density_fn",
        lambda model, kwargs: lambda params: jnp.asarray(0.0),
    )

    result = jim_likelihood.run_numpyro_sampling(
        object(),
        latent_names=["z0"],
        fixed_params={},
        rng_key=jax.random.PRNGKey(0),
        target_accept_prob=0.95,
        max_tree_depth=12,
        chain_method="vectorized",
        init_params={"z0": jnp.zeros(1), "log_amp": jnp.zeros(1)},
        progress_bar=False,
    )

    assert nuts_kwargs["target_accept_prob"] == 0.95
    assert nuts_kwargs["max_tree_depth"] == 12
    assert result.extra["target_accept_prob"] == 0.95
    assert result.extra["max_tree_depth"] == 12
    assert result.extra["chain_method"] == "vectorized"
    assert mcmc_instances[0].kwargs["chain_method"] == "vectorized"
    assert mcmc_instances[0].init_params is not None
    assert set(mcmc_instances[0].extra_fields) == {
        "diverging",
        "accept_prob",
        "num_steps",
        "energy",
        "potential_energy",
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_accept_prob": 1.0}, "target_accept_prob"),
        ({"target_accept_prob": 0.0}, "target_accept_prob"),
        ({"max_tree_depth": 0}, "max_tree_depth"),
        ({"chain_method": "vmap"}, "chain_method"),
    ],
)
def test_run_numpyro_sampling_rejects_invalid_nuts_controls(kwargs, message):
    with pytest.raises(ValueError, match=message):
        jim_likelihood.run_numpyro_sampling(
            object(),
            latent_names=["z0"],
            fixed_params={},
            rng_key=jax.random.PRNGKey(0),
            progress_bar=False,
            **kwargs,
        )


def test_run_numpyro_sampling_rejects_two_initialization_interfaces():
    with pytest.raises(ValueError, match="only one"):
        jim_likelihood.run_numpyro_sampling(
            object(),
            latent_names=["z0"],
            fixed_params={},
            rng_key=jax.random.PRNGKey(0),
            init_strategy=object(),
            init_params={"z0": jnp.zeros(2), "log_amp": jnp.zeros(2)},
            progress_bar=False,
        )


def test_find_multistart_map_recovers_quadratic_mode(monkeypatch):
    monkeypatch.setattr(
        jim_likelihood,
        "_build_numpyro_model",
        lambda *args, **kwargs: (object(), np.ones(1), 5.0),
    )

    def fake_log_density(model, kwargs):
        def logpost(params):
            return -(
                (params["z0"] - 0.75) ** 2 + (params["log_amp"] - 2.5) ** 2
            )

        return logpost

    monkeypatch.setattr(
        jim_likelihood, "build_log_density_fn", fake_log_density
    )
    result = jim_likelihood.find_multistart_map(
        object(),
        latent_names=["z0"],
        fixed_params={},
        rng_key=jax.random.PRNGKey(2),
        num_starts=3,
        maxiter=100,
    )

    assert result.values["z0"] == pytest.approx(0.75, abs=1e-5)
    assert result.values["log_amp"] == pytest.approx(2.5, abs=1e-5)
    assert result.log_density == pytest.approx(0.0, abs=1e-8)
    assert len(result.attempts) == 3
    assert result.runtime_seconds >= 0.0


def test_find_multistart_map_refines_and_reports_reproducible_basin(
    monkeypatch,
):
    monkeypatch.setattr(
        jim_likelihood,
        "_build_numpyro_model",
        lambda *args, **kwargs: (object(), np.ones(1), 5.0),
    )

    def fake_log_density(model, kwargs):
        def logpost(params):
            return -(
                (params["z0"] - 0.75) ** 2 + (params["log_amp"] - 2.5) ** 2
            )

        return logpost

    monkeypatch.setattr(
        jim_likelihood, "build_log_density_fn", fake_log_density
    )
    result = jim_likelihood.find_multistart_map(
        object(),
        latent_names=["z0"],
        fixed_params={},
        rng_key=jax.random.PRNGKey(2),
        num_starts=4,
        num_refine_candidates=1,
        refine_starts_per_candidate=3,
        maxiter=100,
    )

    assert len(result.attempts) == 7
    assert result.best_basin_broad_hits == 4
    assert result.best_basin_refinement_hits == 3
    assert result.best_basin_reproduced
    assert result.next_basin_delta_log_density == np.inf
    assert result.basins[0]["total_hits"] == 7
    assert {attempt["stage"] for attempt in result.attempts} == {
        "broad",
        "refinement",
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_refine_candidates": -1}, "non-negative"),
        ({"refine_starts_per_candidate": -1}, "non-negative"),
        ({"refine_scale": 0.0}, "refine_scale"),
        ({"basin_radius": 0.0}, "basin_radius"),
        ({"minimum_broad_hits": 0}, "minimum_broad_hits"),
        ({"start_design": "latin_hypercube"}, "start_design"),
    ],
)
def test_find_multistart_map_rejects_invalid_refinement_settings(
    monkeypatch, kwargs, message
):
    with pytest.raises(ValueError, match=message):
        jim_likelihood.find_multistart_map(
            object(),
            latent_names=["z0"],
            fixed_params={},
            rng_key=jax.random.PRNGKey(0),
            **kwargs,
        )


def test_save_map_initialization_writes_json_safe_diagnostics(tmp_path):
    result = jim_likelihood.MAPInitializationResult(
        values={"z0": 0.5, "log_amp": 1.0},
        log_density=4.0,
        attempts=[],
        runtime_seconds=0.25,
        best_basin_broad_hits=2,
        best_basin_reproduced=True,
        next_basin_delta_log_density=np.inf,
    )

    analysis_main._save_map_initialization(tmp_path, result)

    payload = json.loads((tmp_path / "map_initialization.json").read_text())
    assert payload["method"] == "sobol_multistart_lbfgs"
    assert payload["next_basin_delta_log_density"] is None
    assert payload["best_basin_reproduced"] is True


def test_map_nuts_initialization_spreads_vectorized_chains_across_modes():
    basins = [
        {
            "values": {"z0": 0.1, "log_amp": 1.0},
            "delta_log_density": 0.0,
        },
        {
            "values": {"z0": 0.8, "log_amp": 2.0},
            "delta_log_density": 0.5,
        },
        {
            "values": {"z0": -2.0, "log_amp": -1.0},
            "delta_log_density": 10.0,
        },
    ]
    result = jim_likelihood.MAPInitializationResult(
        values=dict(basins[0]["values"]),
        log_density=4.0,
        attempts=[],
        basins=basins,
    )

    strategy, init_params, chain_method = (
        analysis_main._map_nuts_initialization(
            result, ["z0", "log_amp"], num_chains=4
        )
    )

    assert strategy is None
    assert chain_method == "vectorized"
    assert result.selected_chain_basin_ranks == [0, 1, 0, 1]
    np.testing.assert_allclose(init_params["z0"], [0.1, 0.8, 0.1, 0.8])
    np.testing.assert_allclose(init_params["log_amp"], [1.0, 2.0, 1.0, 2.0])


def _likelihood_result_with_chains(chains, *, divergences=0):
    chains = np.asarray(chains, dtype=float)
    return jim_likelihood.LikelihoodRunResult(
        samples={"z0": chains.reshape(-1)},
        logZ=np.nan,
        logZ_err=np.nan,
        runtime=0.1,
        extra={
            "samples_grouped": {"z0": chains},
            "num_chains": chains.shape[0],
            "diverging": np.asarray(
                [True] * divergences + [False] * (chains.size - divergences)
            ),
        },
    )


def test_require_nuts_convergence_accepts_mixed_chains():
    draws = np.random.default_rng(4).normal(size=(2, 1000))
    result = _likelihood_result_with_chains(draws)

    analysis_main._require_nuts_convergence("test", result)


def test_require_nuts_convergence_rejects_bad_rhat_before_evidence():
    draws = np.linspace(-1.0, 1.0, 200)
    result = _likelihood_result_with_chains([draws, draws + 10.0])

    with pytest.raises(RuntimeError, match="lnZ was not computed"):
        analysis_main._require_nuts_convergence("test", result)


def test_require_nuts_convergence_divergence_fraction():
    draws = np.random.default_rng(5).normal(size=(2, 1000))

    # a handful of divergent transitions (<1%) is tolerated ...
    tolerable = _likelihood_result_with_chains(draws, divergences=10)
    analysis_main._require_nuts_convergence("test", tolerable)

    # ... but a large fraction is not
    heavy = _likelihood_result_with_chains(draws, divergences=100)
    with pytest.raises(RuntimeError, match="divergence fraction"):
        analysis_main._require_nuts_convergence("test", heavy)


def test_high_level_nuts_workflows_require_two_chains(tmp_path):
    with pytest.raises(ValueError, match="at least two chains"):
        analysis_main.run_starccato_analysis(
            ["L1"], str(tmp_path), num_chains=1
        )
    with pytest.raises(ValueError, match="at least two chains"):
        analysis_main.run_bcr_posteriors(["L1"], str(tmp_path), num_chains=1)


# --------------------------------------------------------------------------
# Transient-time marginalization
# --------------------------------------------------------------------------
#
# A toy frequency-domain likelihood with the same interface the real one
# exposes, so the t_c marginal can be checked against brute force without
# strain bundles. The maths under test is that b(t) = <h_t|d> for every shift
# on the grid comes out of ONE inverse real FFT, and that the joint (A, t)
# integral matches an explicit double sum.


class _ToyDetector:
    def __init__(self, freqs, psd, data):
        self.sliced_frequencies = freqs
        self.sliced_psd = psd
        self.sliced_fd_data = data

    def fd_response(self, freqs, h_sky, params):
        # Unit antenna response; only the t_c phase matters here, and it uses
        # the same sign convention as the vendored detector.
        return h_sky * jnp.exp(-2j * jnp.pi * freqs * params["t_c"])


class _ToyLikelihood:
    """Two detectors, flat in-band PSD, +inf out of band (as in production)."""

    def __init__(self, n_time=256, duration=1.0, flow=20.0, fmax=100.0, seed=0):
        df = 1.0 / duration
        freqs = jnp.arange(n_time // 2 + 1) * df
        band = (freqs >= flow) & (freqs <= fmax)
        psd = jnp.where(band, 1e-2, jnp.inf)
        rng = np.random.default_rng(seed)
        # A burst sitting away from t=0, so a pinned template would miss it.
        t = np.arange(n_time) / (n_time * df)
        t = np.where(t < duration / 2, t, t - duration)
        burst = np.exp(-0.5 * ((t - 0.012) / 0.004) ** 2) * np.cos(
            2 * np.pi * 60.0 * (t - 0.012)
        )
        noise = rng.normal(scale=0.05, size=n_time)
        self.detectors = [
            _ToyDetector(freqs, psd, jnp.asarray(np.fft.rfft(burst * s + noise)))
            for s in (1.0, 0.7)
        ]
        self.frequencies = freqs
        self.trigger_time = 0.0
        self.gmst = 0.0
        self._template = jnp.asarray(np.fft.rfft(
            np.exp(-0.5 * (t / 0.004) ** 2) * np.cos(2 * np.pi * 60.0 * t)
        ))
        self.waveform = self._waveform

    def _waveform(self, freqs, params):
        return self._template * jnp.exp(params["log_amp"])

    def evaluate(self, params, data):
        df = self.frequencies[1] - self.frequencies[0]
        total = 0.0
        h_sky = self.waveform(self.frequencies, params)
        for ifo in self.detectors:
            h = ifo.fd_response(ifo.sliced_frequencies, h_sky, params)
            psd = ifo.sliced_psd
            total += 4.0 * jnp.sum(
                jnp.real(jnp.conj(h) * ifo.sliced_fd_data) / psd
            ) * df - 2.0 * jnp.sum(jnp.real(jnp.conj(h) * h) / psd) * df
        return total


def test_time_grid_spans_the_requested_window():
    like = _ToyLikelihood()
    keep, n_time, df, t_values = jim_likelihood._time_grid(like, 0.05)
    assert n_time == 256
    assert np.abs(t_values).max() <= 0.05
    # symmetric about zero and gap-free at the FFT spacing
    assert np.isclose(t_values.min(), -t_values.max(), atol=1.0 / (n_time * df))
    assert np.allclose(np.diff(np.sort(t_values)), 1.0 / (n_time * df))


def test_time_grid_centre_shifts_the_window_without_changing_its_width():
    """tc_centre must be inert at 0.0 and shift, not resize, the window.

    A narrow window centred away from the burst's true location has to reach
    it -- this is the whole point of centring: a window sized for TRIGGER
    timing error (a few ms) can only stay that narrow if it is aimed at the
    known offset first.
    """
    like = _ToyLikelihood()  # burst sits at t=+12ms
    half = 0.006

    keep0, n_time, df, t0 = jim_likelihood._time_grid(like, half, 0.0)
    keepc, _, _, tc = jim_likelihood._time_grid(like, half, 0.012)

    assert np.isclose(t0.min(), -half, atol=1.0 / (n_time * df))
    assert np.isclose(t0.max(), half, atol=1.0 / (n_time * df))
    assert np.isclose(tc.min(), 0.012 - half, atol=1.0 / (n_time * df))
    assert np.isclose(tc.max(), 0.012 + half, atol=1.0 / (n_time * df))
    # same width, just relocated
    assert keep0.size == keepc.size
    # the burst at +12ms is outside the zero-centred window but inside the
    # centred one
    assert not np.any(np.abs(t0 - 0.012) < 1.0 / (n_time * df))
    assert np.any(np.abs(tc - 0.012) < 1.0 / (n_time * df))


def test_time_grid_default_centre_reproduces_uncentred_grid():
    """tc_centre's default (0.0) must be a no-op, matching pre-centring code."""
    like = _ToyLikelihood()
    keep_a, _, _, t_a = jim_likelihood._time_grid(like, 0.05)
    keep_b, _, _, t_b = jim_likelihood._time_grid(like, 0.05, 0.0)
    assert np.array_equal(keep_a, keep_b)
    assert np.array_equal(t_a, t_b)


def test_narrow_centred_window_finds_the_burst_a_wide_uncentred_one_also_finds():
    """A narrow, correctly-centred marginal must recover what motivated the
    wide window in the first place -- not just be cheaper."""
    import numpyro.distributions as dist

    like = _ToyLikelihood()  # burst at t=+12ms
    log_amp_sigma = 5.0

    def marginal_logl(half, centre):
        model, _, _ = jim_likelihood._build_numpyro_model(
            like, ["z_0"], 1.0, log_amp_sigma, {},
            marginalize_amplitude=True, marginalize_time=True,
            tc_half_width=half, tc_centre=centre,
        )
        logpost = jim_likelihood.build_log_density_fn(model, {})
        z = {"z_0": 0.0}
        return float(logpost(z)) - float(dist.Normal(0.0, 1.0).log_prob(0.0))

    wide_uncentred = marginal_logl(0.025, 0.0)  # historical default, reaches +12ms
    narrow_centred = marginal_logl(0.006, 0.012)  # new: narrow but aimed right
    narrow_uncentred = marginal_logl(0.006, 0.0)  # narrow and NOT aimed: must miss

    # The Occam factor -log(n_t) scales with window width (tighter prior on
    # t_c raises the marginal, independent of whether the burst is inside the
    # window), so raw marginals at different widths are not directly
    # comparable. log(half-width) undoes that to leading order, isolating the
    # part driven by whether the burst was actually found.
    density_wide = wide_uncentred + np.log(0.025)
    density_narrow_centred = narrow_centred + np.log(0.006)
    density_narrow_uncentred = narrow_uncentred + np.log(0.006)

    # centring is what lets the narrow window match the wide one
    assert np.isclose(density_narrow_centred, density_wide, atol=0.1)
    # without centring, the same narrow width misses the burst by a wide margin
    assert density_narrow_uncentred < density_narrow_centred - 1.0


def test_amplitude_time_coefficients_match_direct_likelihood_calls():
    """One inverse FFT must reproduce <h_t|d> at every shift on the grid."""
    like = _ToyLikelihood()
    keep, n_time, df, t_values = jim_likelihood._time_grid(like, 0.05)
    coefficients = jim_likelihood._amplitude_time_coefficients(
        like, {}, keep, n_time, df
    )
    b_fft = sum(np.asarray(b) for b, _ in coefficients)
    c_fft = float(sum(c for _, c in coefficients))

    for idx in (0, len(t_values) // 3, len(t_values) // 2, len(t_values) - 1):
        b_direct, c_direct = jim_likelihood._amplitude_quadratic(
            like, {"t_c": float(t_values[idx])}
        )
        assert np.isclose(b_fft[idx], float(b_direct), rtol=1e-9, atol=1e-9)
        assert np.isclose(c_fft, float(c_direct), rtol=1e-9)


def test_time_marginal_matches_brute_force_double_sum():
    """The joint (A, t) marginal equals an explicit grid integral.

    The brute-force reference below hardcodes the UNIFORM amplitude grid's
    exact formula, so this test only makes sense pinned to that quadrature
    mode -- it is a check that the numpyro model reproduces a fixed reference
    grid to numerical precision, not a check of quadrature accuracy (that is
    tests/test_amplitude_quadrature.py's job, against a brute-force reference
    of its own). Without pinning, this test silently rides whatever
    STARCCATO_AMP_QUAD default is in effect and fails as soon as that default
    is not "uniform" -- which it deliberately is not: see the union mode's
    docstring in jim_likelihood.py for why it replaced uniform as the default.
    """
    import numpyro.distributions as dist

    original_mode = jim_likelihood._AMP_QUAD_MODE
    jim_likelihood._AMP_QUAD_MODE = "uniform"
    try:
        like = _ToyLikelihood()
        half, log_amp_sigma = 0.05, 5.0
        model, _, _ = jim_likelihood._build_numpyro_model(
            like, ["z_0"], 1.0, log_amp_sigma, {},
            marginalize_amplitude=True, marginalize_time=True, tc_half_width=half,
        )
        logpost = jim_likelihood.build_log_density_fn(model, {})
        z = {"z_0": 0.4}
        log_prior = float(dist.Normal(0.0, 1.0).log_prob(z["z_0"]))
        got = float(logpost(z)) - log_prior
    finally:
        jim_likelihood._AMP_QUAD_MODE = original_mode

    keep, n_time, df, t_values = jim_likelihood._time_grid(like, half)
    u_grid, u_log_prior, u_log_du = jim_likelihood._amplitude_grid(log_amp_sigma)
    amp = np.exp(np.asarray(u_grid))
    ll = np.empty((amp.size, t_values.size))
    for j, t in enumerate(t_values):
        b, c = jim_likelihood._amplitude_quadratic(like, {**z, "t_c": float(t)})
        ll[:, j] = amp * float(b) - 0.5 * amp**2 * float(c)
    from scipy.special import logsumexp

    expected = (
        logsumexp(ll + np.asarray(u_log_prior)[:, None])
        + float(u_log_du)
        - np.log(t_values.size)
    )
    assert np.isclose(got, expected, rtol=1e-9, atol=1e-7)


def test_time_marginal_leaves_the_amplitude_only_path_unchanged():
    """Regression: the existing marginalize_amplitude result must not move."""
    import numpyro.distributions as dist
    from scipy.special import logsumexp

    like = _ToyLikelihood()
    log_amp_sigma = 5.0
    model, _, _ = jim_likelihood._build_numpyro_model(
        like, ["z_0"], 1.0, log_amp_sigma, {"t_c": 0.0},
        marginalize_amplitude=True, marginalize_time=False,
    )
    logpost = jim_likelihood.build_log_density_fn(model, {})
    z = {"z_0": 0.4}
    got = float(logpost(z)) - float(dist.Normal(0.0, 1.0).log_prob(z["z_0"]))

    u_grid, u_log_prior, u_log_du = jim_likelihood._amplitude_grid(log_amp_sigma)
    amp = np.exp(np.asarray(u_grid))
    b, c = jim_likelihood._amplitude_quadratic(like, {**z, "t_c": 0.0})
    expected = (
        logsumexp(amp * float(b) - 0.5 * amp**2 * float(c)
                  + np.asarray(u_log_prior))
        + float(u_log_du)
    )
    assert np.isclose(got, expected, rtol=1e-9, atol=1e-7)


def test_time_marginal_recovers_an_offset_burst_that_a_pinned_template_misses():
    """The point of the marginal: a burst 12 ms off the trigger must be found."""
    like = _ToyLikelihood()
    pinned, _ = jim_likelihood._amplitude_quadratic(like, {"t_c": 0.0})
    keep, n_time, df, t_values = jim_likelihood._time_grid(like, 0.05)
    coefficients = jim_likelihood._amplitude_time_coefficients(
        like, {}, keep, n_time, df
    )
    b_t = np.asarray(sum(b for b, _ in coefficients))
    assert b_t.max() > 5.0 * abs(float(pinned))
    assert abs(t_values[int(np.argmax(b_t))] - 0.012) < 2.0 / (n_time * df)


def test_time_marginal_rejects_sampled_sky():
    like = _ToyLikelihood()
    with pytest.raises(ValueError, match="only one"):
        jim_likelihood._build_numpyro_model(
            like, ["z_0"], 1.0, 5.0, {},
            marginalize_amplitude=True, marginalize_time=True, sample_sky=True,
        )
