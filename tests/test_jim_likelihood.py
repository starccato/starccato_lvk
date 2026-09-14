from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from starccato_lvk.analysis import jim_likelihood
from starccato_lvk.jimgw.core.single_event.likelihood import _analysis_band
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
    """Only the NUTS entry point still has chains to require.

    run_bcr_posteriors integrates by nested sampling, which has no chains.
    """
    with pytest.raises(ValueError, match="at least two chains"):
        analysis_main.run_starccato_analysis(
            ["L1"], str(tmp_path), num_chains=1
        )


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
        self.bands = [_analysis_band(det) for det in self.detectors]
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


def test_time_marginal_leaves_the_amplitude_only_path_unchanged(monkeypatch):
    """The legacy uniform-grid option reproduces its original integral."""
    monkeypatch.setattr(jim_likelihood, "_AMP_QUAD_MODE", "uniform")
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


class _StubDetector:
    """Minimal detector: a frequency-independent response and a time shift."""

    name = "T1"

    def __init__(self, frequencies, fd_data, psd):
        self.sliced_frequencies = frequencies
        self.sliced_fd_data = fd_data
        self.sliced_psd = psd

    def fd_response(self, frequency, h_sky, params):
        projected = 0.7 * h_sky["p"] + 0.3 * h_sky["c"]
        return projected * jnp.exp(-2j * jnp.pi * frequency * params["t_c"])


def test_compact_projection_matches_the_frequency_domain_sum():
    """The compact form is an exact rearrangement, not an approximation.

    Checked against an explicit band sum in float64 rather than against the
    other FFT path, so a shared convention error cannot hide.
    """
    rng = np.random.default_rng(7)
    n_time, core_length, dt = 256, 32, 1.0 / 256
    n_freq = n_time // 2 + 1
    df = 1.0 / (n_time * dt)
    freqs = np.arange(n_freq) * df

    psd = np.full(n_freq, np.inf)
    band = (freqs >= 20.0) & (freqs <= 90.0)
    psd[band] = np.abs(rng.normal(size=band.sum())) + 0.5
    data = rng.normal(size=n_time)
    fd_data = np.fft.rfft(data) * dt

    core = rng.normal(size=core_length)
    core_start = (n_time - core_length) // 2
    padded = np.zeros(n_time)
    padded[core_start : core_start + core_length] = core
    fd_template = np.fft.rfft(padded) * dt

    antenna, delay = 0.37, 0.0031
    lags = np.array([0, 3, -5, 11])
    projection = jim_likelihood.CompactProjection(
        frequencies=freqs, fd_data=fd_data, psd=psd, n_time=n_time,
        core_start=core_start, core_length=core_length, lags=lags,
        antenna=antenna, delay=delay, dt=dt,
    )
    b, c = projection.coefficients(jnp.asarray(core))

    projected = antenna * fd_template * np.exp(-2j * np.pi * freqs * delay)
    for index, lag in enumerate(lags):
        expected = 4.0 * df * np.real(
            np.sum(
                np.conj(projected[band]) * fd_data[band] / psd[band]
                * np.exp(2j * np.pi * freqs[band] * lag * dt)
            )
        )
        assert float(b[index]) == pytest.approx(expected, rel=1e-10)

    expected_c = 4.0 * df * np.sum(np.abs(projected[band]) ** 2 / psd[band])
    assert float(c) == pytest.approx(expected_c, rel=1e-10)


def test_compact_projections_decline_when_their_preconditions_fail():
    """It must fall back rather than silently use a delay it cannot know."""
    class _Waveform:
        original_num_samples = 32
        num_samples = 256
        dt = 1.0 / 256
        _window_jnp = None

    like = _ToyLikelihood()
    waveform = _Waveform()

    # a responding detector with no fixed sky in params
    assert jim_likelihood._compact_projections(
        like, {"trigger_time": 0.0, "gmst": 0.0}, np.array([0]),
        waveform.num_samples, waveform
    ) is None

    # a template that fills the segment leaves nothing compact to exploit
    class _Full(_Waveform):
        original_num_samples = 999
    assert jim_likelihood._compact_projections(
        like, {}, np.array([0]), 256, _Full()
    ) is None


@pytest.mark.parametrize("psi", [0.0, 0.13, 0.7, 1.8, np.pi])
def test_polarization_rotation_matches_real_detector_response(psi):
    from starccato_lvk.jimgw.core.single_event.detector import get_H1, get_L1
    for detector in (get_H1(), get_L1()):
        f0 = detector.antenna_pattern(1.2, -.4, 0., 2.)["p"]
        f45 = detector.antenna_pattern(1.2, -.4, np.pi / 4, 2.)["p"]
        expected = detector.antenna_pattern(1.2, -.4, psi, 2.)["p"]
        assert float(f0 * np.cos(2*psi) + f45 * np.sin(2*psi)) == pytest.approx(float(expected), abs=1e-12)


def test_sampled_polarization_compact_path_matches_direct_frequency_sum():
    from types import SimpleNamespace
    n, dt = 256, 1 / 256
    frequencies = jnp.arange(n // 2 + 1)
    rng = np.random.default_rng(14)
    class Waveform:
        original_num_samples = 32
        num_samples = n
        _window_jnp = None
        def __init__(self):
            self.dt = dt
            self.core = jnp.asarray(rng.normal(size=32))
        def core_waveform(self, params):
            return self.core * jnp.exp(params.get("log_amp", 0.))
        def __call__(self, freqs, params):
            h = jnp.fft.rfft(jnp.pad(self.core_waveform(params), (112, 112))) * dt
            return {"p": h, "c": jnp.zeros_like(h)}
    class Detector(_ToyDetector):
        epoch = 0.
        def antenna_pattern(self, ra, dec, psi, gmst):
            return {"p": .31*jnp.cos(2*psi) - .48*jnp.sin(2*psi)}
        def delay_from_geocenter(self, ra, dec, gmst):
            return .0037
        def fd_response(self, freqs, h_sky, params):
            return self.antenna_pattern(0, 0, params["psi"], 0)["p"] * h_sky["p"] * jnp.exp(-2j*jnp.pi*freqs*(params["t_c"]+.0037))
    psd = jnp.where((frequencies >= 20) & (frequencies <= 100), 1., jnp.inf)
    det = Detector(frequencies, psd, jnp.asarray(np.fft.rfft(rng.normal(size=n))*dt))
    like = SimpleNamespace(detectors=[det], bands=[_analysis_band(det)], waveform=Waveform(), frequencies=frequencies, trigger_time=0., gmst=0.)
    fixed = {"ra": 0., "dec": 0., "psi": .4, "gmst": 0., "trigger_time": 0.}
    keep = np.array([0, 1, 254, 255])
    fn = jim_likelihood._coefficient_fn(like, fixed, keep, n, 1., False, True)
    for psi in [0., .3, .7854, 2., np.pi]:
        params = {**fixed, "psi": psi}
        got = fn(params)[0]
        expected = jim_likelihood._amplitude_time_coefficients(like, params, keep, n, 1.)[0]
        np.testing.assert_allclose(got[0], expected[0], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(got[1], expected[1], rtol=1e-11, atol=1e-12)


def test_known_sky_polarization_is_sampled_under_normalized_uniform_prior():
    import numpyro
    like = _ToyLikelihood()
    model, _, _ = jim_likelihood._build_numpyro_model(
        like, ["z_0"], 1., 5., {"psi": .7},
        sample_polarization=True, marginalize_amplitude=True,
        marginalize_time=True, tc_half_width=.05,
    )
    trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 19)).get_trace()
    assert trace["psi"]["type"] == "sample"
    assert float(trace["psi"]["fn"].low) == 0.
    assert float(trace["psi"]["fn"].high) == pytest.approx(np.pi)
    assert float(trace["psi"]["fn"].log_prob(.2)) == pytest.approx(-np.log(np.pi))
    assert "u_sky" not in trace
    assert "t_c" not in trace


def test_continuous_time_uses_same_centered_uniform_prior():
    import numpyro
    like = _ToyLikelihood()
    model, _, _ = jim_likelihood._build_numpyro_model(
        like, ["z_0"], 1., 5., {}, sample_time=True,
        marginalize_amplitude=True, tc_half_width=.01, tc_centre=-.007,
    )
    trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 2)).get_trace()
    prior = trace["t_c"]["fn"]
    assert float(prior.low) == pytest.approx(-.017)
    assert float(prior.high) == pytest.approx(.003)
    assert float(prior.log_prob(-.007)) == pytest.approx(-np.log(.02))


def test_detector_local_glitch_has_continuous_time_shift():
    from types import SimpleNamespace
    detector = analysis_main._clone_no_response_detector(SimpleNamespace())
    f = jnp.asarray([300., 500., 800.])
    h = jnp.asarray([1.+2j, 2.-1j, 3.+1j])
    tc = .000031
    got = detector.fd_response(f, {"p": h}, {"t_c": tc})
    np.testing.assert_allclose(got, h * np.exp(-2j*np.pi*np.asarray(f)*tc), rtol=1e-12)
    np.testing.assert_array_equal(detector.fd_response(f, {"p": h}, {}), h)


def test_time_cannot_be_integrated_twice():
    with pytest.raises(ValueError, match="sample_time"):
        jim_likelihood._build_numpyro_model(
            _ToyLikelihood(), ["z_0"], 1., 5., {}, sample_time=True,
            marginalize_time=True, marginalize_amplitude=True,
        )


def test_continuous_time_integrand_matches_grid_at_its_nodes():
    """The two time treatments integrate the same likelihood and priors."""
    from scipy.special import logsumexp
    like = _ToyLikelihood()
    half = .05
    fixed = {"t_c": 0.}
    grid, _, _ = jim_likelihood._build_numpyro_model(
        like, ["z_0"], 1., 5., fixed,
        marginalize_amplitude=True, marginalize_time=True, tc_half_width=half,
    )
    continuous, _, _ = jim_likelihood._build_numpyro_model(
        like, ["z_0"], 1., 5., fixed,
        marginalize_amplitude=True, sample_time=True, tc_half_width=half,
    )
    _, _, _, times = jim_likelihood._time_grid(like, half)
    log_grid = jim_likelihood.build_log_density_fn(grid, {})
    log_continuous = jim_likelihood.build_log_density_fn(continuous, {})
    values = jax.vmap(lambda t: log_continuous({"z_0": .4, "t_c": t}))(jnp.asarray(times))
    # Remove the continuous density's time-prior factor before taking the
    # discrete uniform average used by the legacy grid.
    got = logsumexp(np.asarray(values) + np.log(2*half)) - np.log(len(times))
    assert got == pytest.approx(float(log_grid({"z_0": .4})), abs=1e-7)


@pytest.mark.parametrize("tc", [0., .012, .012031])
def test_direct_amplitude_coefficients_match_likelihood_at_continuous_time(tc):
    like = _ToyLikelihood()
    coefficients = jim_likelihood._direct_amplitude_coefficients(like, {"t_c": tc})
    b = sum(float(term[0]) for term in coefficients)
    c = sum(float(term[1]) for term in coefficients)
    for amplitude in [.01, .4, 1., 7.]:
        reference = float(like.evaluate({"t_c": tc, "log_amp": np.log(amplitude)}, None))
        assert amplitude*b - .5*amplitude**2*c == pytest.approx(reference, rel=1e-10, abs=1e-7)


@pytest.mark.parametrize("time", [-.009713, -.000031, 0., .000031, .009827])
def test_continuous_compact_projection_matches_fractional_fourier_shift(time):
    rng = np.random.default_rng(72)
    n, length, dt = 256, 32, 1/256
    freq = np.fft.rfftfreq(n, dt)
    psd = np.where((freq >= 20) & (freq <= 100), 1., np.inf)
    data = np.fft.rfft(rng.normal(size=n))*dt
    core = rng.normal(size=length)
    h = np.fft.rfft(np.pad(core, (112, 112)))*dt
    projection = jim_likelihood.CompactProjection(
        frequencies=freq, fd_data=data, psd=psd, n_time=n,
        core_start=112, core_length=length, lags=np.array([0]),
        antenna=.37, delay=.0031, dt=dt, continuous_oversample=32,
    )
    b, c = projection.continuous_coefficients(jnp.asarray(core), time)
    shifted = .37*h*np.exp(-2j*np.pi*freq*(.0031+time))
    expected_b = 4*np.real(np.sum(np.conj(shifted)*data/psd))
    expected_c = 4*np.sum(np.abs(shifted)**2/psd)
    assert float(b) == pytest.approx(expected_b, abs=1e-8)
    assert float(c) == pytest.approx(expected_c, rel=1e-12)
