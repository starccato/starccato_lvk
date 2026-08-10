"""The adaptive log_amp mesh must agree with the historical uniform grid.

The uniform 4096-node grid is the reference the production campaign was run
with, so the adaptive mesh has to reproduce it wherever the uniform grid is
itself trustworthy -- which is NOT everywhere: the uniform grid under-resolves
the likelihood peak at high SNR (measured error 1.2e-2 nats at rho = 180 and
2.9 nats at rho = 1000 against a 4e6-node reference). These tests therefore
compare the two against a brute-force reference rather than against each other
alone, so a disagreement is attributed to the right side.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from starccato_lvk.analysis import jim_likelihood as jl

SIGMA = 5.0


def _reference(b_t, c, n=400_000):
    """Brute-force uniform quadrature, dense enough to be exact for our tol."""
    lo, hi = -jl._AMP_GRID_HALF_WIDTH_SIGMAS * SIGMA, jl._AMP_GRID_HALF_WIDTH_SIGMAS * SIGMA
    u = np.linspace(lo, hi, n)
    amp = np.exp(u)[:, None]
    ll = amp * np.asarray(b_t)[None, :] - 0.5 * amp**2 * c
    log_prior = -0.5 * (u / SIGMA) ** 2 - np.log(SIGMA * np.sqrt(2 * np.pi))
    return float(
        logsumexp(jnp.asarray(ll + log_prior[:, None])) + np.log(u[1] - u[0])
    )


def _uniform(b_t, c):
    u, log_prior, log_du = jl._amplitude_grid(SIGMA)
    amp = jnp.exp(u)[:, None]
    ll = amp * jnp.asarray(b_t)[None, :] - 0.5 * amp**2 * c
    return float(logsumexp(ll + log_prior[:, None]) + log_du)


def _union(b_t, c):
    u, log_w = jl._amplitude_union_nodes(jnp.asarray(b_t), c, SIGMA)
    amp = jnp.exp(u)
    ll = amp * jnp.asarray(b_t)[None, :] - 0.5 * amp**2 * c
    log_prior = jnp.asarray(
        -0.5 * (u / SIGMA) ** 2 - np.log(SIGMA * np.sqrt(2 * np.pi))
    )
    return float(logsumexp(ll + log_prior + log_w))


# rho = b / sqrt(c); c = 1 so b is the SNR. Spans the campaign's real range:
# noise-class events sit near rho ~ 0-5 and real glitches reach rho ~ 180.
@pytest.mark.parametrize("rho", [0.1, 1.0, 2.1, 4.0, 6.0, 10.0, 20.0, 50.0])
def test_union_matches_reference_where_uniform_is_valid(rho):
    b_t = np.full(4, rho)
    ref = _reference(b_t, 1.0)
    assert abs(_union(b_t, 1.0) - ref) < 1e-3
    # the uniform grid is trustworthy in this regime, so the two must agree
    assert abs(_union(b_t, 1.0) - _uniform(b_t, 1.0)) < 1e-3


@pytest.mark.parametrize("rho", [180.0, 400.0, 1000.0])
def test_union_beats_uniform_at_high_snr(rho):
    """Where they disagree, the adaptive mesh is the accurate one."""
    b_t = np.full(4, rho)
    ref = _reference(b_t, 1.0)
    err_union = abs(_union(b_t, 1.0) - ref)
    err_uniform = abs(_uniform(b_t, 1.0) - ref)
    assert err_union < 1e-3
    assert err_union < err_uniform


@pytest.mark.parametrize("b", [-0.5, -3.0, -50.0])
def test_negative_b_keeps_the_amplitude_plateau(b):
    """b <= 0 has no positive-A peak; the A -> 0 prior plateau carries the
    integral and must not be truncated by the local window."""
    b_t = np.full(4, b)
    assert abs(_union(b_t, 1.0) - _reference(b_t, 1.0)) < 1e-3


def test_per_time_node_peaks_are_tracked_independently():
    """b varies across the time grid, so each node needs its own local mesh."""
    b_t = np.array([0.0, 5.0, 180.0, -20.0, 40.0])
    ref = _reference(b_t, 1.0)
    assert abs(_union(b_t, 1.0) - ref) < 1e-3


def test_union_mesh_is_smaller_than_the_uniform_grid():
    u, _ = jl._amplitude_union_nodes(jnp.asarray(np.full(7, 25.0)), 1.0, SIGMA)
    assert u.shape[0] == jl._AMP_COARSE_NODES + jl._AMP_LOCAL_NODES
    assert u.shape[0] < jl._AMP_GRID_POINTS / 4
    assert u.shape[1] == 7


def test_mesh_is_sorted_so_trapezoid_weights_are_positive():
    b_t = np.array([1.0, 180.0, -3.0])
    u, log_w = jl._amplitude_union_nodes(jnp.asarray(b_t), 1.0, SIGMA)
    assert bool(jnp.all(jnp.diff(u, axis=0) >= 0.0))
    assert bool(jnp.all(jnp.isfinite(log_w)))


def test_mesh_is_detached_from_the_parameters():
    """Node positions must not carry gradient.

    The mesh is placed from ``b``, so without stop_gradient the log-density
    picks up mesh-motion terms routed through ``sort``/``clip``. Those kinks
    were measured at ~400x the uniform grid's median gradient roughness, which
    is what provokes NUTS divergences and step-size collapse. Detaching brings
    the peak roughness back to the uniform grid's own level.
    """
    import jax

    def mesh_sum(scale):
        u, log_w = jl._amplitude_union_nodes(
            jnp.asarray([1.0, 0.3, -0.2]) * scale, 1.0, SIGMA
        )
        return jnp.sum(u) + jnp.sum(log_w)

    assert float(jax.grad(mesh_sum)(3.0)) == 0.0
