from types import SimpleNamespace

import jax
import numpy as np
import pytest

from starccato_lvk.analysis import jim_likelihood as jl


@pytest.mark.parametrize(
    "reason,valid",
    [(4, True), (5, True), (1, False), (8, False), (128, False), (0, False)],
)
def test_only_evidence_termination_is_success(reason, valid):
    result = SimpleNamespace(
        termination_reason=reason, log_Z_mean=2.0, log_Z_uncert=0.2
    )
    assert jl._nested_diagnostics(result, dlogz=0.1)["converged"] is valid


@pytest.mark.parametrize(
    "logz,error", [(np.nan, 0.2), (2.0, np.nan), (2.0, -1.0)]
)
def test_nonfinite_or_invalid_evidence_is_rejected(logz, error):
    result = SimpleNamespace(
        termination_reason=4, log_Z_mean=logz, log_Z_uncert=error
    )
    assert not jl._nested_diagnostics(result, dlogz=0.1)["converged"]


def test_sample_budget_is_forwarded_and_cannot_succeed(monkeypatch):
    captured = {}

    class Sampler:
        def __init__(self, model, **kwargs):
            captured.update(kwargs)
            self._results = SimpleNamespace(
                termination_reason=1, log_Z_mean=2.0, log_Z_uncert=0.2
            )

        def run(self, key):
            pass

        def get_weighted_samples(self):
            pytest.fail(
                "Incomplete integration must fail before posterior extraction"
            )

    monkeypatch.setattr(jl, "NestedSampler", Sampler)
    monkeypatch.setattr(
        jl, "_build_numpyro_model", lambda *a, **k: (None, None, None)
    )
    with pytest.raises(jl.NestedConvergenceError) as exc:
        jl.run_nested_sampling(
            None,
            latent_names=["z"],
            fixed_params={},
            rng_key=jax.random.PRNGKey(0),
            num_live_points=10,
            max_samples=300,
            dlogz=0.05,
        )
    assert captured["constructor_kwargs"]["max_samples"] == 300
    assert captured["termination_kwargs"] == {
        "dlogZ": 0.05,
        "max_samples": 300,
    }
    assert exc.value.diagnostics["sample_budget_reached"]
