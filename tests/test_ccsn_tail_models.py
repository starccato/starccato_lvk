"""Tail ablation changes the prior, not the injections or waveform scale."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studies'))
import ccsn_tail_models as tm


def test_early_gate_and_independent_tail_covariance(monkeypatch):
    rng = np.random.default_rng(301)
    train = rng.normal(size=(40, 512))
    monkeypatch.setattr(tm.TrainValData, 'load', lambda **kw: SimpleNamespace(train=train))
    gate = tm.early_gate()
    time_ms = (np.arange(512) - 256) / 4096 * 1000
    np.testing.assert_array_equal(gate[time_ms <= 10], 1)
    np.testing.assert_array_equal(gate[time_ms >= 15], 0)
    assert np.all(np.diff(gate) <= 0)
    early, split = tm.TailSurrogate('early'), tm.TailSurrogate('split')
    np.testing.assert_allclose(early.mean, (train * gate).mean(axis=0))
    np.testing.assert_allclose(early.basis[time_ms >= 15], 0, atol=1e-12)
    np.testing.assert_allclose(split.mean, train.mean(axis=0))
    # Independent Gaussian early and late coefficients imply zero covariance
    # between fully early and fully late samples (outside the blend region).
    covariance = split.basis @ split.basis.T
    np.testing.assert_allclose(covariance[np.ix_(time_ms <= 10, time_ms >= 15)], 0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(split.generate(np.zeros((1, 8))))[0], split.mean, atol=1e-7)
