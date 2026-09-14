import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studies'))
from weighted_surrogate_models import weighted_pca


def test_weighted_pca_covariance_and_quadratic_optimum():
    rng = np.random.default_rng(448)
    train = rng.normal(size=(300, 8)) @ rng.normal(size=(8, 8))
    metric = np.diag(np.geomspace(.01, 100, 8))
    mean, full = weighted_pca(train, metric, 8)
    np.testing.assert_allclose(full @ full.T, np.cov(train.T), atol=1e-10)
    _, basis = weighted_pca(train, metric, 3)
    chol = np.linalg.cholesky(metric)
    whitened = (train - mean) @ chol
    projected = basis.T @ chol
    fit = whitened @ np.linalg.pinv(projected) @ projected
    singular = np.linalg.svd(whitened, compute_uv=False)
    np.testing.assert_allclose(np.sum((whitened - fit)**2), np.sum(singular[3:]**2), rtol=1e-10)
