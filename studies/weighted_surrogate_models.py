"""Study-only quadratic waveform metrics and matched Gaussian PCA priors."""
import hashlib
import numpy as np
import jax
import jax.numpy as jnp


def array_hash(x):
    a = np.ascontiguousarray(x)
    return hashlib.sha256(str((a.shape, a.dtype)).encode() + a.tobytes()).hexdigest()


def weighted_pca(train, metric, rank):
    """Minimize quadratic reconstruction error; retain empirical latent scales."""
    chol = np.linalg.cholesky(metric)
    mean = train.mean(axis=0)
    _, singular, vt = np.linalg.svd((train - mean) @ chol, full_matrices=False)
    directions = np.linalg.solve(chol.T, vt[:rank].T)
    basis = directions * (singular[:rank] / np.sqrt(len(train) - 1))
    return mean, basis


class WeightedLinear:
    def __init__(self, path):
        with np.load(path) as a:
            self.mean, self.basis = a['mean'], a['basis']
        self.latent_dim = self.basis.shape[1]
        self.metadata = {'family': 'ccsne', 'path': str(path),
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'prior': 'Gaussian coefficients fitted to development-training rows; weighted PCA; no row renormalization'}

    def generate(self, z=None, rng=None, n=1):
        if z is None:
            z = jax.random.normal(jax.random.PRNGKey(0) if rng is None else rng, (n, self.latent_dim))
        return jnp.asarray(self.mean) + jnp.asarray(z) @ jnp.asarray(self.basis.T)
