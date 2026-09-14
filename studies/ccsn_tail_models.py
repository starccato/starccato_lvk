"""Training-only Gaussian surrogates for a controlled post-bounce ablation."""
import hashlib
import numpy as np
import jax.numpy as jnp
from starccato_jax.data import TrainValData
from evidence_comparison_models import LinearSurrogate


def early_gate(n=512):
    # Stored alignment centre; do not relocate each waveform's later maximum.
    milliseconds = (np.arange(n) - n // 2) / 4096 * 1000
    gate = np.ones(n)
    transition = (milliseconds > 10) & (milliseconds < 15)
    gate[milliseconds >= 15] = 0
    gate[transition] = .5 * (1 + np.cos(np.pi * (milliseconds[transition] - 10) / 5))
    return gate


def components(x, rank):
    mean = x.mean(axis=0)
    _, singular, vectors = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vectors[:rank].T * (singular[:rank] / np.sqrt(len(x) - 1))


class TailSurrogate(LinearSurrogate):
    def __init__(self, variant):
        if variant == 'full':
            super().__init__('ccsne')
            return
        x = np.asarray(TrainValData.load(source='ccsne', seed=0).train, dtype=float)
        gate = early_gate(x.shape[1])
        if variant == 'early':
            self.mean, self.basis = components(x * gate, 8)
        elif variant == 'split':
            early_mean, early_basis = components(x * gate, 4)
            late_mean, late_basis = components(x * (1 - gate), 4)
            self.mean = early_mean + late_mean
            self.basis = np.column_stack([early_basis, late_basis])
        else:
            raise ValueError(variant)
        self.latent_dim = self.basis.shape[1]
        self.metadata = {'family': 'ccsne', 'variant': variant, 'rank': self.latent_dim,
                         'training_sha256': hashlib.sha256(x.tobytes()).hexdigest(),
                         'model_sha256': hashlib.sha256(self.mean.tobytes() + self.basis.tobytes()).hexdigest(),
                         'early_gate': 'unchanged through +10ms from stored centre; cosine to zero at +15ms',
                         'prior': 'Gaussian coefficients from unrenormalized gated training rows; split has independent early4/late4 coefficients, shared across detectors'}
