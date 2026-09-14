"""Frozen local comparison models; no production settings are changed."""

from pathlib import Path
import hashlib
import json
import numpy as np
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import gammaln
from starccato_lvk.analysis import main as am, jim_likelihood as jl
from starccato_lvk.analysis.noise_evidence import band_quantities
from starccato_jax.data import TrainValData
from local_network_detection_check import WORKSPACE, _local_bundles

CASES = {
    "noise_1076": ("local_ppc_v044_mismatch/rn_H1_L1/e1076", "noise"),
    "noise_618": ("local_ppc_v044/rn_H1_L1/e618", "noise"),
    "blip_0": ("local_ppc_tmarg_h1l1/rn_H1_L1/e0", "real_glitch"),
    "blip_968": ("local_ppc_v044/rn_H1_L1/e968", "real_glitch"),
    "ccsn_1076": ("local_ppc_v044_mismatch/rn_H1_L1/e1076", "inj_ccsn"),
    "ccsn_618": ("local_ppc_v044/rn_H1_L1/e618", "inj_ccsn"),
}
TERMS = ["signal", "glitch_h1", "glitch_l1"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup(case, term, linear=None):
    relative, category = CASES[case]
    event = WORKSPACE / relative
    manifest = json.loads((event / "manifest.json").read_text())
    bundles = _local_bundles(event, category)
    prep = am.prepare_multi_detector_data(
        ["H1", "L1"], bundle_paths=bundles, flow=300.0, fmax=800.0
    )
    fixed = {
        **am.DEFAULT_EXTRINSICS,
        **manifest["sky"],
        "trigger_time": prep.trigger_time,
        "gmst": prep.gmst,
        "t_c": 0.0,
        "log_amp": 0.0,
    }
    signal = term == "signal"
    model = (
        linear
        if linear is not None
        else am.resolve_model("ccsne" if signal else "blip_o3_pca8")
    )
    wf = (am.StarccatoJimWaveform if signal else am.StarccatoGlitchWaveform)(
        model=model, sample_rate=4096.0, window=prep.window, strain_scale=1e-21
    )
    host = next(d for d in prep.detectors if d.name == manifest["glitch_det"])
    centre = (
        -float(
            host.delay_from_geocenter(fixed["ra"], fixed["dec"], fixed["gmst"])
        )
        if signal
        else 0.0
    )
    detectors = (
        prep.detectors
        if signal
        else [
            am._clone_no_response_detector(
                next(d for d in prep.detectors if d.name == term[-2:].upper())
            )
        ]
    )
    like = am.build_transient_likelihood(
        detectors,
        wf,
        trigger_time=prep.trigger_time,
        duration=prep.duration,
        post_trigger_duration=prep.post_trigger_duration,
    )
    kwargs = dict(
        noise_scale_marginal=True,
        marginalize_amplitude=True,
        sample_time=True,
        sample_polarization=signal,
        tc_half_width=0.01,
        tc_centre=centre,
    )
    provenance = {
        "case": case,
        "category": category,
        "manifest": str(event / "manifest.json"),
        "manifest_sha256": sha(event / "manifest.json"),
        "bundles": {str(p): sha(p) for p in bundles.values()},
        "reported_snr": manifest.get("snr", {}).get(category),
        "noise_data_quality": manifest.get("noise_data_quality"),
        "centre": centre,
        "waveform_model": (
            linear.metadata
            if linear is not None
            else {
                "path": str(Path(model.model_dir) / "model.h5"),
                "sha256": sha(Path(model.model_dir) / "model.h5"),
            }
        ),
    }
    return like, wf, fixed, kwargs, provenance


def vae_model(like, wf, fixed, kwargs):
    model, _, _ = jl._build_numpyro_model(
        like,
        wf.latent_names,
        1.0,
        5.0,
        fixed,
        continuous_oversample=32,
        **kwargs,
    )
    names = (
        list(wf.latent_names)
        + ["t_c"]
        + (["psi"] if kwargs["sample_polarization"] else [])
    )
    # Map standardized coordinates to sample sites. Uniform coordinates live in [0,1].
    loc = np.array(
        [0.0] * len(wf.latent_names)
        + [kwargs["tc_centre"] - 0.01]
        + ([0.0] if kwargs["sample_polarization"] else [])
    )
    scale = np.array(
        [1.0] * len(wf.latent_names)
        + [0.02]
        + ([np.pi] if kwargs["sample_polarization"] else [])
    )
    uniform = np.array(
        [False] * len(wf.latent_names)
        + [True]
        + ([True] if kwargs["sample_polarization"] else [])
    )
    return model, names, loc, scale, uniform


class LinearSurrogate:
    """Training-only PCA with empirical Gaussian coefficient prior, no row renormalization."""

    def __init__(self, family, rank=8):
        source = (
            "ccsne"
            if family == "ccsne"
            else str(WORKSPACE / "blip_train_o3a/blip_o3a_real.npz")
        )
        data = TrainValData.load(source=source, seed=0)
        train = np.asarray(data.train, dtype=float)
        self.mean = train.mean(axis=0)
        _, s, v = np.linalg.svd(train - self.mean, full_matrices=False)
        self.basis = v[:rank].T * (s[:rank] / np.sqrt(len(train) - 1))
        self.latent_dim = rank
        val = np.asarray(data.val, dtype=float)
        rec = self.mean + (val - self.mean) @ v[:rank].T @ v[:rank]
        self.metadata = {
            "family": family,
            "rank": rank,
            "source": source,
            "training_shape": list(train.shape),
            "training_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
            "validation_mse": float(np.mean((val - rec) ** 2)),
            "variance_fraction": float(np.sum(s[:rank] ** 2) / np.sum(s**2)),
            "prior": "empirical Gaussian PCA coefficients; no per-waveform RMS normalization",
        }

    def generate(self, z=None, rng=None, n=1):
        if z is None:
            z = jax.random.normal(
                rng if rng is not None else jax.random.PRNGKey(0),
                (n, self.latent_dim),
            )
        return jnp.asarray(self.mean) + jnp.asarray(z) @ jnp.asarray(
            self.basis.T
        )


def gaussian_coefficient_integral(b, c):
    """Integrate exp(b0-c00/2 + z*(b1-c10)-z*C11*z/2) under N(0,I)."""
    k = jnp.eye(c.shape[0] - 1) + c[1:, 1:]
    v = b[1:] - c[1:, 0]
    chol = jnp.linalg.cholesky(k)
    solved = jax.scipy.linalg.solve_triangular(chol, v, lower=True)
    return (
        b[0]
        - 0.5 * c[0, 0]
        + 0.5 * jnp.dot(solved, solved)
        - jnp.sum(jnp.log(jnp.diag(chol)))
    )


def linear_model(like, wf, fixed, kwargs, *, polarity_mixture=False):
    """Analytic coefficients conditional on amplitude, time, psi, and PSD scales.

    Noise-relative evidence is E_{eta|d,H_N}[Z_H(eta)/Z_N(eta)].
    The log-eta reference Normal is exactly corrected to this inverse-gamma
    density. This preserves the original IG(100,99) noise-scale prior.
    """
    fixed = {**fixed, "gmst": like.gmst, "trigger_time": like.trigger_time}
    signal = kwargs["sample_polarization"]
    freq = np.asarray(like.frequencies)
    df = float(freq[1] - freq[0])
    n = 2 * (len(freq) - 1)
    oversample = 32
    core = np.column_stack([wf.model.mean, wf.model.basis]) * wf.strain_scale
    padded = np.zeros((n, core.shape[1]))
    start = (n - len(core)) // 2
    padded[start : start + len(core)] = core
    if wf._window_jnp is not None:
        padded *= np.asarray(wf._window_jnp)[:, None]
    h = np.fft.rfft(padded, axis=0) * wf.dt
    tables = []
    grams = []
    antenna = []
    shapes = []
    rates = []
    grid_dt = wf.dt / oversample
    first_index = int(np.floor((kwargs["tc_centre"] - 0.01) / grid_dt)) - 2
    last_index = int(np.ceil((kwargs["tc_centre"] + 0.01) / grid_dt)) + 3
    table_indices = np.arange(first_index, last_index + 1)
    for det in like.detectors:
        psd = np.asarray(det.sliced_psd)
        data = np.asarray(det.sliced_fd_data)
        inv = np.where(np.isfinite(psd), 1 / psd, 0.0)
        if signal:
            # Subtract large GPS numbers before adding a small delay.
            delay = float(
                det.delay_from_geocenter(
                    fixed["ra"], fixed["dec"], fixed["gmst"]
                )
            ) + (float(fixed["trigger_time"]) - float(det.epoch))
            antenna.append(
                [
                    float(
                        det.antenna_pattern(
                            fixed["ra"], fixed["dec"], psi, fixed["gmst"]
                        )["p"]
                    )
                    for psi in [0.0, np.pi / 4]
                ]
            )
        else:
            delay = 0.0
            antenna.append([1.0, 0.0])
        spec = np.conj(h) * (
            (data * inv * np.exp(2j * np.pi * freq * delay))[:, None]
        )
        table = (
            2
            * (n * oversample)
            * df
            * np.fft.irfft(spec, n=n * oversample, axis=0)
        )
        tables.append(jnp.asarray(table[table_indices % len(table)]))
        grams.append(
            jnp.asarray(4 * df * np.real(np.conj(h).T @ (inv[:, None] * h)))
        )
        q = band_quantities(det)
        shapes.append(q.n_bins + 100.0)
        rates.append(q.dd / 2 + 99.0)
    shapes = jnp.asarray(shapes)
    rates = jnp.asarray(rates)
    eta_loc = np.log(np.asarray(rates / shapes))
    antenna = jnp.asarray(antenna)
    names = (
        ["log_amp", "t_c"]
        + (["psi"] if signal else [])
        + [f"log_eta_{i}" for i in range(len(tables))]
    )
    loc = np.r_[
        0.0, kwargs["tc_centre"] - 0.01, ([0.0] if signal else []), eta_loc
    ]
    scale = np.r_[5.0, 0.02, ([np.pi] if signal else []), [0.5] * len(tables)]
    uniform = np.array(
        [False, True] + ([True] if signal else []) + [False] * len(tables)
    )
    dt = wf.dt / oversample

    def coefficients(t, psi):
        position = t / dt
        integer = jnp.floor(position).astype(jnp.int32)
        f = position - integer
        i = integer - first_index
        coeff = []
        for table in tables:
            coeff.append(
                -f * (f - 1) * (f - 2) / 6 * table[(i - 1) % len(table)]
                + (f + 1) * (f - 1) * (f - 2) / 2 * table[i % len(table)]
                - (f + 1) * f * (f - 2) / 2 * table[(i + 1) % len(table)]
                + (f + 1) * f * (f - 1) / 6 * table[(i + 2) % len(table)]
            )
        a = (
            antenna[:, 0] * jnp.cos(2 * psi) + antenna[:, 1] * jnp.sin(2 * psi)
            if signal
            else jnp.ones(len(tables))
        )
        return (
            jnp.stack(coeff) * a[:, None],
            jnp.stack(grams) * a[:, None, None] ** 2,
        )

    def direct_coefficients(t, psi):
        params = {**fixed, "t_c": t, "psi": psi}
        bs, cs = [], []
        for det, band in zip(like.detectors, like.bands):
            hs = jnp.stack(
                [
                    band.response(
                        det,
                        {
                            "p": jnp.asarray(h[:, i]),
                            "c": jnp.zeros(h.shape[0], dtype=jnp.complex128),
                        },
                        params,
                    )
                    for i in range(h.shape[1])
                ],
                axis=1,
            )
            bs.append(
                4 * df * jnp.real(jnp.conj(hs).T @ (band.fd_data / band.psd))
            )
            cs.append(
                4 * df * jnp.real(jnp.conj(hs).T @ (hs / band.psd[:, None]))
            )
        return jnp.stack(bs), jnp.stack(cs)

    def factor(s, projector=coefficients):
        b, c = projector(s["t_c"], s.get("psi", 0.0))
        logeta = jnp.array([s[f"log_eta_{i}"] for i in range(len(tables))])
        amp = jnp.exp(s["log_amp"])
        inveta = jnp.exp(-logeta)
        b = jnp.sum(b * (amp * inveta)[:, None], axis=0)
        c = jnp.sum(c * (amp**2 * inveta)[:, None, None], axis=0)
        log_noise_eta = jnp.sum(
            shapes * jnp.log(rates)
            - gammaln(shapes)
            - shapes * logeta
            - rates * inveta
        )
        log_reference = jnp.sum(
            dist.Normal(jnp.asarray(eta_loc), 0.5).log_prob(logeta)
        )
        integral = gaussian_coefficient_integral(b, c)
        if polarity_mixture:
            # Detector-local CCSN shapes have no antenna factor to supply the
            # sign. Integrate a normalized, equal prior on the two polarities.
            integral = jnp.logaddexp(
                integral, gaussian_coefficient_integral(-b, c)
            ) - jnp.log(2.0)
        return integral + log_noise_eta - log_reference

    def model():
        s = {}
        for name, l, sc, u in zip(names, loc, scale, uniform):
            s[name] = numpyro.sample(
                name, dist.Uniform(l, l + sc) if u else dist.Normal(l, sc)
            )
        numpyro.factor("likelihood", factor(s))

    model.projection_error = lambda s: factor(s) - factor(
        s, direct_coefficients
    )
    return model, names, loc, scale, uniform, coefficients
