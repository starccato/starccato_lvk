"""Compare continuous compact interpolation against direct Fourier evaluation.

This is a likelihood-integral check, not a new evidence calculation. Older
posterior samples select challenging points; no posterior correctness is assumed.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import logsumexp
from local_network_detection_check import WORKSPACE, _local_bundles
from starccato_lvk.analysis import main as am
from starccato_lvk.analysis import jim_likelihood as jl
from starccato_lvk.analysis.noise_evidence import band_quantities


def main():
    rows = []
    cases = [
        ("ccsne_e618", "local_ppc_v044/rn_H1_L1/e618", "inj_ccsn", "signal"),
        (
            "real_blip_e0",
            "local_ppc_tmarg_h1l1/rn_H1_L1/e0",
            "real_glitch",
            "glitch_l1",
        ),
    ]
    for case, rel, cls, component in cases:
        event = WORKSPACE / rel
        manifest = json.loads((event / "manifest.json").read_text())
        prep = am.prepare_multi_detector_data(
            ["H1", "L1"],
            bundle_paths=_local_bundles(event, cls),
            flow=300.0,
            fmax=800.0,
        )
        params = {
            **am.DEFAULT_EXTRINSICS,
            **manifest["sky"],
            "trigger_time": prep.trigger_time,
            "gmst": prep.gmst,
            "t_c": 0.0,
            "log_amp": 0.0,
        }
        if component == "signal":
            wf = am.StarccatoJimWaveform(
                model=am.resolve_model("ccsne"),
                sample_rate=4096.0,
                window=prep.window,
            )
            detectors = prep.detectors
            host = next(
                d for d in detectors if d.name == manifest["glitch_det"]
            )
            centre = -float(
                host.delay_from_geocenter(
                    params["ra"], params["dec"], params["gmst"]
                )
            )
        else:
            wf = am.StarccatoGlitchWaveform(
                model=am.resolve_model("blip"),
                sample_rate=4096.0,
                window=prep.window,
                strain_scale=1e-21,
            )
            detectors = [
                am._clone_no_response_detector(
                    next(d for d in prep.detectors if d.name == "L1")
                )
            ]
            centre = 0.0
        like = am.build_transient_likelihood(
            detectors,
            wf,
            trigger_time=prep.trigger_time,
            duration=prep.duration,
            post_trigger_duration=prep.post_trigger_duration,
        )
        samples = np.load(event / cls / "analysis" / component / "samples.npz")
        size = len(samples[wf.latent_names[0]])
        functions = {}
        for factor in [0, 32]:
            model, _, _ = jl._build_numpyro_model(
                like,
                wf.latent_names,
                1.0,
                5.0,
                params,
                noise_scale_marginal=True,
                marginalize_amplitude=True,
                sample_time=True,
                sample_polarization=component == "signal",
                tc_half_width=0.01,
                tc_centre=centre,
                continuous_oversample=factor,
            )
            functions[factor] = jax.jit(jl.build_log_density_fn(model, {}))
        for index in [0, size // 2, size - 1]:
            point = {
                **params,
                **{
                    name: float(samples[name][index])
                    for name in wf.latent_names
                },
            }
            n_dense = 2 * (len(like.frequencies) - 1) * 64
            hsky = wf(like.frequencies, point)
            bt = np.zeros(n_dense)
            for det, band in zip(like.detectors, like.bands):
                h = band.response(det, hsky, point)
                x = np.asarray(
                    band.scatter(
                        jnp.conj(h) * band.fd_data / band.psd,
                        len(like.frequencies),
                    )
                )
                bt += 2 * n_dense * prep.df * np.fft.irfft(x, n=n_dense)
            dense_times = np.fft.fftfreq(n_dense, d=prep.df)
            valid = np.flatnonzero(abs(dense_times - centre) <= 0.0099)
            peak_time = dense_times[valid[np.argmax(bt[valid])]]
            times = np.concatenate(
                [
                    centre + np.linspace(-0.009, 0.009, 13),
                    peak_time
                    + np.array([-0.5, 0.0, 0.5]) / (n_dense * prep.df),
                ]
            )
            for time in times:
                for rotation in (
                    [0.0, 0.21, 0.79] if component == "signal" else [0.0]
                ):
                    sites = {name: point[name] for name in wf.latent_names}
                    sites["t_c"] = float(time)
                    if component == "signal":
                        sites["psi"] = float(
                            (params["psi"] + rotation) % np.pi
                        )
                    direct = float(functions[0](sites))
                    compact = float(functions[32](sites))
                    rows.append(
                        dict(
                            case=case,
                            index=index,
                            time=float(time),
                            rotation=rotation,
                            direct=direct,
                            compact=compact,
                            difference=compact - direct,
                        )
                    )
        print(case, "complete", flush=True)
    output = Path("out_continuous_projection_check")
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
